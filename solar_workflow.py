import argparse
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from functools import partial
import math
from pathlib import Path
from pprint import pformat
import runpy

from filelock import FileLock
import numpy as np
from PIL import Image, ImageDraw, TiffImagePlugin
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from config import Config
from dataset import IMAGE_MEAN, IMAGE_STD, MyData
from loss import PixLoss
from models.birefnet import BiRefNet
from solar_checkpoint import (
    checkpoint_epoch, checkpoints, latest_checkpoint, prune_recent, restore_best,
    resume_checkpoint, save_checkpoint, specified_path,
)
from utils import AverageMeter, Logger, capture_rng_state, check_state_dict, restore_rng_state, set_seed


REPO_ROOT = Path(__file__).resolve().parent
AMP_DTYPES = {'no': None, 'fp16': torch.float16, 'bf16': torch.bfloat16}
GEOTIFF_TAGS = (
    33550, 33922, 34264,  # Pixel scale, tie points and model transformation.
    34735, 34736, 34737,  # CRS and raster type keys and their parameters.
)


@dataclass
class CosineDecay:
    epochs: int
    min_lr_ratio: float

    def __call__(self, completed_epochs):
        progress = min(completed_epochs / max(self.epochs - 1, 1), 1.0)
        return self.min_lr_ratio + (1 - self.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2


def make_lr_scheduler(optimizer, cfg, name):
    if name == 'cosine':
        if not 0 <= cfg.min_lr_ratio < 1:
            raise ValueError('min_lr_ratio must be in [0, 1).')
        # A callable object lets LambdaLR save the original schedule settings in the checkpoint.
        return torch.optim.lr_scheduler.LambdaLR(optimizer, CosineDecay(cfg.epochs, cfg.min_lr_ratio))
    if name == 'multistep':
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg.lr_decay_epochs, gamma=cfg.lr_decay_rate)
    raise ValueError(f'Unknown lr_scheduler: {name}')


def run_from_cli(action):
    parser = argparse.ArgumentParser(description=f'BiRefNet solar segmentation: {action.__name__}')
    parser.add_argument('config', type=Path, help='Python file defining a settings dictionary')
    config_path = parser.parse_args().config.resolve()
    settings = runpy.run_path(str(config_path))['settings']
    cfg = Config(**settings)
    if not cfg.dataset_root:
        raise ValueError('Set dataset_root in the config.')
    if any(length < 32 or length % 32 for length in cfg.size) or len(cfg.size) != 2:
        raise ValueError('size must be (width, height), both positive multiples of 32.')
    if not 0 < cfg.threshold < 1 or min(cfg.visual_count, cfg.test_visual_count) < 0:
        raise ValueError('Use a threshold between 0 and 1 and non-negative visualization counts.')
    if cfg.sample_indices.keys() - {'train', 'val', 'test'}:
        raise ValueError('sample_indices accepts train, val and test keys.')
    if min(cfg.epochs, cfg.log_interval, cfg.keep_recent, cfg.batch_size, cfg.batch_size_valid) < 1:
        raise ValueError('Epochs, logging interval, checkpoint retention and batch sizes must be positive.')
    cfg.dataset_root = specified_path(cfg.dataset_root, REPO_ROOT)
    run_dir = specified_path(cfg.work_dir, REPO_ROOT) / config_path.stem
    (run_dir / 'train').mkdir(parents=True, exist_ok=True)
    (run_dir / 'test').mkdir(exist_ok=True)

    device = torch.device(cfg.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available() or (device.index is not None and device.index >= torch.cuda.device_count()):
            raise ValueError(f'CUDA device {cfg.device} is unavailable. Check device and the installed PyTorch build.')
        if device.index is not None:
            torch.cuda.set_device(device)
        if cfg.mixed_precision == 'bf16' and not torch.cuda.is_bf16_supported():
            raise ValueError('This CUDA device does not support BF16. Set mixed_precision to fp16 or no.')
    if cfg.precisionHigh:
        torch.set_float32_matmul_precision('high')
    autocast = partial(torch.autocast, device.type, dtype=AMP_DTYPES[cfg.mixed_precision], enabled=cfg.mixed_precision != 'no')
    set_seed(cfg.rand_seed)
    action(cfg, run_dir, device, autocast, pformat(settings, sort_dicts=False))


def make_loader(cfg, split, device, stage):
    training = stage == 'train'
    dataset = MyData(split, data_size=cfg.size, is_train=training, cfg=cfg, include_image_path=stage == 'test')
    indices = cfg.sample_indices.get(stage)
    if indices is not None:
        if not indices or min(indices) < 0 or max(indices) >= len(dataset) or len(set(indices)) != len(indices):
            raise ValueError(f'{stage} sample_indices must contain unique indices within [0, {len(dataset)}).')
        dataset = Subset(dataset, sorted(indices))
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size if training else cfg.batch_size_valid,
        shuffle=training,
        num_workers=cfg.num_workers,
        pin_memory=device.type == 'cuda',
    )


def train(cfg, run_dir, device, autocast, settings_text):
    folder = run_dir / 'train'
    with FileLock(folder / '.train.lock', timeout=0), closing(Logger(folder / 'train.log', mode='a')) as logger:
        _train(cfg, folder, device, autocast, settings_text, logger)


def _train(cfg, folder, device, autocast, settings_text, logger):
    ckpt = resume_checkpoint(folder, cfg.resume, REPO_ROOT)
    state = None
    scheduler_name = cfg.lr_scheduler
    if ckpt is None:
        if not cfg.backbone_checkpoint:
            raise ValueError('Set backbone_checkpoint to the local ResNet-50 weights file.')
        cfg.backbone_checkpoint = specified_path(cfg.backbone_checkpoint, REPO_ROOT)
    else:
        state = torch.load(ckpt, map_location='cpu', weights_only=True)
        if not {'model', 'epoch', 'optimizer', 'scheduler', 'global_step'} <= state.keys():
            raise ValueError(f'{ckpt} has no training state. Resume from a checkpoint saved by this training entry point.')
        scheduler_name = state.get('scheduler_type', 'multistep')
    model = BiRefNet(bb_pretrained=ckpt is None, cfg=cfg).to(device)
    params = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith('bb.')]
    param_groups = [{'params': params, 'lr': cfg.lr, 'name': 'lr'}]
    if not cfg.freeze_bb:
        param_groups.append({
            'params': model.bb.parameters(), 'lr': cfg.lr * cfg.backbone_lr_multiplier, 'name': 'lr_backbone',
        })
    optimizer_type = {'AdamW': torch.optim.AdamW, 'Adam': torch.optim.Adam}[cfg.optimizer]
    optimizer = optimizer_type(param_groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = make_lr_scheduler(optimizer, cfg, scheduler_name)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.mixed_precision == 'fp16')
    criterion = PixLoss(cfg)
    epoch, global_step, best_epoch, best_iou = 0, 0, 0, -math.inf
    rng_state = None

    logger.info(f'Config\n{settings_text}')
    if state is not None:
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        if scaler.is_enabled() and state['scaler']:
            scaler.load_state_dict(state['scaler'])
        epoch, global_step = state['epoch'], state['global_step']
        rng_state = state.get('rng_state')
        best_epoch, best_iou = restore_best(folder, ckpt, state, logger)
        prune_recent(folder, cfg.keep_recent)
        del state
        logger.info(f'Resumed {ckpt} at epoch {epoch}, update {global_step}, best IoU {best_iou:.6f}')
        if scheduler_name != cfg.lr_scheduler:
            logger.info(f'Restored the LR schedule from the checkpoint. The config specifies {cfg.lr_scheduler}.')
    else:
        logger.info(f'Loaded ResNet-50 weights from {cfg.backbone_checkpoint}')
    logger.info(f'Learning rate schedule: {scheduler_name}')

    if epoch >= cfg.epochs:
        logger.info(f'Epoch {epoch} already reached the configured total of {cfg.epochs}.')
        return

    train_loader = make_loader(cfg, cfg.training_set, device, stage='train')
    val_loader = make_loader(cfg, cfg.validation_set, device, stage='val')
    logger.info(f'Training on {device} with {len(train_loader.dataset)} train and {len(val_loader.dataset)} val images.')

    # Updates and validation use different step units, so truncate their event streams independently on resume.
    with (
        SummaryWriter(folder / 'updates', purge_step=global_step + 1 if ckpt else None) as train_writer,
        SummaryWriter(folder / 'validation', purge_step=epoch + 1 if ckpt else None) as val_writer,
    ):
        if rng_state is not None:
            restore_rng_state(rng_state, device)
        for epoch in range(epoch + 1, cfg.epochs + 1):
            global_step, epoch_loss = train_epoch(
                model, train_loader, optimizer, scaler, criterion, device, autocast,
                epoch, global_step, cfg.log_interval, train_writer, logger,
            )
            scores = evaluate(
                model, val_loader, device, autocast, cfg.threshold,
                writer=val_writer, step=epoch, visual_count=cfg.visual_count, stage='val',
            )
            val_writer.add_scalar('train/epoch_loss', epoch_loss, epoch)
            write_scores(val_writer, 'val', scores, epoch)
            scheduler.step()
            if scores['iou'] > best_iou:
                best_epoch, best_iou = epoch, scores['iou']
            save_checkpoint({
                'epoch': epoch, 'global_step': global_step, 'model': model.state_dict(),
                'scheduler_type': scheduler_name,
                'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                'best_epoch': best_epoch, 'best_iou': best_iou, 'val_metrics': scores,
                'rng_state': capture_rng_state(device),
            }, folder, cfg.keep_recent)
            train_writer.flush()
            val_writer.flush()
            logger.info(f'Epoch {epoch}/{cfg.epochs} loss={epoch_loss:.6f} val {format_scores(scores)} best_epoch={best_epoch}')


def train_epoch(model, loader, optimizer, scaler, criterion, device, autocast, epoch, step, log_interval, writer, logger):
    model.train()
    if model.config.freeze_bb:
        model.bb.eval()
    loss_meter = AverageMeter()
    initial_step = step
    for inputs, targets, _ in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast():
            predictions, _ = model(inputs)
        loss, _ = criterion([prediction.float() for prediction in predictions], targets, log_components=False)
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise FloatingPointError(f'Non-finite training loss at epoch {epoch}, after update {step}.')
        scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale:
            continue
        loss_meter.update(loss_value, inputs.shape[0])
        step += 1
        if step % log_interval == 0:
            writer.add_scalar('train/loss', loss_value, step)
            for group in optimizer.param_groups:
                writer.add_scalar(f'train/{group["name"]}', group['lr'], step)
            logger.info(f'Epoch {epoch} update {step} loss={loss_value:.6f} lr={optimizer.param_groups[0]["lr"]:.6g}')
    if step == initial_step:
        raise RuntimeError(f'Epoch {epoch} completed without an optimizer update.')
    return step, loss_meter.avg


@torch.inference_mode()
def evaluate(model, loader, device, autocast, threshold, *, writer, step, visual_count, stage, prediction_dir=None):
    model.eval()
    if prediction_dir is not None:
        prediction_dir.mkdir(parents=True, exist_ok=True)
    counts = torch.zeros(4, dtype=torch.long, device=device)
    shown = 0
    for images, targets, paths in loader:
        with autocast():
            logits = model(images.to(device, non_blocking=True))[-1]
        logits = logits.float()
        if logits.shape[-2:] != targets.shape[-2:]:
            logits = F.interpolate(logits, size=targets.shape[-2:], mode='bilinear', align_corners=False)
        predicted = logits.sigmoid() >= threshold
        truth = targets.to(device, non_blocking=True) > 0.5
        tp = (predicted & truth).sum()
        counts[0] += tp
        counts[1] += predicted.sum() - tp
        counts[2] += truth.sum() - tp
        counts[3] += truth.numel()

        if prediction_dir is not None:
            label_paths, image_paths = paths
            masks = predicted[:, 0].cpu().numpy()
            for mask, label_path, image_path in zip(masks, label_paths, image_paths):
                destination = prediction_dir / f'{Path(label_path).stem}.tif'
                save_prediction_tif(mask, image_path, destination)
        else:
            label_paths = paths

        if shown < visual_count:
            count = min(len(images), visual_count - shown)
            masks = predicted[:count, 0].cpu().numpy()
            for image, target, mask, label_path in zip(images[:count], targets[:count], masks, label_paths[:count]):
                shown += 1
                name = Path(label_path).stem
                panel = make_panel(image, target[0].numpy() > 0.5, mask)
                writer.add_image(f'{stage}/{shown:02d}_{name}', panel, step, dataformats='HWC')
    return segmentation_scores(*counts.tolist())


def save_prediction_tif(mask, image_path, destination):
    prediction = Image.fromarray(mask.astype(np.uint8) * 255)
    georeference = TiffImagePlugin.ImageFileDirectory_v2()
    with Image.open(image_path) as source:
        if prediction.size != source.size:
            prediction = prediction.resize(source.size, Image.Resampling.NEAREST)
        source_tags = getattr(source, 'tag_v2', None)
        if source_tags is not None:
            for tag in GEOTIFF_TAGS:
                if tag in source_tags:
                    georeference.tagtype[tag] = source_tags.tagtype[tag]
                    georeference[tag] = source_tags[tag]
    prediction.save(destination, tiffinfo=georeference, compression='tiff_deflate')


def segmentation_scores(tp, fp, fn, pixels):
    return {
        'accuracy': (pixels - fp - fn) / max(pixels, 1),
        'precision': tp / max(tp + fp, 1),
        'recall': tp / max(tp + fn, 1),
        'f1': 2 * tp / max(2 * tp + fp + fn, 1),
        'iou': tp / max(tp + fp + fn, 1),
    }


def make_panel(image, target, predicted):
    rgb = image.permute(1, 2, 0).numpy() * np.asarray(IMAGE_STD) + np.asarray(IMAGE_MEAN)
    rgb = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    overlay = rgb.copy()
    overlay[predicted] = np.rint(0.6 * rgb[predicted] + 0.4 * np.array([144, 238, 144])).astype(np.uint8)
    height, width = target.shape
    panel = Image.new('RGB', (4 * width, height + 24), '#202020')
    draw = ImageDraw.Draw(panel)
    for index, (title, pixels) in enumerate(zip(
        ('Original', 'GT', 'Prediction', 'Overlay'),
        (rgb, target.astype(np.uint8) * 255, predicted.astype(np.uint8) * 255, overlay),
    )):
        x = index * width
        draw.text((x + 6, 5), title, fill='white')
        panel.paste(Image.fromarray(pixels), (x, 24))
    return np.asarray(panel)


def write_scores(writer, prefix, scores, step):
    for metric, value in scores.items():
        writer.add_scalar(f'{prefix}/{metric}', value, step)


def format_scores(scores):
    return ' '.join(f'{metric}={value:.6f}' for metric, value in scores.items())


def test(cfg, run_dir, device, autocast, settings_text):
    train_dir = run_dir / 'train'
    if cfg.test_checkpoint == 'best':
        ckpt = next((path for _, path in checkpoints(train_dir, 'best_epoch')), None)
    elif cfg.test_checkpoint == 'latest':
        ckpt = latest_checkpoint(train_dir)
    else:
        ckpt = specified_path(cfg.test_checkpoint, REPO_ROOT)
    if ckpt is None:
        raise FileNotFoundError(f'No {cfg.test_checkpoint} checkpoint in {train_dir}.')

    state = torch.load(ckpt, map_location='cpu', weights_only=True)
    epoch = state.get('epoch', checkpoint_epoch(ckpt))
    model = BiRefNet(bb_pretrained=False, cfg=cfg)
    model.load_state_dict(check_state_dict(state.get('model', state)))
    del state
    model.to(device)
    loader = make_loader(cfg, cfg.testsets, device, stage='test')
    folder = run_dir / 'test' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir()
    with closing(Logger(folder / 'test.log')) as logger, SummaryWriter(folder) as writer:
        logger.info(f'Config\n{settings_text}')
        logger.info(f'Testing {ckpt} on {device} with {len(loader.dataset)} images.')
        scores = evaluate(
            model, loader, device, autocast, cfg.threshold,
            writer=writer, step=epoch, visual_count=cfg.test_visual_count, stage='test',
            prediction_dir=folder / 'vis',
        )
        write_scores(writer, 'test', scores, epoch)
        logger.info(f'Epoch {epoch} test {format_scores(scores)}')
