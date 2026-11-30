import os
from pathlib import Path
import re
import shutil
from uuid import uuid4

import torch


def checkpoint_path(folder, prefix, epoch):
    return folder / f'{prefix}_{epoch:03d}.pth'


def checkpoints(folder, prefix):
    found = []
    for path in folder.glob(f'{prefix}_*.pth'):
        match = re.fullmatch(rf'{prefix}_(\d+)\.pth', path.name)
        if match and path.is_file():
            found.append((int(match[1]), path))
    return sorted(found, reverse=True)


def latest_checkpoint(folder):
    found = checkpoints(folder, 'epoch') + checkpoints(folder, 'best_epoch')
    return max(found, key=lambda entry: entry[0], default=(0, None))[1]


def specified_path(setting, repo_root):
    return (repo_root / Path(setting)).resolve()


def resume_checkpoint(folder, setting, repo_root):
    latest = latest_checkpoint(folder)
    if setting == 'auto':
        return latest
    if setting is None:
        if latest is not None:
            raise ValueError('This run already has checkpoints. Use resume="auto" or a new config filename.')
        return None
    path = specified_path(setting, repo_root)
    if latest is not None and path != latest and path != checkpoint_path(folder, 'best_epoch', checkpoint_epoch(latest)):
        raise ValueError('To resume an older checkpoint, use a new config filename.')
    return path


def checkpoint_epoch(path):
    suffix = path.stem.rsplit('_', 1)[-1]
    return int(suffix) if suffix.isdigit() else 0


def save_checkpoint(state, folder, keep_recent):
    path = checkpoint_path(folder, 'epoch', state['epoch'])
    temporary = path.with_suffix(f'.{uuid4().hex}.tmp')
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

    if state['best_epoch'] == state['epoch']:
        publish_best(folder, path, state['epoch'])
    prune_recent(folder, keep_recent)


def prune_recent(folder, keep_recent):
    for _, old_path in checkpoints(folder, 'epoch')[keep_recent:]:
        old_path.unlink()


def publish_best(folder, source, epoch):
    best = checkpoint_path(folder, 'best_epoch', epoch)
    if source != best and not (best.is_file() and source.samefile(best)):
        temporary = best.with_suffix(f'.{uuid4().hex}.tmp')
        try:
            try:
                os.link(source, temporary)
            except OSError:
                shutil.copyfile(source, temporary)
            os.replace(temporary, best)
        finally:
            temporary.unlink(missing_ok=True)
    for _, old_path in checkpoints(folder, 'best_epoch'):
        if old_path != best:
            old_path.unlink()


def restore_best(folder, resume_path, state, logger):
    best_epoch, best_iou = state['best_epoch'], state['best_iou']
    if best_epoch == state['epoch']:
        source = resume_path
    else:
        source = checkpoint_path(resume_path.parent, 'best_epoch', best_epoch)
        if not source.is_file():
            source = checkpoint_path(resume_path.parent, 'epoch', best_epoch)
        if not source.is_file():
            logger.info('Historical best checkpoint unavailable. Using resumed epoch as the best so far.')
            source = resume_path
            best_epoch, best_iou = state['epoch'], state['val_metrics']['iou']
    publish_best(folder, source, best_epoch)
    return best_epoch, best_iou
