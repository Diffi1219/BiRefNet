import logging
import os
import torch
from torchvision import transforms
import numpy as np
import random
import cv2
from PIL import Image


def path_to_image(path, size=(1024, 1024), color_type='rgb', binary_mask=False):
    if color_type.lower() == 'rgb':
        image = cv2.imread(path)
    elif color_type.lower() == 'gray':
        mode = cv2.IMREAD_UNCHANGED if binary_mask else cv2.IMREAD_GRAYSCALE
        image = cv2.imread(path, mode)
    else:
        print('Select the color_type to return, either to RGB or gray image.')
        return
    if image is None:
        raise ValueError(f'Cannot read image: {path}')
    if binary_mask:
        if image.ndim != 2 or np.any((image != 0) & (image != 1) & (image != 255)):
            raise ValueError(f'Expected a single-channel 0/1 or 0/255 mask: {path}')
        image = (image != 0).astype(np.uint8) * 255
    if size and (image.shape[1], image.shape[0]) != tuple(size):
        interpolation = cv2.INTER_NEAREST if color_type.lower() == 'gray' else cv2.INTER_LINEAR
        image = cv2.resize(image, size, interpolation=interpolation)
    if color_type.lower() == 'rgb':
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).convert('RGB')
    else:
        if not binary_mask and image.max() <= 1:
            image = image * 255
        image = Image.fromarray(image).convert('L')
    return image



def check_state_dict(state_dict, unwanted_prefixes=['module.', '_orig_mod.']):
    for k, v in list(state_dict.items()):
        prefix_length = 0
        for unwanted_prefix in unwanted_prefixes:
            if k[prefix_length:].startswith(unwanted_prefix):
                prefix_length += len(unwanted_prefix)
        state_dict[k[prefix_length:]] = state_dict.pop(k)
    return state_dict


def generate_smoothed_gt(gts):
    epsilon = 0.001
    new_gts = (1-epsilon)*gts+epsilon/2
    return new_gts


class Logger():
    def __init__(self, path="log.txt", mode="w"):
        self.logger = logging.getLogger('BiRefNet')
        self.file_handler = logging.FileHandler(path, mode, encoding='utf-8')
        self.stdout_handler = logging.StreamHandler()
        self.stdout_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        self.file_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        self.logger.addHandler(self.file_handler)
        self.logger.addHandler(self.stdout_handler)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
    
    def info(self, txt):
        self.logger.info(txt)
    
    def close(self):
        for handler in (self.file_handler, self.stdout_handler):
            self.logger.removeHandler(handler)
            handler.close()


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0.0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(state, path, filename="latest.pth"):
    torch.save(state, os.path.join(path, filename))


def save_tensor_img(tenor_im, path):
    im = tenor_im.cpu().clone()
    im = im.squeeze(0)
    tensor2pil = transforms.ToPILImage()
    im = tensor2pil(im)
    im.save(path)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def capture_rng_state(device):
    algorithm, keys, *position = np.random.get_state()
    return {
        'python': random.getstate(),
        'numpy': (algorithm, keys.tolist(), *position),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
    }


def restore_rng_state(state, device):
    random.setstate(state['python'])
    algorithm, keys, *position = state['numpy']
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), *position))
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda' and state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'], device)
