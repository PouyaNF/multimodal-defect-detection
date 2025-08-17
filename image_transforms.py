"""
image_transforms.py - train/test torchvision transforms (renamed to avoid HF collision)
"""

from typing import Dict
from torchvision import transforms as T


def get_train_transform(cfg: Dict = None):
    cfg = cfg or {}
    size = int(cfg.get("image_size", 224))
    crop_scale = tuple(cfg.get("crop_scale", (0.8, 1.0)))
    return T.Compose([
        T.RandomResizedCrop(size=size, scale=crop_scale),
        T.RandomHorizontalFlip(p=cfg.get("hflip_prob", 0.5)),
        T.ColorJitter(brightness=cfg.get("brightness", 0.2),
                      contrast=cfg.get("contrast", 0.2),
                      saturation=cfg.get("saturation", 0.05),
                      hue=cfg.get("hue", 0.02)),
        T.ToTensor(),
    ])


def get_test_transform(cfg: Dict = None):
    cfg = cfg or {}
    size = int(cfg.get("image_size", 224))
    return T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
    ])
