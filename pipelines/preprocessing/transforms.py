"""Native torchvision v2 transforms for dermoscopic training, validation, and inference."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RGBArrayTransform:
    """Wrap a torchvision transform pipeline to accept HWC uint8 RGB numpy arrays."""

    def __init__(self, pipeline: v2.Compose) -> None:
        self.pipeline = pipeline

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        pil_img = Image.fromarray(image)
        return self.pipeline(pil_img)


def get_train_transforms(image_size: int = 260) -> Callable[[np.ndarray], torch.Tensor]:
    """Augmentations suited for dermoscopic skin lesion imagery using torchvision.transforms.v2."""
    pipeline = v2.Compose(
        [
            v2.RandomResizedCrop(size=(image_size, image_size), scale=(0.8, 1.0), antialias=True),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomRotation(degrees=45),
            v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return RGBArrayTransform(pipeline)


def get_eval_transforms(image_size: int = 260) -> Callable[[np.ndarray], torch.Tensor]:
    """Deterministic transforms for validation, testing, and production inference."""
    pipeline = v2.Compose(
        [
            v2.Resize(size=(image_size, image_size), antialias=True),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return RGBArrayTransform(pipeline)
