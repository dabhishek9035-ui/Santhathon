"""Dermoscopic image cleaning utilities: resizing, color constancy, and hair removal."""

from __future__ import annotations

import cv2
import numpy as np


def shades_of_gray_color_constancy(image_rgb: np.ndarray, power: int = 6) -> np.ndarray:
    """Normalize illumination variations across dermoscopes using Shades of Gray."""
    img = image_rgb.astype(np.float32)
    eps = 1e-6
    channel_norms = np.power(np.mean(np.power(img, power), axis=(0, 1)), 1.0 / power)
    norm_factor = np.sqrt(np.sum(np.power(channel_norms, 2))) / np.sqrt(3.0)
    scale = (norm_factor + eps) / (channel_norms + eps)
    balanced = np.clip(img * scale, 0, 255).astype(np.uint8)
    return balanced


def remove_hair_dullrazor(image_rgb: np.ndarray) -> np.ndarray:
    """Approximate DullRazor hair removal via morphological blackhat + Telea inpainting."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (17, 17))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    cleaned = cv2.inpaint(image_rgb, mask, inpaintRadius=1, flags=cv2.INPAINT_TELEA)
    return cleaned


def preprocess_image(
    image_rgb: np.ndarray,
    image_size: int = 224,
    apply_color_constancy: bool = True,
    apply_hair_removal: bool = False,
) -> np.ndarray:
    """Run the configured dermoscopic image preprocessing pipeline."""
    result = image_rgb
    if apply_hair_removal:
        result = remove_hair_dullrazor(result)
    if apply_color_constancy:
        result = shades_of_gray_color_constancy(result)
    if result.shape[0] != image_size or result.shape[1] != image_size:
        result = cv2.resize(result, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return result
