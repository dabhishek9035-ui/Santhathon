"""Unit tests for dermoscopic image preprocessing utilities."""

import numpy as np

from pipelines.preprocessing.image_cleaning import (
    preprocess_image,
    remove_hair_dullrazor,
    shades_of_gray_color_constancy,
)


def test_preprocess_image_resizes_and_preserves_channels():
    dummy = np.random.randint(0, 255, size=(300, 400, 3), dtype=np.uint8)
    out = preprocess_image(dummy, image_size=224, apply_color_constancy=True)
    assert out.shape == (224, 224, 3)
    assert out.dtype == np.uint8


def test_color_constancy_output_bounds():
    dummy = np.full((64, 64, 3), 128, dtype=np.uint8)
    out = shades_of_gray_color_constancy(dummy)
    assert out.shape == dummy.shape
    assert out.min() >= 0 and out.max() <= 255


def test_hair_removal_preserves_shape():
    dummy = np.random.randint(0, 255, size=(64, 64, 3), dtype=np.uint8)
    out = remove_hair_dullrazor(dummy)
    assert out.shape == dummy.shape
