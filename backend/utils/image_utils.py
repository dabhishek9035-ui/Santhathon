"""Image validation and safe RGB decoding utilities."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


def is_allowed_filename(filename: str, allowed_extensions: set[str]) -> bool:
    return Path(filename).suffix.lower() in allowed_extensions


def decode_uploaded_image(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into an RGB numpy array."""
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return np.array(img.convert("RGB"))
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or corrupted image file.") from exc
