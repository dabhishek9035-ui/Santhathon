"""PyTorch Dataset returning dermoscopic images, clinical metadata vectors, and labels."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from pipelines.training.metadata import ClinicalMetadataEncoder


class SkinLesionDataset(Dataset):
    """Dataset reading preprocessed dermoscopic images and encoded clinical metadata."""

    def __init__(
        self,
        manifest_csv: str | Path,
        transform: Callable | None = None,
        metadata_encoder: ClinicalMetadataEncoder | None = None,
    ) -> None:
        self.df = pd.read_csv(manifest_csv)
        self.transform = transform
        self.path_col = "processed_path" if "processed_path" in self.df.columns else "image_path"
        self.metadata_encoder = metadata_encoder
        self.metadata_matrix = (
            metadata_encoder.transform_dataframe(self.df)
            if metadata_encoder is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row = self.df.iloc[idx]
        bgr = cv2.imread(str(row[self.path_col]))
        if bgr is None:
            raise FileNotFoundError(f"Could not read image at {row[self.path_col]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            image_tensor = self.transform(rgb)
        else:
            image_tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0

        if self.metadata_matrix is not None:
            meta_tensor = torch.from_numpy(self.metadata_matrix[idx])
        else:
            meta_tensor = torch.zeros(0, dtype=torch.float32)

        label = int(row["label"])
        return image_tensor, meta_tensor, label


def get_class_counts(manifest_csv: str | Path, num_classes: int = 7) -> np.ndarray:
    """Return per-class sample counts from a split manifest CSV."""
    df = pd.read_csv(manifest_csv)
    return np.bincount(df["label"].to_numpy(dtype=int), minlength=num_classes)
