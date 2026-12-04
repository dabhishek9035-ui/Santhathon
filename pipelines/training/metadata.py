"""Clinical metadata preprocessing and encoding for multimodal fusion.

Handles HAM10000 clinical fields:
- age: median imputation + z-score standardization + missingness indicator
- sex: one-hot encoding (male, female, unknown)
- localization: one-hot encoding over anatomical sites + unknown fallback
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DEFAULT_SEX_CATEGORIES = ["female", "male", "unknown"]
DEFAULT_LOCALIZATION_CATEGORIES = [
    "abdomen",
    "acral",
    "back",
    "chest",
    "ear",
    "face",
    "foot",
    "genital",
    "hand",
    "lower extremity",
    "neck",
    "scalp",
    "trunk",
    "upper extremity",
    "unknown",
]


class ClinicalMetadataEncoder:
    """Fits on training metadata and encodes clinical records into fixed-size float32 vectors."""

    def __init__(
        self,
        age_median: float = 50.0,
        age_mean: float = 51.0,
        age_std: float = 17.0,
        sex_categories: list[str] | None = None,
        localization_categories: list[str] | None = None,
    ) -> None:
        self.age_median = float(age_median)
        self.age_mean = float(age_mean)
        self.age_std = float(age_std) if age_std > 1e-6 else 1.0
        self.sex_categories = sex_categories or list(DEFAULT_SEX_CATEGORIES)
        self.localization_categories = localization_categories or list(
            DEFAULT_LOCALIZATION_CATEGORIES
        )

    @property
    def output_dim(self) -> int:
        # [age_norm, age_missing] + sex one-hot + localization one-hot
        return 2 + len(self.sex_categories) + len(self.localization_categories)

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "ClinicalMetadataEncoder":
        if "age" in df.columns:
            ages = pd.to_numeric(df["age"], errors="coerce").dropna()
            age_median = float(ages.median()) if not ages.empty else 50.0
            age_mean = float(ages.mean()) if not ages.empty else 51.0
            age_std = float(ages.std()) if len(ages) > 1 and ages.std() > 1e-6 else 17.0
        else:
            age_median, age_mean, age_std = 50.0, 51.0, 17.0

        sex_cats = list(DEFAULT_SEX_CATEGORIES)
        if "sex" in df.columns:
            seen_sex = sorted(
                {str(v).strip().lower() for v in df["sex"].dropna().unique() if str(v).strip()}
            )
            for s in seen_sex:
                if s not in sex_cats:
                    sex_cats.append(s)

        loc_cats = list(DEFAULT_LOCALIZATION_CATEGORIES)
        if "localization" in df.columns:
            seen_loc = sorted(
                {
                    str(v).strip().lower()
                    for v in df["localization"].dropna().unique()
                    if str(v).strip()
                }
            )
            for loc in seen_loc:
                if loc not in loc_cats:
                    loc_cats.append(loc)

        return cls(
            age_median=age_median,
            age_mean=age_mean,
            age_std=age_std,
            sex_categories=sex_cats,
            localization_categories=loc_cats,
        )

    def encode_record(
        self,
        age: float | int | str | None = None,
        sex: str | None = None,
        localization: str | None = None,
    ) -> np.ndarray:
        """Encode a single patient's clinical metadata into a 1D float32 numpy vector."""
        vec = np.zeros(self.output_dim, dtype=np.float32)

        # Age feature + missing indicator
        parsed_age: float | None = None
        if age is not None and not (isinstance(age, float) and np.isnan(age)):
            try:
                val = float(age)
                if not np.isnan(val):
                    parsed_age = val
            except (TypeError, ValueError):
                parsed_age = None

        if parsed_age is None:
            vec[0] = (self.age_median - self.age_mean) / self.age_std
            vec[1] = 1.0
        else:
            vec[0] = (parsed_age - self.age_mean) / self.age_std
            vec[1] = 0.0

        # Sex one-hot
        sex_offset = 2
        sex_str = str(sex).strip().lower() if sex is not None and not pd.isna(sex) else "unknown"
        if sex_str not in self.sex_categories:
            sex_str = "unknown"
        vec[sex_offset + self.sex_categories.index(sex_str)] = 1.0

        # Localization one-hot
        loc_offset = sex_offset + len(self.sex_categories)
        loc_str = (
            str(localization).strip().lower()
            if localization is not None and not pd.isna(localization)
            else "unknown"
        )
        if loc_str not in self.localization_categories:
            loc_str = "unknown"
        vec[loc_offset + self.localization_categories.index(loc_str)] = 1.0

        return vec

    def transform_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        """Encode all rows of a DataFrame into an (N, output_dim) float32 array."""
        rows = []
        has_age = "age" in df.columns
        has_sex = "sex" in df.columns
        has_loc = "localization" in df.columns

        for idx in range(len(df)):
            row = df.iloc[idx]
            rows.append(
                self.encode_record(
                    age=row["age"] if has_age else None,
                    sex=row["sex"] if has_sex else None,
                    localization=row["localization"] if has_loc else None,
                )
            )
        return np.stack(rows, axis=0) if rows else np.zeros((0, self.output_dim), dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "age_median": self.age_median,
            "age_mean": self.age_mean,
            "age_std": self.age_std,
            "sex_categories": self.sex_categories,
            "localization_categories": self.localization_categories,
        }

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> "ClinicalMetadataEncoder":
        return cls(
            age_median=state["age_median"],
            age_mean=state["age_mean"],
            age_std=state["age_std"],
            sex_categories=state["sex_categories"],
            localization_categories=state["localization_categories"],
        )
