"""Build leakage-free lesion-grouped train/val/test splits and materialize preprocessed images."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from tqdm import tqdm

from pipelines.ingestion.ingest_ham10000 import load_config
from pipelines.preprocessing.image_cleaning import preprocess_image

logger = logging.getLogger(__name__)


def _lesion_grouped_ham_split(
    ham_df: pd.DataFrame,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split HAM10000 into train/val/test grouped by lesion_id so no lesion leaks across splits."""
    holdout_ratio = val_ratio + test_ratio
    if holdout_ratio <= 0.0:
        return ham_df.copy(), ham_df.iloc[0:0].copy(), ham_df.iloc[0:0].copy()

    # Use StratifiedGroupKFold to carve out holdout (~30% -> n_splits=10, take 3 folds)
    n_splits = 10
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(ham_df, ham_df["label"], groups=ham_df["lesion_id"]))

    n_holdout_folds = max(2, int(round(holdout_ratio * n_splits)))
    n_val_folds = max(1, int(round(val_ratio * n_splits)))

    val_indices = np.concatenate([folds[i][1] for i in range(n_val_folds)])
    test_indices = np.concatenate([folds[i][1] for i in range(n_val_folds, n_holdout_folds)])
    train_indices = np.concatenate([folds[i][1] for i in range(n_holdout_folds, n_splits)])

    return (
        ham_df.iloc[train_indices].copy(),
        ham_df.iloc[val_indices].copy(),
        ham_df.iloc[test_indices].copy(),
    )


def _split_external_dataset(
    df: pd.DataFrame,
    val_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split deduplicated external images into stratified val/test halves."""
    if df.empty:
        return df.copy(), df.copy()
    stratify_col = df["label"] if df["label"].value_counts().min() >= 2 else None
    val_df, test_df = train_test_split(
        df,
        train_size=val_ratio,
        random_state=seed,
        stratify=stratify_col,
    )
    return val_df.copy(), test_df.copy()


def _materialize_split(
    df: pd.DataFrame,
    split_name: str,
    processed_dir: Path,
    image_size: int,
    apply_color_constancy: bool,
    apply_hair_removal: bool,
) -> pd.DataFrame:
    """Preprocess and save images into data/processed/<split_name>/."""
    split_dir = processed_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    processed_paths: list[str] = []

    for row in tqdm(df.itertuples(index=False), total=len(df), desc=f"Preprocessing {split_name}"):
        src_path = Path(row.image_path)
        dst_path = split_dir / f"{row.image_id}.jpg"
        if not dst_path.exists():
            bgr = cv2.imread(str(src_path))
            if bgr is None:
                raise ValueError(f"Failed to read image: {src_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            cleaned = preprocess_image(
                rgb,
                image_size=image_size,
                apply_color_constancy=apply_color_constancy,
                apply_hair_removal=apply_hair_removal,
            )
            cv2.imwrite(str(dst_path), cv2.cvtColor(cleaned, cv2.COLOR_RGB2BGR))
        processed_paths.append(str(dst_path))

    out_df = df.copy()
    out_df["processed_path"] = processed_paths
    out_df["split"] = split_name
    return out_df


def build_splits(
    config_path: str | Path = "configs/data_config.yaml",
    materialize_images: bool = True,
) -> dict[str, pd.DataFrame]:
    """Build leakage-free train/val/test CSVs combining lesion-grouped HAM10000 + external_eval."""
    cfg = load_config(config_path)
    interim_dir = Path(cfg["paths"]["interim_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)

    ham_path = interim_dir / "ham10000_manifest.csv"
    ext_path = interim_dir / "external_eval_manifest.csv"

    if not ham_path.exists() or not ext_path.exists():
        raise FileNotFoundError(
            "Interim manifests not found. Run ingestion first: "
            "python scripts/run_pipeline.py --stage ingest"
        )

    ham_df = pd.read_csv(ham_path)
    ext_df = pd.read_csv(ext_path)
    split_cfg = cfg["splits"]
    seed = int(split_cfg["random_seed"])

    ham_train, ham_val, ham_test = _lesion_grouped_ham_split(
        ham_df,
        val_ratio=float(split_cfg.get("ham_val_ratio", 0.15)),
        test_ratio=float(split_cfg.get("ham_test_ratio", 0.15)),
        seed=seed,
    )
    ext_val, ext_test = _split_external_dataset(
        ext_df,
        val_ratio=float(split_cfg.get("external_val_ratio", 0.5)),
        seed=seed,
    )

    train_df = ham_train.reset_index(drop=True)
    val_df = pd.concat([ham_val, ext_val], ignore_index=True)
    test_df = pd.concat([ham_test, ext_test], ignore_index=True)

    prep_cfg = cfg["preprocessing"]
    splits = {"train": train_df, "val": val_df, "test": test_df}

    result: dict[str, pd.DataFrame] = {}
    for split_name, split_df in splits.items():
        if materialize_images:
            split_df = _materialize_split(
                split_df,
                split_name=split_name,
                processed_dir=processed_dir,
                image_size=int(prep_cfg["image_size"]),
                apply_color_constancy=bool(prep_cfg["apply_color_constancy"]),
                apply_hair_removal=bool(prep_cfg["apply_hair_removal"]),
            )
        else:
            split_df = split_df.copy()
            split_df["processed_path"] = split_df["image_path"]
            split_df["split"] = split_name

        out_csv = splits_dir / f"{split_name}.csv"
        split_df.to_csv(out_csv, index=False)
        logger.info(
            "Wrote %s split (%d samples: %s) to %s",
            split_name,
            len(split_df),
            split_df["source"].value_counts().to_dict(),
            out_csv,
        )
        result[split_name] = split_df

    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    build_splits()
