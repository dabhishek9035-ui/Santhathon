"""Ingest and validate the HAM10000 training dataset."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from PIL import Image

from pipelines.ingestion.extract_archives import extract_ham10000_zip

logger = logging.getLogger(__name__)


def load_config(config_path: str | Path = "configs/data_config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def index_images(root_dir: Path, allowed_extensions: set[str]) -> dict[str, Path]:
    """Recursively map image stem (image_id) -> file path."""
    image_map: dict[str, Path] = {}
    for path in root_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in allowed_extensions:
            image_map[path.stem] = path
    return image_map


def verify_image(path: Path) -> bool:
    """Return True if the image can be opened and verified by PIL."""
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def ingest_ham10000(
    config_path: str | Path = "configs/data_config.yaml",
    verify_files: bool = True,
) -> pd.DataFrame:
    """Extract (if zipped), validate HAM10000 metadata & images, and write data/interim/ham10000_manifest.csv."""
    cfg = load_config(config_path)
    raw_dir = Path(cfg["paths"]["raw_ham10000_dir"])
    meta_path = Path(cfg["paths"]["raw_ham10000_metadata"])
    interim_dir = Path(cfg["paths"]["interim_dir"])
    interim_dir.mkdir(parents=True, exist_ok=True)

    extract_ham10000_zip(raw_dir)

    if not meta_path.exists():
        raise FileNotFoundError(
            f"HAM10000 metadata not found at {meta_path}. "
            "Place HAM10000 archive.zip or HAM10000_metadata.csv inside data/raw/ham10000/."
        )

    df = pd.read_csv(meta_path)
    required_cols = {"image_id", "dx"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"HAM10000 metadata missing required columns: {missing_cols}")

    class_map = {code: info["index"] for code, info in cfg["classes"].items()}
    allowed_ext = {ext.lower() for ext in cfg["preprocessing"]["allowed_extensions"]}
    image_map = index_images(raw_dir, allowed_ext)

    df["dx"] = df["dx"].astype(str).str.strip().str.lower()
    df = df[df["dx"].isin(class_map)].copy()
    df["label"] = df["dx"].map(class_map)
    df["image_path"] = df["image_id"].astype(str).map(
        lambda img_id: str(image_map[img_id]) if img_id in image_map else None
    )

    missing_images = df["image_path"].isna().sum()
    if missing_images:
        logger.warning("Dropping %d HAM10000 rows with missing image files.", missing_images)
        df = df.dropna(subset=["image_path"]).copy()

    if verify_files and not df.empty:
        valid_mask = df["image_path"].map(lambda p: verify_image(Path(p)))
        corrupt_count = (~valid_mask).sum()
        if corrupt_count:
            logger.warning("Dropping %d corrupt HAM10000 images.", corrupt_count)
            df = df[valid_mask].copy()

    df["source"] = "ham10000"
    if "lesion_id" not in df.columns:
        df["lesion_id"] = df["image_id"]

    output_path = interim_dir / "ham10000_manifest.csv"
    df.to_csv(output_path, index=False)
    logger.info("Saved HAM10000 manifest (%d rows) to %s", len(df), output_path)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ingest_ham10000()
