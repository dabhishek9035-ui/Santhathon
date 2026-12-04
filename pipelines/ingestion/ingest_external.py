"""Ingest and validate the external evaluation dataset (CSV or ISIC folder-structured)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from pipelines.ingestion.extract_archives import extract_external_zip
from pipelines.ingestion.ingest_ham10000 import index_images, load_config, verify_image

logger = logging.getLogger(__name__)


def _scan_folder_structured_dataset(
    raw_dir: Path,
    folder_mapping: dict[str, str],
    allowed_ext: set[str],
) -> pd.DataFrame:
    """Build a manifest DataFrame from folder-structured class directories (e.g. Train/<class>/*.jpg)."""
    norm_mapping = {k.strip().lower(): v.strip().lower() for k, v in folder_mapping.items()}
    records: list[dict[str, object]] = []
    seen_ids: set[str] = set()

    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in allowed_ext:
            continue
        folder_name = path.parent.name.strip().lower()
        dx = norm_mapping.get(folder_name)
        if dx is None:
            continue
        image_id = path.stem
        if image_id in seen_ids:
            continue
        seen_ids.add(image_id)
        records.append(
            {
                "lesion_id": image_id,
                "image_id": image_id,
                "dx": dx,
                "dx_type": "external_folder",
                "age": None,
                "sex": "unknown",
                "localization": "unknown",
                "image_path": str(path),
                "orig_folder": folder_name,
            }
        )

    return pd.DataFrame(records)


def ingest_external_eval(
    config_path: str | Path = "configs/data_config.yaml",
    verify_files: bool = True,
) -> pd.DataFrame:
    """Extract (if zipped), ingest CSV or folder-structured external dataset, and deduplicate vs HAM10000."""
    cfg = load_config(config_path)
    raw_dir = Path(cfg["paths"]["raw_external_eval_dir"])
    meta_path = Path(cfg["paths"]["raw_external_eval_metadata"])
    interim_dir = Path(cfg["paths"]["interim_dir"])
    interim_dir.mkdir(parents=True, exist_ok=True)

    extract_external_zip(raw_dir)

    class_map = {code: info["index"] for code, info in cfg["classes"].items()}
    allowed_ext = {ext.lower() for ext in cfg["preprocessing"]["allowed_extensions"]}

    if meta_path.exists():
        df = pd.read_csv(meta_path)
        required_cols = {"image_id", "dx"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"External metadata missing required columns: {missing_cols}")
        image_map = index_images(raw_dir, allowed_ext)
        df["dx"] = df["dx"].astype(str).str.strip().str.lower()
        df = df[df["dx"].isin(class_map)].copy()
        df["image_path"] = df["image_id"].astype(str).map(
            lambda img_id: str(image_map[img_id]) if img_id in image_map else None
        )
        df = df.dropna(subset=["image_path"]).drop_duplicates(subset=["image_id"]).copy()
    else:
        folder_mapping = cfg.get("external_folder_mapping", {})
        df = _scan_folder_structured_dataset(raw_dir, folder_mapping, allowed_ext)
        if df.empty:
            raise FileNotFoundError(
                f"No metadata.csv or mapped class folders found inside {raw_dir}."
            )
        logger.info("Ingested %d unique images from folder-structured external archive.", len(df))

    df["label"] = df["dx"].map(class_map)

    # Guard against data leakage if HAM10000 manifest already exists
    ham_manifest = interim_dir / "ham10000_manifest.csv"
    if ham_manifest.exists():
        ham_ids = set(pd.read_csv(ham_manifest)["image_id"].astype(str))
        overlap = df["image_id"].astype(str).isin(ham_ids)
        if overlap.any():
            logger.warning(
                "Removing %d overlapping image_ids already present in HAM10000 to prevent data leakage.",
                int(overlap.sum()),
            )
            df = df[~overlap].copy()

    if verify_files and not df.empty:
        valid_mask = df["image_path"].map(lambda p: verify_image(Path(p)))
        corrupt_count = (~valid_mask).sum()
        if corrupt_count:
            logger.warning("Dropping %d corrupt external images.", int(corrupt_count))
            df = df[valid_mask].copy()

    df["source"] = "external_eval"
    if "lesion_id" not in df.columns:
        df["lesion_id"] = df["image_id"]

    output_path = interim_dir / "external_eval_manifest.csv"
    df.to_csv(output_path, index=False)
    logger.info("Saved deduplicated external eval manifest (%d rows) to %s", len(df), output_path)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ingest_external_eval()
