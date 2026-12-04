"""Smart archive extraction for HAM10000 and external ISIC zip files."""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

from tqdm import tqdm

logger = logging.getLogger(__name__)


def extract_ham10000_zip(raw_dir: Path) -> None:
    """Extract HAM10000_metadata.csv and image parts once, skipping duplicate lowercase folders."""
    meta_path = raw_dir / "HAM10000_metadata.csv"
    part1_dir = raw_dir / "HAM10000_images_part_1"
    part2_dir = raw_dir / "HAM10000_images_part_2"
    if meta_path.exists() and part1_dir.exists() and part2_dir.exists():
        logger.info("HAM10000 already extracted in %s; skipping zip extraction.", raw_dir)
        return

    zips = sorted(raw_dir.glob("*.zip"))
    if not zips:
        return

    zip_path = zips[0]
    logger.info("Extracting HAM10000 archive %s ...", zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            m
            for m in zf.namelist()
            if m == "HAM10000_metadata.csv"
            or m.startswith("HAM10000_images_part_1/")
            or m.startswith("HAM10000_images_part_2/")
        ]
        for member in tqdm(members, desc="Extracting HAM10000"):
            target = raw_dir / member
            if member.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())

    logger.info("Extracted %d HAM10000 entries into %s.", len(members), raw_dir)


def extract_external_zip(raw_dir: Path) -> None:
    """Extract the external ISIC folder-structured archive if not yet extracted."""
    existing_images = list(raw_dir.rglob("*.jpg")) + list(raw_dir.rglob("*.png"))
    if existing_images:
        logger.info(
            "External dataset already extracted (%d images in %s); skipping zip extraction.",
            len(existing_images),
            raw_dir,
        )
        return

    zips = sorted(raw_dir.glob("*.zip"))
    if not zips:
        return

    zip_path = zips[0]
    logger.info("Extracting external archive %s ...", zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.namelist() if not m.endswith("/")]
        for member in tqdm(members, desc="Extracting external_eval"):
            target = raw_dir / member
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())

    logger.info("Extracted %d external entries into %s.", len(members), raw_dir)
