"""Post-hoc threshold / class-multiplier tuning on the validation split.

Optimizes per-class probability multipliers via coordinate ascent to maximize Macro F1
while enforcing a minimum melanoma (mel) recall floor.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from pipelines.preprocessing.transforms import get_eval_transforms
from pipelines.training.dataset import SkinLesionDataset
from pipelines.training.metadata import ClinicalMetadataEncoder
from pipelines.training.metrics import compute_classification_metrics
from pipelines.training.model import build_model

logger = logging.getLogger(__name__)


def apply_class_multipliers(
    probs: np.ndarray,
    multipliers: np.ndarray | list[float],
) -> np.ndarray:
    """Apply per-class post-hoc multipliers to probability vectors and return argmax classes."""
    scaled = probs * np.asarray(multipliers, dtype=np.float64)
    return np.argmax(scaled, axis=1)


def optimize_class_multipliers(
    probs: np.ndarray,
    targets: np.ndarray,
    idx_to_code: dict[int, str],
    melanoma_code: str = "mel",
    min_melanoma_recall: float = 0.85,
    search_steps: int = 41,
    num_rounds: int = 3,
) -> tuple[list[float], dict[str, Any], dict[str, Any]]:
    """Coordinate ascent over per-class multipliers with a melanoma recall constraint."""
    num_classes = probs.shape[1]
    code_to_idx = {code: idx for idx, code in idx_to_code.items()}
    mel_idx = code_to_idx.get(melanoma_code, 4)

    baseline_preds = np.argmax(probs, axis=1)
    baseline_metrics = compute_classification_metrics(
        targets, baseline_preds, idx_to_code, melanoma_code=melanoma_code
    )

    multipliers = np.ones(num_classes, dtype=np.float64)
    grid = np.geomspace(0.25, 4.0, num=search_steps)

    def _objective(mult: np.ndarray) -> tuple[bool, float, dict[str, Any]]:
        preds = apply_class_multipliers(probs, mult)
        m = compute_classification_metrics(
            targets, preds, idx_to_code, melanoma_code=melanoma_code
        )
        meets_floor = m["melanoma_recall"] >= min_melanoma_recall
        # Prioritize meeting melanoma recall floor; once met, maximize macro F1
        score = m["macro_f1"] if meets_floor else m["melanoma_recall"] - 1.0
        return meets_floor, score, m

    _, best_score, best_metrics = _objective(multipliers)

    # Coordinate ascent: tune melanoma first each round, then remaining classes
    class_order = [mel_idx] + [c for c in range(num_classes) if c != mel_idx]
    for _ in range(num_rounds):
        improved = False
        for c in class_order:
            best_val = multipliers[c]
            for candidate in grid:
                trial = multipliers.copy()
                trial[c] = candidate
                _, score, m = _objective(trial)
                if score > best_score + 1e-6:
                    best_score = score
                    best_val = candidate
                    best_metrics = m
                    improved = True
            multipliers[c] = best_val
        if not improved:
            break

    # Normalize multipliers around mean 1.0 for numerical cleanliness
    multipliers = multipliers / np.mean(multipliers)
    final_preds = apply_class_multipliers(probs, multipliers)
    final_metrics = compute_classification_metrics(
        targets, final_preds, idx_to_code, melanoma_code=melanoma_code
    )
    return [round(float(x), 6) for x in multipliers], baseline_metrics, final_metrics


def tune_thresholds(
    checkpoint_path: str | Path = "models/checkpoints/best_model.pth",
    data_config_path: str | Path = "configs/data_config.yaml",
    train_config_path: str | Path = "configs/train_config.yaml",
) -> Path:
    """Run post-hoc threshold tuning on val.csv and persist multipliers to thresholds.json."""
    with open(data_config_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    with open(train_config_path, "r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    tt_cfg = train_cfg.get("threshold_tuning", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    image_size = int(ckpt.get("image_size", data_cfg["preprocessing"]["image_size"]))
    num_classes = int(ckpt["num_classes"])
    idx_to_code = {info["index"]: code for code, info in data_cfg["classes"].items()}

    metadata_encoder = (
        ClinicalMetadataEncoder.from_dict(ckpt["metadata_encoder"])
        if ckpt.get("metadata_encoder")
        else None
    )

    model = build_model(
        backbone=ckpt["backbone"],
        num_classes=num_classes,
        pretrained=False,
        dropout=float(ckpt.get("dropout", 0.35)),
        drop_path_rate=0.0,
        metadata_dim=int(ckpt.get("metadata_dim", 0)),
        metadata_hidden_dim=int(ckpt.get("metadata_hidden_dim", 64)),
        fusion_hidden_dim=int(ckpt.get("fusion_hidden_dim", 256)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    val_csv = Path(data_cfg["paths"]["splits_dir"]) / "val.csv"
    val_ds = SkinLesionDataset(
        val_csv,
        transform=get_eval_transforms(image_size),
        metadata_encoder=metadata_encoder,
    )
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    all_probs: list[np.ndarray] = []
    all_targets: list[int] = []

    with torch.inference_mode():
        for images, metadata, labels in tqdm(val_loader, desc="Val probs for threshold tuning"):
            images = images.to(device)
            meta_input = metadata.to(device) if model.use_metadata else None
            logits = model(images, meta_input)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_targets.extend(labels.tolist())

    probs_arr = np.concatenate(all_probs, axis=0)
    targets_arr = np.asarray(all_targets, dtype=int)

    mel_code = str(tt_cfg.get("melanoma_code", "mel"))
    min_mel_recall = float(tt_cfg.get("min_melanoma_recall", 0.85))
    search_steps = int(tt_cfg.get("search_steps", 41))

    multipliers, before_m, after_m = optimize_class_multipliers(
        probs=probs_arr,
        targets=targets_arr,
        idx_to_code=idx_to_code,
        melanoma_code=mel_code,
        min_melanoma_recall=min_mel_recall,
        search_steps=search_steps,
    )

    output_path = Path(tt_cfg.get("output_path", "models/checkpoints/thresholds.json"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "classes": [idx_to_code[i] for i in range(num_classes)],
        "class_multipliers": multipliers,
        "melanoma_code": mel_code,
        "min_melanoma_recall": min_mel_recall,
        "val_before_tuning": before_m,
        "val_after_tuning": after_m,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logger.info(
        "Threshold tuning complete | Val F1: %.4f -> %.4f | Val Mel Recall: %.4f -> %.4f | Saved to %s",
        before_m["macro_f1"],
        after_m["macro_f1"],
        before_m["melanoma_recall"],
        after_m["melanoma_recall"],
        output_path,
    )
    return output_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    tune_thresholds()
