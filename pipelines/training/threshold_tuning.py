"""Post-hoc Temperature Scaling + additive Logit-Bias tuning on the validation split.

1. Fits a scalar calibration Temperature T minimizing validation NLL (Cross-Entropy).
2. Optimizes per-class additive logit biases (logits / T + bias) via coordinate ascent
   to maximize Macro F1 while enforcing a minimum melanoma (mel) recall floor.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from pipelines.preprocessing.transforms import get_eval_transforms
from pipelines.training.dataset import SkinLesionDataset
from pipelines.training.metadata import ClinicalMetadataEncoder
from pipelines.training.metrics import compute_classification_metrics
from pipelines.training.model import build_model
from pipelines.training.tta import predict_logits_with_tta

logger = logging.getLogger(__name__)


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> tuple[float, float, float]:
    """Fit scalar temperature T > 0 minimizing validation NLL. Returns (T, nll_before, nll_after)."""
    logits_t = torch.tensor(logits, dtype=torch.float32)
    targets_t = torch.tensor(targets, dtype=torch.long)

    nll_before = float(F.cross_entropy(logits_t, targets_t).item())
    log_temp = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
        loss = F.cross_entropy(logits_t / temp, targets_t)
        loss.backward()
        return loss

    optimizer.step(_closure)
    best_temp = float(torch.exp(log_temp).clamp(min=0.05, max=10.0).item())
    nll_after = float(F.cross_entropy(logits_t / best_temp, targets_t).item())
    return round(best_temp, 6), round(nll_before, 6), round(nll_after, 6)


def apply_temperature_and_bias(
    logits: np.ndarray,
    temperature: float = 1.0,
    logit_bias: np.ndarray | list[float] | None = None,
) -> np.ndarray:
    """Return predicted class indices from temperature-scaled + bias-adjusted logits."""
    scaled = logits / max(float(temperature), 1e-4)
    if logit_bias is not None:
        scaled = scaled + np.asarray(logit_bias, dtype=np.float64)
    return np.argmax(scaled, axis=1)


def apply_class_multipliers(
    probs: np.ndarray,
    multipliers: np.ndarray | list[float],
) -> np.ndarray:
    """Legacy helper: apply per-class probability multipliers and return argmax classes."""
    scaled = probs * np.asarray(multipliers, dtype=np.float64)
    return np.argmax(scaled, axis=1)


def optimize_logit_biases(
    logits: np.ndarray,
    targets: np.ndarray,
    idx_to_code: dict[int, str],
    temperature: float = 1.0,
    melanoma_code: str = "mel",
    min_melanoma_recall: float = 0.85,
    search_steps: int = 61,
    num_rounds: int = 4,
) -> tuple[list[float], dict[str, Any], dict[str, Any]]:
    """Coordinate ascent over additive logit biases with a melanoma recall constraint."""
    num_classes = logits.shape[1]
    code_to_idx = {code: idx for idx, code in idx_to_code.items()}
    mel_idx = code_to_idx.get(melanoma_code, 4)

    scaled_logits = logits / max(float(temperature), 1e-4)
    baseline_preds = np.argmax(scaled_logits, axis=1)
    baseline_metrics = compute_classification_metrics(
        targets, baseline_preds, idx_to_code, melanoma_code=melanoma_code
    )

    biases = np.zeros(num_classes, dtype=np.float64)
    grid = np.linspace(-2.5, 2.5, num=search_steps)

    def _objective(b: np.ndarray) -> tuple[bool, float, dict[str, Any]]:
        preds = np.argmax(scaled_logits + b, axis=1)
        m = compute_classification_metrics(
            targets, preds, idx_to_code, melanoma_code=melanoma_code
        )
        meets_floor = m["melanoma_recall"] >= min_melanoma_recall
        score = m["macro_f1"] if meets_floor else m["melanoma_recall"] - 1.0
        return meets_floor, score, m

    _, best_score, _ = _objective(biases)
    class_order = [mel_idx] + [c for c in range(num_classes) if c != mel_idx]

    for _ in range(num_rounds):
        improved = False
        for c in class_order:
            best_val = biases[c]
            for candidate in grid:
                trial = biases.copy()
                trial[c] = candidate
                _, score, _ = _objective(trial)
                if score > best_score + 1e-6:
                    best_score = score
                    best_val = candidate
                    improved = True
            biases[c] = best_val
        if not improved:
            break

    # Center biases around zero (adding a constant to all logits does not change argmax)
    biases = biases - np.mean(biases)
    final_preds = np.argmax(scaled_logits + biases, axis=1)
    final_metrics = compute_classification_metrics(
        targets, final_preds, idx_to_code, melanoma_code=melanoma_code
    )
    return [round(float(x), 6) for x in biases], baseline_metrics, final_metrics


def optimize_class_multipliers(
    probs: np.ndarray,
    targets: np.ndarray,
    idx_to_code: dict[int, str],
    melanoma_code: str = "mel",
    min_melanoma_recall: float = 0.85,
    search_steps: int = 41,
    num_rounds: int = 3,
) -> tuple[list[float], dict[str, Any], dict[str, Any]]:
    """Backwards-compatible probability-multiplier optimizer."""
    log_probs = np.log(np.clip(probs, 1e-12, 1.0))
    biases, before_m, after_m = optimize_logit_biases(
        logits=log_probs,
        targets=targets,
        idx_to_code=idx_to_code,
        temperature=1.0,
        melanoma_code=melanoma_code,
        min_melanoma_recall=min_melanoma_recall,
        search_steps=search_steps,
        num_rounds=num_rounds,
    )
    multipliers = np.exp(biases)
    multipliers = multipliers / np.mean(multipliers)
    return [round(float(x), 6) for x in multipliers], before_m, after_m


def tune_thresholds(
    checkpoint_path: str | Path = "models/checkpoints/best_model.pth",
    data_config_path: str | Path = "configs/data_config.yaml",
    train_config_path: str | Path = "configs/train_config.yaml",
) -> Path:
    """Run Temperature Scaling + additive Logit-Bias tuning on val.csv and save thresholds.json."""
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

    tta_views = int(tt_cfg.get("tta_views", 8))
    use_multiscale = bool(tt_cfg.get("use_multiscale_tta", True))
    all_logits: list[np.ndarray] = []
    all_targets: list[int] = []

    with torch.inference_mode():
        for images, metadata, labels in tqdm(
            val_loader,
            desc=f"Val logits ({tta_views}-view{' + multiscale' if use_multiscale else ''} TTA)",
        ):
            images = images.to(device, non_blocking=True)
            meta_input = metadata.to(device, non_blocking=True) if model.use_metadata else None
            logits = predict_logits_with_tta(
                model,
                images,
                meta_input,
                num_views=tta_views,
                use_multiscale=use_multiscale,
            )
            all_logits.append(logits.cpu().numpy())
            all_targets.extend(labels.tolist())

    logits_arr = np.concatenate(all_logits, axis=0)
    targets_arr = np.asarray(all_targets, dtype=int)

    temperature, nll_before, nll_after = fit_temperature(logits_arr, targets_arr)
    logger.info(
        "Temperature Scaling: T=%.4f | Val NLL: %.4f -> %.4f",
        temperature,
        nll_before,
        nll_after,
    )

    mel_code = str(tt_cfg.get("melanoma_code", "mel"))
    min_mel_recall = float(tt_cfg.get("min_melanoma_recall", 0.85))
    search_steps = int(tt_cfg.get("search_steps", 61))

    logit_biases, before_m, after_m = optimize_logit_biases(
        logits=logits_arr,
        targets=targets_arr,
        idx_to_code=idx_to_code,
        temperature=temperature,
        melanoma_code=mel_code,
        min_melanoma_recall=min_mel_recall,
        search_steps=search_steps,
    )

    output_path = Path(tt_cfg.get("output_path", "models/checkpoints/thresholds.json"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "classes": [idx_to_code[i] for i in range(num_classes)],
        "tta_views": tta_views,
        "use_multiscale_tta": use_multiscale,
        "temperature": temperature,
        "val_nll_before": nll_before,
        "val_nll_after": nll_after,
        "logit_biases": logit_biases,
        "melanoma_code": mel_code,
        "min_melanoma_recall": min_mel_recall,
        "val_before_tuning": before_m,
        "val_after_tuning": after_m,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logger.info(
        "Calibration & Logit-Bias tuning complete | Val F1: %.4f -> %.4f | Val Mel Recall: %.4f -> %.4f | Saved to %s",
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
