"""Evaluate a trained multimodal checkpoint on the held-out external test split.

Reports accuracy, balanced accuracy, macro F1, macro precision, per-class recall
(highlighting melanoma recall), confusion matrix, and post-hoc threshold-tuned metrics.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from pipelines.preprocessing.transforms import get_eval_transforms
from pipelines.training.dataset import SkinLesionDataset
from pipelines.training.metadata import ClinicalMetadataEncoder
from pipelines.training.metrics import compute_classification_metrics
from pipelines.training.model import build_model
from pipelines.training.threshold_tuning import apply_class_multipliers, apply_temperature_and_bias
from pipelines.training.tta import predict_logits_with_tta

logger = logging.getLogger(__name__)


def evaluate(
    checkpoint_path: str | Path = "models/checkpoints/best_model.pth",
    data_config_path: str | Path = "configs/data_config.yaml",
    thresholds_path: str | Path | None = "models/checkpoints/thresholds.json",
    output_path: str | Path = "models/checkpoints/test_evaluation.json",
    tta_views: int = 8,
    use_multiscale_tta: bool = True,
) -> dict[str, Any]:
    with open(data_config_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    image_size = int(ckpt.get("image_size", data_cfg["preprocessing"]["image_size"]))
    num_classes = int(ckpt["num_classes"])
    idx_to_code = {info["index"]: code for code, info in data_cfg["classes"].items()}
    target_names = [idx_to_code[i] for i in range(num_classes)]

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

    test_csv = Path(data_cfg["paths"]["splits_dir"]) / "test.csv"
    test_ds = SkinLesionDataset(
        test_csv,
        transform=get_eval_transforms(image_size),
        metadata_encoder=metadata_encoder,
    )
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    all_logits: list[np.ndarray] = []
    all_targets: list[int] = []

    with torch.inference_mode():
        for images, metadata, labels in tqdm(
            test_loader,
            desc=f"Evaluating test split ({tta_views}-view{' + multiscale' if use_multiscale_tta else ''} TTA)",
        ):
            images = images.to(device, non_blocking=True)
            meta_input = metadata.to(device, non_blocking=True) if model.use_metadata else None
            logits = predict_logits_with_tta(
                model,
                images,
                meta_input,
                num_views=tta_views,
                use_multiscale=use_multiscale_tta,
            )
            all_logits.append(logits.cpu().numpy())
            all_targets.extend(labels.tolist())

    logits_arr = np.concatenate(all_logits, axis=0)
    targets_arr = np.asarray(all_targets, dtype=int)
    raw_preds = np.argmax(logits_arr, axis=1)

    raw_summary = compute_classification_metrics(targets_arr, raw_preds, idx_to_code)
    results: dict[str, Any] = {
        "classes": target_names,
        "raw_metrics": raw_summary,
        "raw_classification_report": classification_report(
            targets_arr,
            raw_preds,
            labels=list(range(num_classes)),
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        ),
        "raw_confusion_matrix": confusion_matrix(
            targets_arr, raw_preds, labels=list(range(num_classes))
        ).tolist(),
    }

    logger.info(
        "[Test Raw] acc=%.4f f1=%.4f prec=%.4f mel_rec=%.4f",
        raw_summary["accuracy"],
        raw_summary["macro_f1"],
        raw_summary["macro_precision"],
        raw_summary["melanoma_recall"],
    )

    if thresholds_path is not None and Path(thresholds_path).exists():
        t_data = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
        if "logit_biases" in t_data:
            temperature = float(t_data.get("temperature", 1.0))
            logit_biases = t_data["logit_biases"]
            tuned_preds = apply_temperature_and_bias(logits_arr, temperature, logit_biases)
            results["temperature"] = temperature
            results["logit_biases"] = logit_biases
        else:
            probs_arr = torch.softmax(torch.tensor(logits_arr), dim=1).numpy()
            multipliers = t_data["class_multipliers"]
            tuned_preds = apply_class_multipliers(probs_arr, multipliers)
            results["tuned_multipliers"] = multipliers

        tuned_summary = compute_classification_metrics(targets_arr, tuned_preds, idx_to_code)
        results["tuned_metrics"] = tuned_summary
        results["tuned_classification_report"] = classification_report(
            targets_arr,
            tuned_preds,
            labels=list(range(num_classes)),
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        )
        results["tuned_confusion_matrix"] = confusion_matrix(
            targets_arr, tuned_preds, labels=list(range(num_classes))
        ).tolist()
        logger.info(
            "[Test Tuned] acc=%.4f f1=%.4f prec=%.4f mel_rec=%.4f",
            tuned_summary["accuracy"],
            tuned_summary["macro_f1"],
            tuned_summary["macro_precision"],
            tuned_summary["melanoma_recall"],
        )

    Path(output_path).write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Test evaluation saved to %s", output_path)
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    evaluate()
