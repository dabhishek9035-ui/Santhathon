"""Model Soup: weight-space interpolation between Stage 1 and Stage 2 checkpoints.

Evaluates blended weights alpha * stage1 + (1 - alpha) * stage2 on val.csv and
promotes the best-performing soup to best_model.pth with zero extra inference cost.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from pipelines.preprocessing.transforms import get_eval_transforms
from pipelines.training.dataset import SkinLesionDataset
from pipelines.training.metadata import ClinicalMetadataEncoder
from pipelines.training.metrics import compute_classification_metrics
from pipelines.training.model import build_model
from pipelines.training.tta import predict_logits_with_tta

logger = logging.getLogger(__name__)


def blend_state_dicts(
    state_a: dict[str, torch.Tensor],
    state_b: dict[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    """Return alpha * state_a + (1 - alpha) * state_b for floating-point tensors."""
    blended: dict[str, torch.Tensor] = {}
    for key in state_a:
        val_a = state_a[key]
        val_b = state_b[key]
        if torch.is_floating_point(val_a):
            blended[key] = alpha * val_a + (1.0 - alpha) * val_b
        else:
            blended[key] = val_b.clone()
    return blended


def build_model_soup(
    stage1_path: str | Path = "models/checkpoints/stage1_best.pth",
    stage2_path: str | Path = "models/checkpoints/stage2_best.pth",
    output_path: str | Path = "models/checkpoints/best_model.pth",
    data_config_path: str | Path = "configs/data_config.yaml",
    alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> Path:
    """Search weight interpolation ratios on val.csv and save the best soup checkpoint."""
    with open(data_config_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt1 = torch.load(stage1_path, map_location="cpu", weights_only=False)
    ckpt2 = torch.load(stage2_path, map_location="cpu", weights_only=False)

    image_size = int(ckpt2.get("image_size", data_cfg["preprocessing"]["image_size"]))
    num_classes = int(ckpt2["num_classes"])
    idx_to_code = {info["index"]: code for code, info in data_cfg["classes"].items()}

    metadata_encoder = (
        ClinicalMetadataEncoder.from_dict(ckpt2["metadata_encoder"])
        if ckpt2.get("metadata_encoder")
        else None
    )

    model = build_model(
        backbone=ckpt2["backbone"],
        num_classes=num_classes,
        pretrained=False,
        dropout=float(ckpt2.get("dropout", 0.35)),
        drop_path_rate=0.0,
        metadata_dim=int(ckpt2.get("metadata_dim", 0)),
        metadata_hidden_dim=int(ckpt2.get("metadata_hidden_dim", 64)),
        fusion_hidden_dim=int(ckpt2.get("fusion_hidden_dim", 256)),
    ).to(device)

    val_csv = Path(data_cfg["paths"]["splits_dir"]) / "val.csv"
    val_ds = SkinLesionDataset(
        val_csv,
        transform=get_eval_transforms(image_size),
        metadata_encoder=metadata_encoder,
    )
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    best_alpha = 0.0
    best_f1 = -1.0
    best_state = ckpt2["model_state_dict"]
    best_metrics: dict[str, object] = {}

    for alpha in alphas:
        blended = blend_state_dicts(ckpt1["model_state_dict"], ckpt2["model_state_dict"], alpha)
        model.load_state_dict(blended)
        model.eval()

        all_preds: list[int] = []
        all_targets: list[int] = []
        with torch.inference_mode():
            for images, metadata, labels in val_loader:
                images = images.to(device, non_blocking=True)
                meta_input = metadata.to(device, non_blocking=True) if model.use_metadata else None
                logits = predict_logits_with_tta(
                    model, images, meta_input, num_views=1, use_multiscale=False
                )
                all_preds.extend(logits.argmax(dim=1).cpu().tolist())
                all_targets.extend(labels.tolist())

        metrics = compute_classification_metrics(all_targets, all_preds, idx_to_code)
        logger.info(
            "Model Soup alpha=%.2f (stage1=%.0f%%, stage2=%.0f%%) | "
            "Val acc=%.4f f1=%.4f prec=%.4f mel_rec=%.4f",
            alpha,
            alpha * 100,
            (1.0 - alpha) * 100,
            metrics["accuracy"],
            metrics["macro_f1"],
            metrics["macro_precision"],
            metrics["melanoma_recall"],
        )

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_alpha = alpha
            best_state = blended
            best_metrics = metrics

    soup_ckpt = dict(ckpt2)
    soup_ckpt["stage"] = f"model_soup_a{best_alpha:.2f}"
    soup_ckpt["soup_alpha_stage1"] = best_alpha
    soup_ckpt["model_state_dict"] = best_state
    soup_ckpt["val_metrics"] = best_metrics

    out_path = Path(output_path)
    soup_copy = out_path.with_name("soup_model.pth")
    torch.save(soup_ckpt, soup_copy)
    torch.save(soup_ckpt, out_path)
    logger.info(
        "Saved best Model Soup (alpha=%.2f, val_f1=%.4f) to %s and %s",
        best_alpha,
        best_f1,
        soup_copy,
        out_path,
    )
    return out_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    build_model_soup()
