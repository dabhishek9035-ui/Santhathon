"""Two-stage PyTorch CUDA training & imbalance-aware fine-tuning for EfficientNet-B0/B2.

Stage 1: Pretrained EfficientNet-B0/B2 + AdamW (L2 + momentum betas) + Cosine/OneCycleLR
         + Dropout + Class-Weighted CE or Focal Loss (+ Clinical Metadata Fusion).
Stage 2: Fine-tuning with differential LRs + Imbalance-Aware Loss (Logit-Adjusted CE or
         Class-Balanced Focal Loss) + Clinical Metadata Fusion.

Optimized for NVIDIA CUDA GPUs with AMP, TF32, gradient accumulation, and pinned memory.
Logs accuracy, balanced accuracy, macro F1, macro precision, and melanoma recall every epoch.
"""

from __future__ import annotations

import json
import logging
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from pipelines.preprocessing.transforms import get_eval_transforms, get_train_transforms
from pipelines.training.dataset import SkinLesionDataset, get_class_counts
from pipelines.training.losses import build_loss
from pipelines.training.metadata import ClinicalMetadataEncoder
from pipelines.training.metrics import compute_classification_metrics
from pipelines.training.model import SkinLesionMultimodalNet, build_model

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_device(preference: str = "cuda") -> torch.device:
    """Resolve and optimize CUDA device (TF32 + cuDNN benchmark)."""
    pref = preference.strip().lower()
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was explicitly requested in train_config.yaml, but no GPU is available.")
        device = torch.device("cuda")
    elif pref == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        logger.info(
            "Using CUDA GPU: %s (%.1f GB VRAM, CUDA %s, PyTorch %s)",
            props.name,
            vram_gb,
            torch.version.cuda,
            torch.__version__,
        )
    else:
        logger.warning("Running on CPU. Training will be significantly slower than CUDA.")
    return device


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    epochs: int,
    steps_per_epoch: int,
    max_lr: float | list[float],
    pct_start: float = 0.2,
) -> tuple[torch.optim.lr_scheduler.LRScheduler, bool]:
    """Return (scheduler, step_per_optimizer_step)."""
    name = scheduler_name.strip().lower()
    if name == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            epochs=epochs,
            steps_per_epoch=max(steps_per_epoch, 1),
            pct_start=pct_start,
            anneal_strategy="cos",
        )
        return scheduler, True
    if name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(epochs, 1),
            eta_min=1e-6,
        )
        return scheduler, False
    raise ValueError(f"Unsupported scheduler '{scheduler_name}'. Choose 'cosine' or 'onecycle'.")


def _run_epoch(
    model: SkinLesionMultimodalNet,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    idx_to_code: dict[int, str],
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    batch_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    grad_accum_steps: int = 1,
    metadata_dropout_prob: float = 0.0,
    unknown_meta_tensor: torch.Tensor | None = None,
) -> dict[str, Any]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []
    num_batches = len(loader)

    if is_train:
        optimizer.zero_grad(set_to_none=True)

    for step_idx, (images, metadata, labels) in enumerate(
        tqdm(loader, desc="Train" if is_train else "Val", leave=False), start=1
    ):
        images = images.to(device, non_blocking=True)
        meta_input = metadata.to(device, non_blocking=True) if model.use_metadata else None
        if (
            is_train
            and meta_input is not None
            and metadata_dropout_prob > 0.0
            and unknown_meta_tensor is not None
        ):
            drop_mask = torch.rand(meta_input.size(0), device=device) < metadata_dropout_prob
            if drop_mask.any():
                meta_input = meta_input.clone()
                meta_input[drop_mask] = unknown_meta_tensor
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(is_train):
            use_amp = scaler is not None and device.type == "cuda"
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images, meta_input)
                raw_loss = criterion(logits, labels)
                loss = raw_loss / grad_accum_steps if is_train else raw_loss

            if is_train:
                if scaler is not None and device.type == "cuda":
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                if step_idx % grad_accum_steps == 0 or step_idx == num_batches:
                    if scaler is not None and device.type == "cuda":
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                    if batch_scheduler is not None:
                        batch_scheduler.step()

        total_loss += raw_loss.item() * images.size(0)
        preds = logits.argmax(dim=1).detach().cpu().tolist()
        all_preds.extend(preds)
        all_targets.extend(labels.detach().cpu().tolist())

    avg_loss = total_loss / max(len(all_targets), 1)
    metrics = compute_classification_metrics(all_targets, all_preds, idx_to_code)
    metrics["loss"] = avg_loss
    return metrics


def _save_checkpoint(
    path: Path,
    model: SkinLesionMultimodalNet,
    epoch: int,
    stage: str,
    image_size: int,
    m_cfg: dict[str, Any],
    val_metrics: dict[str, Any],
    metadata_encoder: ClinicalMetadataEncoder | None,
) -> None:
    torch.save(
        {
            "stage": stage,
            "epoch": epoch,
            "backbone": m_cfg["backbone"],
            "num_classes": int(m_cfg["num_classes"]),
            "dropout": float(m_cfg["dropout"]),
            "drop_path_rate": float(m_cfg.get("drop_path_rate", 0.0)),
            "use_metadata": bool(model.use_metadata),
            "metadata_dim": int(model.metadata_dim),
            "metadata_hidden_dim": int(m_cfg.get("metadata_hidden_dim", 64)),
            "fusion_hidden_dim": int(m_cfg.get("fusion_hidden_dim", 256)),
            "metadata_encoder": metadata_encoder.to_dict() if metadata_encoder else None,
            "image_size": image_size,
            "model_state_dict": model.state_dict(),
            "val_metrics": val_metrics,
        },
        path,
    )


def _run_training_loop(
    stage_name: str,
    model: SkinLesionMultimodalNet,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step_per_batch: bool,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    idx_to_code: dict[int, str],
    epochs: int,
    patience: int,
    grad_accum_steps: int,
    checkpoint_path: Path,
    image_size: int,
    m_cfg: dict[str, Any],
    metadata_encoder: ClinicalMetadataEncoder | None,
    metadata_dropout_prob: float = 0.0,
) -> tuple[list[dict[str, Any]], float]:
    best_f1 = -1.0
    no_improve = 0
    history: list[dict[str, Any]] = []
    unknown_meta_tensor = (
        torch.from_numpy(
            metadata_encoder.encode_record(age=None, sex="unknown", localization="unknown")
        ).to(device)
        if metadata_encoder is not None and metadata_dropout_prob > 0.0
        else None
    )

    for epoch in range(1, epochs + 1):
        train_m = _run_epoch(
            model,
            train_loader,
            criterion,
            device,
            idx_to_code,
            optimizer=optimizer,
            scaler=scaler,
            batch_scheduler=scheduler if step_per_batch else None,
            grad_accum_steps=grad_accum_steps,
            metadata_dropout_prob=metadata_dropout_prob,
            unknown_meta_tensor=unknown_meta_tensor,
        )
        val_m = _run_epoch(model, val_loader, criterion, device, idx_to_code)
        if not step_per_batch:
            scheduler.step()

        logger.info(
            "[%s] Epoch %d/%d | "
            "Train: loss=%.4f acc=%.4f f1=%.4f prec=%.4f mel_rec=%.4f | "
            "Val: loss=%.4f acc=%.4f f1=%.4f prec=%.4f mel_rec=%.4f",
            stage_name,
            epoch,
            epochs,
            train_m["loss"],
            train_m["accuracy"],
            train_m["macro_f1"],
            train_m["macro_precision"],
            train_m["melanoma_recall"],
            val_m["loss"],
            val_m["accuracy"],
            val_m["macro_f1"],
            val_m["macro_precision"],
            val_m["melanoma_recall"],
        )

        history.append({"stage": stage_name, "epoch": epoch, "train": train_m, "val": val_m})

        if val_m["macro_f1"] > best_f1:
            best_f1 = val_m["macro_f1"]
            no_improve = 0
            _save_checkpoint(
                path=checkpoint_path,
                model=model,
                epoch=epoch,
                stage=stage_name,
                image_size=image_size,
                m_cfg=m_cfg,
                val_metrics=val_m,
                metadata_encoder=metadata_encoder,
            )
            logger.info(
                "[%s] Saved new best checkpoint to %s (val_f1=%.4f, val_mel_recall=%.4f)",
                stage_name,
                checkpoint_path,
                val_m["macro_f1"],
                val_m["melanoma_recall"],
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(
                    "[%s] Early stopping triggered after %d epochs without F1 improvement.",
                    stage_name,
                    patience,
                )
                break

    return history, best_f1


def train(
    data_config_path: str | Path = "configs/data_config.yaml",
    train_config_path: str | Path = "configs/train_config.yaml",
    run_finetune: bool | None = None,
) -> Path:
    """Run Stage 1 CUDA training and (optionally) Stage 2 imbalance-aware fine-tuning."""
    with open(data_config_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    with open(train_config_path, "r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    m_cfg = train_cfg["model"]
    t_cfg = train_cfg["training"]
    ft_cfg = train_cfg.get("finetuning", {})
    o_cfg = train_cfg["output"]
    set_seed(int(t_cfg["seed"]))

    device = configure_device(str(t_cfg.get("device", "cuda")))
    pin_memory = device.type == "cuda"
    num_workers = int(t_cfg.get("num_workers", 2))
    grad_accum_steps = max(1, int(t_cfg.get("grad_accum_steps", 1)))

    splits_dir = Path(data_cfg["paths"]["splits_dir"])
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    image_size = int(data_cfg["preprocessing"]["image_size"])
    num_classes = int(m_cfg["num_classes"])
    idx_to_code = {info["index"]: code for code, info in data_cfg["classes"].items()}

    use_metadata = bool(m_cfg.get("use_metadata", True))
    metadata_encoder = (
        ClinicalMetadataEncoder.fit(pd.read_csv(train_csv)) if use_metadata else None
    )
    metadata_dim = metadata_encoder.output_dim if metadata_encoder else 0

    train_ds = SkinLesionDataset(
        train_csv,
        transform=get_train_transforms(image_size),
        metadata_encoder=metadata_encoder,
    )
    val_ds = SkinLesionDataset(
        val_csv,
        transform=get_eval_transforms(image_size),
        metadata_encoder=metadata_encoder,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(t_cfg["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        drop_last=len(train_ds) > int(t_cfg["batch_size"]),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(t_cfg["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    model = build_model(
        backbone=m_cfg["backbone"],
        num_classes=num_classes,
        pretrained=bool(m_cfg["pretrained"]),
        dropout=float(m_cfg["dropout"]),
        drop_path_rate=float(m_cfg.get("drop_path_rate", 0.0)),
        metadata_dim=metadata_dim,
        metadata_hidden_dim=int(m_cfg.get("metadata_hidden_dim", 64)),
        fusion_hidden_dim=int(m_cfg.get("fusion_hidden_dim", 256)),
    ).to(device)

    class_counts = get_class_counts(train_csv, num_classes=num_classes)
    ckpt_dir = Path(o_cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stage1_path = ckpt_dir / o_cfg.get("stage1_model_name", "stage1_best.pth")
    best_path = ckpt_dir / o_cfg["best_model_name"]

    scaler = (
        torch.amp.GradScaler("cuda")
        if t_cfg.get("use_mixed_precision", True) and device.type == "cuda"
        else None
    )

    opt_steps_per_epoch = math.ceil(len(train_loader) / grad_accum_steps)

    # ---- Stage 1: Initial Training ----
    stage1_criterion = build_loss(
        loss_name=t_cfg.get("loss", "focal"),
        class_counts=class_counts,
        device=device,
        focal_gamma=float(t_cfg.get("focal_gamma", 2.0)),
        label_smoothing=float(t_cfg.get("label_smoothing", 0.0)),
    )
    stage1_betas = tuple(float(b) for b in t_cfg.get("betas", [0.9, 0.999]))
    stage1_optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg["learning_rate"]),
        weight_decay=float(t_cfg["weight_decay"]),
        betas=stage1_betas,
    )
    stage1_scheduler, stage1_step_batch = _build_scheduler(
        optimizer=stage1_optimizer,
        scheduler_name=t_cfg.get("scheduler", "onecycle"),
        epochs=int(t_cfg["epochs"]),
        steps_per_epoch=opt_steps_per_epoch,
        max_lr=float(t_cfg.get("max_lr", t_cfg["learning_rate"])),
        pct_start=float(t_cfg.get("pct_start", 0.2)),
    )

    all_history, _ = _run_training_loop(
        stage_name="stage1_train",
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=stage1_criterion,
        optimizer=stage1_optimizer,
        scheduler=stage1_scheduler,
        step_per_batch=stage1_step_batch,
        scaler=scaler,
        device=device,
        idx_to_code=idx_to_code,
        epochs=int(t_cfg["epochs"]),
        patience=int(t_cfg["early_stopping_patience"]),
        grad_accum_steps=grad_accum_steps,
        checkpoint_path=stage1_path,
        image_size=image_size,
        m_cfg=m_cfg,
        metadata_encoder=metadata_encoder,
    )

    should_finetune = ft_cfg.get("enabled", True) if run_finetune is None else run_finetune
    if should_finetune:
        ft_history, ft_best_f1 = _run_stage2_finetune(
            stage1_path=stage1_path,
            best_path=best_path,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            class_counts=class_counts,
            ft_cfg=ft_cfg,
            m_cfg=m_cfg,
            device=device,
            scaler=scaler,
            idx_to_code=idx_to_code,
            opt_steps_per_epoch=opt_steps_per_epoch,
            grad_accum_steps=grad_accum_steps,
            image_size=image_size,
            metadata_encoder=metadata_encoder,
        )
        all_history.extend(ft_history)
    else:
        best_path.write_bytes(stage1_path.read_bytes())

    metrics_path = Path(o_cfg["metrics_path"])
    metrics_path.write_text(json.dumps(all_history, indent=2), encoding="utf-8")
    logger.info("Saved full training & fine-tuning metrics to %s", metrics_path)
    return best_path


def _run_stage2_finetune(
    stage1_path: Path,
    best_path: Path,
    model: SkinLesionMultimodalNet,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_counts: np.ndarray,
    ft_cfg: dict[str, Any],
    m_cfg: dict[str, Any],
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    idx_to_code: dict[int, str],
    opt_steps_per_epoch: int,
    grad_accum_steps: int,
    image_size: int,
    metadata_encoder: ClinicalMetadataEncoder | None,
) -> tuple[list[dict[str, Any]], float]:
    if device.type == "cuda":
        torch.cuda.empty_cache()

    logger.info("Loading best Stage 1 checkpoint from %s for Stage 2 fine-tuning.", stage1_path)
    stage1_ckpt = torch.load(stage1_path, map_location=device, weights_only=False)
    model.load_state_dict(stage1_ckpt["model_state_dict"])
    stage1_best_f1 = float(stage1_ckpt.get("val_metrics", {}).get("macro_f1", -1.0))

    freeze_backbone = bool(ft_cfg.get("freeze_backbone", True))
    for param in model.backbone_parameters():
        param.requires_grad = not freeze_backbone

    ft_criterion = build_loss(
        loss_name=ft_cfg.get("loss", "logit_adjusted"),
        class_counts=class_counts,
        device=device,
        focal_gamma=float(ft_cfg.get("focal_gamma", 2.0)),
        label_smoothing=0.0,
        logit_adjust_tau=float(ft_cfg.get("logit_adjust_tau", 0.5)),
        cb_beta=float(ft_cfg.get("cb_beta", 0.999)),
    )
    ft_betas = tuple(float(b) for b in ft_cfg.get("betas", [0.9, 0.999]))
    backbone_lr = float(ft_cfg.get("backbone_lr", 1e-5))
    head_lr = float(ft_cfg.get("head_lr", 1.5e-4))

    if freeze_backbone:
        logger.info("Stage 2: Backbone frozen — rebalancing metadata & classifier head (lr=%.6f).", head_lr)
        ft_optimizer = torch.optim.AdamW(
            list(model.head_parameters()),
            lr=head_lr,
            weight_decay=float(ft_cfg.get("weight_decay", 0.03)),
            betas=ft_betas,
        )
        max_lr: float | list[float] = head_lr
    else:
        ft_optimizer = torch.optim.AdamW(
            [
                {"params": list(model.backbone_parameters()), "lr": backbone_lr},
                {"params": list(model.head_parameters()), "lr": head_lr},
            ],
            weight_decay=float(ft_cfg.get("weight_decay", 0.03)),
            betas=ft_betas,
        )
        max_lr = [backbone_lr, head_lr]

    ft_scheduler, ft_step_batch = _build_scheduler(
        optimizer=ft_optimizer,
        scheduler_name=ft_cfg.get("scheduler", "cosine"),
        epochs=int(ft_cfg.get("epochs", 8)),
        steps_per_epoch=opt_steps_per_epoch,
        max_lr=max_lr,
    )

    metadata_dropout_prob = float(ft_cfg.get("metadata_dropout_prob", 0.0))
    if metadata_dropout_prob > 0.0:
        logger.info("Stage 2: Enabling %.0f%% random metadata dropout.", metadata_dropout_prob * 100)

    stage2_tmp_path = best_path.with_name("stage2_best.pth")
    ft_history, ft_best_f1 = _run_training_loop(
        stage_name="stage2_finetune",
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=ft_criterion,
        optimizer=ft_optimizer,
        scheduler=ft_scheduler,
        step_per_batch=ft_step_batch,
        scaler=scaler,
        device=device,
        idx_to_code=idx_to_code,
        epochs=int(ft_cfg.get("epochs", 8)),
        patience=int(ft_cfg.get("early_stopping_patience", 4)),
        grad_accum_steps=grad_accum_steps,
        checkpoint_path=stage2_tmp_path,
        image_size=image_size,
        m_cfg=m_cfg,
        metadata_encoder=metadata_encoder,
        metadata_dropout_prob=metadata_dropout_prob,
    )

    # Guard against regression: keep whichever checkpoint achieved higher validation Macro F1
    if stage2_tmp_path.exists() and ft_best_f1 >= stage1_best_f1:
        best_path.write_bytes(stage2_tmp_path.read_bytes())
        logger.info(
            "Promoted Stage 2 checkpoint to %s (val_f1=%.4f >= Stage 1 %.4f).",
            best_path,
            ft_best_f1,
            stage1_best_f1,
        )
    else:
        best_path.write_bytes(stage1_path.read_bytes())
        logger.info(
            "Kept Stage 1 checkpoint as %s (Stage 1 val_f1=%.4f > Stage 2 %.4f).",
            best_path,
            stage1_best_f1,
            ft_best_f1,
        )

    return ft_history, ft_best_f1


def finetune(
    data_config_path: str | Path = "configs/data_config.yaml",
    train_config_path: str | Path = "configs/train_config.yaml",
) -> Path:
    """Run Stage 2 imbalance-aware fine-tuning directly from an existing stage1_best.pth."""
    with open(data_config_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    with open(train_config_path, "r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    m_cfg = train_cfg["model"]
    t_cfg = train_cfg["training"]
    ft_cfg = train_cfg.get("finetuning", {})
    o_cfg = train_cfg["output"]
    set_seed(int(t_cfg["seed"]))

    device = configure_device(str(t_cfg.get("device", "cuda")))
    pin_memory = device.type == "cuda"
    num_workers = int(t_cfg.get("num_workers", 0))
    grad_accum_steps = max(1, int(t_cfg.get("grad_accum_steps", 1)))

    ckpt_dir = Path(o_cfg["checkpoint_dir"])
    stage1_path = ckpt_dir / o_cfg.get("stage1_model_name", "stage1_best.pth")
    best_path = ckpt_dir / o_cfg["best_model_name"]
    if not stage1_path.exists():
        raise FileNotFoundError(f"Stage 1 checkpoint not found at {stage1_path}.")

    stage1_ckpt = torch.load(stage1_path, map_location=device, weights_only=False)
    image_size = int(stage1_ckpt.get("image_size", data_cfg["preprocessing"]["image_size"]))
    num_classes = int(stage1_ckpt["num_classes"])
    idx_to_code = {info["index"]: code for code, info in data_cfg["classes"].items()}
    metadata_encoder = (
        ClinicalMetadataEncoder.from_dict(stage1_ckpt["metadata_encoder"])
        if stage1_ckpt.get("metadata_encoder")
        else None
    )

    splits_dir = Path(data_cfg["paths"]["splits_dir"])
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"

    train_ds = SkinLesionDataset(
        train_csv,
        transform=get_train_transforms(image_size),
        metadata_encoder=metadata_encoder,
    )
    val_ds = SkinLesionDataset(
        val_csv,
        transform=get_eval_transforms(image_size),
        metadata_encoder=metadata_encoder,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(t_cfg["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=len(train_ds) > int(t_cfg["batch_size"]),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(t_cfg["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = build_model(
        backbone=stage1_ckpt["backbone"],
        num_classes=num_classes,
        pretrained=False,
        dropout=float(stage1_ckpt.get("dropout", m_cfg["dropout"])),
        drop_path_rate=float(stage1_ckpt.get("drop_path_rate", 0.0)),
        metadata_dim=int(stage1_ckpt.get("metadata_dim", 0)),
        metadata_hidden_dim=int(stage1_ckpt.get("metadata_hidden_dim", 64)),
        fusion_hidden_dim=int(stage1_ckpt.get("fusion_hidden_dim", 256)),
    ).to(device)

    class_counts = get_class_counts(train_csv, num_classes=num_classes)
    scaler = (
        torch.amp.GradScaler("cuda")
        if t_cfg.get("use_mixed_precision", True) and device.type == "cuda"
        else None
    )
    opt_steps_per_epoch = math.ceil(len(train_loader) / grad_accum_steps)

    ft_history, _ = _run_stage2_finetune(
        stage1_path=stage1_path,
        best_path=best_path,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        class_counts=class_counts,
        ft_cfg=ft_cfg,
        m_cfg=m_cfg,
        device=device,
        scaler=scaler,
        idx_to_code=idx_to_code,
        opt_steps_per_epoch=opt_steps_per_epoch,
        grad_accum_steps=grad_accum_steps,
        image_size=image_size,
        metadata_encoder=metadata_encoder,
    )

    ft_metrics_path = ckpt_dir / "finetune_metrics.json"
    ft_metrics_path.write_text(json.dumps(ft_history, indent=2), encoding="utf-8")
    logger.info("Saved Stage 2 fine-tuning metrics to %s", ft_metrics_path)
    return best_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train()
