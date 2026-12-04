"""Unit tests for losses, metadata fusion, EfficientNet model, metrics, and threshold tuning."""

import numpy as np
import pandas as pd
import torch

from pipelines.training.losses import build_loss
from pipelines.training.metadata import ClinicalMetadataEncoder
from pipelines.training.metrics import compute_classification_metrics
from pipelines.training.model import build_model
from pipelines.training.threshold_tuning import apply_class_multipliers, optimize_class_multipliers

IDX_TO_CODE = {0: "akiec", 1: "bcc", 2: "bkl", 3: "df", 4: "mel", 5: "nv", 6: "vasc"}


def test_all_losses_forward_and_backward():
    counts = [327, 514, 1099, 115, 1113, 6705, 142]
    device = torch.device("cpu")
    targets = torch.tensor([0, 4, 5, 6], dtype=torch.long)

    for loss_name in ("weighted_ce", "focal", "cb_focal", "logit_adjusted"):
        logits = torch.randn(4, 7, requires_grad=True)
        criterion = build_loss(loss_name, counts, device=device)
        loss = criterion(logits, targets)
        assert torch.isfinite(loss)
        loss.backward()
        assert logits.grad is not None


def test_metadata_encoder_fit_transform_and_serialization():
    df = pd.DataFrame(
        {
            "age": [45.0, np.nan, 70.0],
            "sex": ["male", "female", None],
            "localization": ["back", "face", "unseen_site"],
        }
    )
    encoder = ClinicalMetadataEncoder.fit(df)
    mat = encoder.transform_dataframe(df)
    assert mat.shape == (3, encoder.output_dim)
    assert np.isfinite(mat).all()

    restored = ClinicalMetadataEncoder.from_dict(encoder.to_dict())
    vec = restored.encode_record(age=None, sex="other", localization="back")
    assert vec.shape == (encoder.output_dim,)
    assert vec[1] == 1.0  # age_missing flag


def test_efficientnet_b0_multimodal_forward():
    model = build_model(
        backbone="efficientnet_b0",
        num_classes=7,
        pretrained=False,
        dropout=0.3,
        metadata_dim=20,
    )
    model.eval()
    images = torch.randn(2, 3, 224, 224)
    meta = torch.randn(2, 20)
    logits = model(images, meta)
    assert logits.shape == (2, 7)


def test_efficientnet_b2_cuda_amp_forward():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        backbone="efficientnet_b2",
        num_classes=7,
        pretrained=False,
        dropout=0.35,
        metadata_dim=20,
    ).to(device)
    model.eval()
    images = torch.randn(2, 3, 260, 260, device=device)
    meta = torch.randn(2, 20, device=device)
    with torch.inference_mode(), torch.amp.autocast(
        device_type=device.type, enabled=device.type == "cuda"
    ):
        logits = model(images, meta)
    assert logits.shape == (2, 7)
    assert logits.device.type == device.type


def test_metrics_and_threshold_tuning_boosts_melanoma_recall():
    rng = np.random.default_rng(42)
    n_samples = 70
    targets = np.repeat(np.arange(7), 10)
    probs = rng.uniform(0.01, 0.2, size=(n_samples, 7))
    for i, t in enumerate(targets):
        # Make melanoma slightly under-predicted initially so threshold tuning must boost it
        probs[i, t] = 0.28 if t == 4 else 0.75
        if t == 4:
            probs[i, 5] = 0.35
    probs = probs / probs.sum(axis=1, keepdims=True)

    multipliers, before_m, after_m = optimize_class_multipliers(
        probs=probs,
        targets=targets,
        idx_to_code=IDX_TO_CODE,
        melanoma_code="mel",
        min_melanoma_recall=0.85,
        search_steps=21,
    )
    assert len(multipliers) == 7
    assert after_m["melanoma_recall"] >= before_m["melanoma_recall"]
    assert after_m["melanoma_recall"] >= 0.85

    tuned_preds = apply_class_multipliers(probs, multipliers)
    checked = compute_classification_metrics(targets, tuned_preds, IDX_TO_CODE)
    assert "accuracy" in checked and "macro_f1" in checked and "macro_precision" in checked
