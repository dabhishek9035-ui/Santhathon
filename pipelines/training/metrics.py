"""Evaluation metrics including accuracy, macro F1, macro precision, and melanoma recall."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    targets: list[int] | np.ndarray,
    preds: list[int] | np.ndarray,
    idx_to_code: dict[int, str],
    melanoma_code: str = "mel",
) -> dict[str, Any]:
    """Compute overall and per-class metrics with explicit melanoma recall tracking."""
    num_classes = len(idx_to_code)
    labels = list(range(num_classes))

    acc = float(accuracy_score(targets, preds))
    bal_acc = float(balanced_accuracy_score(targets, preds))
    macro_f1 = float(f1_score(targets, preds, labels=labels, average="macro", zero_division=0))
    macro_precision = float(
        precision_score(targets, preds, labels=labels, average="macro", zero_division=0)
    )
    per_class_recall_arr = recall_score(
        targets, preds, labels=labels, average=None, zero_division=0
    )
    per_class_recall = {
        idx_to_code[i]: float(per_class_recall_arr[i]) for i in range(num_classes)
    }
    melanoma_recall = float(per_class_recall.get(melanoma_code, 0.0))

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "macro_precision": macro_precision,
        "melanoma_recall": melanoma_recall,
        "per_class_recall": per_class_recall,
    }
