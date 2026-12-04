"""PyTorch multimodal model loading and dermoscopic lesion inference service."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from pipelines.preprocessing.image_cleaning import preprocess_image
from pipelines.preprocessing.transforms import get_eval_transforms
from pipelines.training.metadata import ClinicalMetadataEncoder
from pipelines.training.model import SkinLesionMultimodalNet, build_model

logger = logging.getLogger(__name__)


class InferenceService:
    """Loads the trained EfficientNet multimodal checkpoint and optional tuned thresholds."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        data_config_path: str | Path,
        inference_config_path: str | Path,
        device_preference: str = "auto",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.data_cfg = self._load_yaml(data_config_path)
        self.inf_cfg = self._load_yaml(inference_config_path)
        self.device = self._resolve_device(device_preference)

        self.class_meta: dict[int, dict[str, Any]] = {
            info["index"]: {
                "code": code,
                "name": info["name"],
                "risk_level": info["risk_level"],
            }
            for code, info in self.data_cfg["classes"].items()
        }

        self.image_size = int(self.data_cfg["preprocessing"]["image_size"])
        self.apply_color_constancy = bool(
            self.data_cfg["preprocessing"].get("apply_color_constancy", True)
        )
        self.apply_hair_removal = bool(
            self.data_cfg["preprocessing"].get("apply_hair_removal", False)
        )
        self.transforms = get_eval_transforms(self.image_size)
        self.model: SkinLesionMultimodalNet | None = None
        self.metadata_encoder: ClinicalMetadataEncoder | None = None
        self.class_multipliers: np.ndarray | None = None

        self._try_load_model()
        self._try_load_thresholds()

    @staticmethod
    def _load_yaml(path: str | Path) -> dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    @staticmethod
    def _resolve_device(preference: str) -> torch.device:
        if preference == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if preference == "cpu":
            return torch.device("cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def _try_load_model(self) -> None:
        if not self.checkpoint_path.exists():
            logger.warning(
                "Model checkpoint not found at %s. API will start in degraded mode until trained.",
                self.checkpoint_path,
            )
            return

        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        backbone = ckpt.get("backbone", self.inf_cfg["model"]["backbone"])
        num_classes = int(ckpt.get("num_classes", self.inf_cfg["model"]["num_classes"]))
        self.image_size = int(ckpt.get("image_size", self.image_size))
        self.transforms = get_eval_transforms(self.image_size)

        if ckpt.get("metadata_encoder"):
            self.metadata_encoder = ClinicalMetadataEncoder.from_dict(ckpt["metadata_encoder"])

        model = build_model(
            backbone=backbone,
            num_classes=num_classes,
            pretrained=False,
            dropout=float(ckpt.get("dropout", 0.35)),
            drop_path_rate=0.0,
            metadata_dim=int(ckpt.get("metadata_dim", 0)),
            metadata_hidden_dim=int(ckpt.get("metadata_hidden_dim", 64)),
            fusion_hidden_dim=int(ckpt.get("fusion_hidden_dim", 256)),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(self.device).eval()
        self.model = model
        logger.info("Loaded model checkpoint %s (%s) on %s", self.checkpoint_path, backbone, self.device)

    def _try_load_thresholds(self) -> None:
        if not self.inf_cfg.get("inference", {}).get("use_tuned_thresholds", True):
            return
        t_path = Path(self.inf_cfg["model"].get("thresholds_path", "models/checkpoints/thresholds.json"))
        if t_path.exists():
            data = json.loads(t_path.read_text(encoding="utf-8"))
            self.class_multipliers = np.asarray(data["class_multipliers"], dtype=np.float64)
            logger.info("Loaded tuned class multipliers from %s", t_path)

    @torch.inference_mode()
    def predict(
        self,
        image_rgb: np.ndarray,
        age: float | str | None = None,
        sex: str | None = None,
        localization: str | None = None,
    ) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError("Model is not loaded.")

        cleaned = preprocess_image(
            image_rgb,
            image_size=self.image_size,
            apply_color_constancy=self.apply_color_constancy,
            apply_hair_removal=self.apply_hair_removal,
        )
        tensor = self.transforms(cleaned).unsqueeze(0).to(self.device)

        meta_tensor = None
        if self.model.use_metadata and self.metadata_encoder is not None:
            meta_vec = self.metadata_encoder.encode_record(
                age=age, sex=sex, localization=localization
            )
            meta_tensor = torch.from_numpy(meta_vec).unsqueeze(0).to(self.device)

        logits = self.model(tensor, meta_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        if self.class_multipliers is not None and len(self.class_multipliers) == len(probs):
            adjusted_scores = probs * self.class_multipliers
            top_idx = int(np.argmax(adjusted_scores))
        else:
            adjusted_scores = probs
            top_idx = int(np.argmax(probs))

        predictions = []
        for idx, prob in enumerate(probs):
            meta = self.class_meta[idx]
            predictions.append(
                {
                    "code": meta["code"],
                    "name": meta["name"],
                    "risk_level": meta["risk_level"],
                    "probability": round(float(prob), 6),
                    "adjusted_score": round(float(adjusted_scores[idx]), 6),
                }
            )

        top_prediction = predictions[top_idx]
        predictions.sort(key=lambda item: item["adjusted_score"], reverse=True)

        return {
            "top_prediction": top_prediction,
            "predictions": predictions,
            "thresholds_applied": self.class_multipliers is not None,
            "disclaimer": (
                "For research and educational use only. Not a substitute for professional "
                "dermatological diagnosis."
            ),
        }
