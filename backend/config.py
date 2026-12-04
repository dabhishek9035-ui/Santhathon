"""Flask backend configuration."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


class Config:
    ENV = os.getenv("FLASK_ENV", "development")
    PORT = int(os.getenv("FLASK_PORT", "5000"))
    CORS_ORIGINS = [
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
        if origin.strip()
    ]
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB upload limit
    ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
    MODEL_CHECKPOINT_PATH = Path(
        os.getenv("MODEL_CHECKPOINT_PATH", "models/checkpoints/best_model.pth")
    )
    DATA_CONFIG_PATH = Path(os.getenv("DATA_CONFIG_PATH", "configs/data_config.yaml"))
    INFERENCE_CONFIG_PATH = Path(
        os.getenv("INFERENCE_CONFIG_PATH", "configs/inference_config.yaml")
    )
    DEVICE = os.getenv("DEVICE", "auto")
