"""Health check endpoint."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify

health_bp = Blueprint("health", __name__)


@health_bp.get("/health")
def health_check():
    service = current_app.extensions["inference_service"]
    return jsonify(
        {
            "status": "ok",
            "model_loaded": service.is_loaded,
            "device": str(service.device),
            "checkpoint_path": str(service.checkpoint_path),
        }
    )
