"""Flask application factory and CLI entrypoint."""

from __future__ import annotations

import logging

from flask import Flask
from flask_cors import CORS

from backend.config import Config
from backend.routes.health import health_bp
from backend.routes.guide import guide_bp
from backend.routes.predict import predict_bp
from backend.services.inference_service import InferenceService


def create_app(config_class: type[Config] = Config) -> Flask:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    app = Flask(__name__)
    app.config.from_object(config_class)

    CORS(app, resources={r"/api/*": {"origins": app.config["CORS_ORIGINS"]}})

    inference_service = InferenceService(
        checkpoint_path=app.config["MODEL_CHECKPOINT_PATH"],
        data_config_path=app.config["DATA_CONFIG_PATH"],
        inference_config_path=app.config["INFERENCE_CONFIG_PATH"],
        device_preference=app.config["DEVICE"],
    )
    app.extensions["inference_service"] = inference_service

    app.register_blueprint(health_bp, url_prefix="/api")
    app.register_blueprint(guide_bp, url_prefix="/api")
    app.register_blueprint(predict_bp, url_prefix="/api")

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="0.0.0.0", port=Config.PORT, debug=Config.ENV == "development")
