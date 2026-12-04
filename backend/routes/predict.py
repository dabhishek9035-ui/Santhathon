"""Image prediction endpoint supporting optional clinical metadata."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from backend.utils.image_utils import decode_uploaded_image, is_allowed_filename

predict_bp = Blueprint("predict", __name__)


@predict_bp.post("/predict")
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No image file provided under form field 'file'."}), 400

    file_storage = request.files["file"]
    if not file_storage.filename:
        return jsonify({"error": "Empty filename."}), 400

    if not is_allowed_filename(file_storage.filename, current_app.config["ALLOWED_EXTENSIONS"]):
        return jsonify({"error": "Unsupported file type. Upload a JPG or PNG image."}), 400

    service = current_app.extensions["inference_service"]
    if not service.is_loaded:
        return (
            jsonify(
                {
                    "error": "Model checkpoint not loaded. Train a model first and place weights at "
                    f"{service.checkpoint_path}."
                }
            ),
            503,
        )

    try:
        image_rgb = decode_uploaded_image(file_storage.read())
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    age = request.form.get("age")
    sex = request.form.get("sex")
    localization = request.form.get("localization")

    result = service.predict(image_rgb, age=age, sex=sex, localization=localization)
    return jsonify(result), 200
