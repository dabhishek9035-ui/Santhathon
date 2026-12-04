"""Smoke tests for Flask backend routes."""

from backend.app import create_app


def test_health_endpoint_returns_ok():
    app = create_app()
    client = app.test_client()

    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "ok"
    assert "model_loaded" in payload


def test_predict_without_file_returns_400():
    app = create_app()
    client = app.test_client()

    response = client.post("/api/predict")
    assert response.status_code == 400
