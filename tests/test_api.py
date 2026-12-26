
from fastapi.testclient import TestClient
from app.main import app
from unittest.mock import patch

client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_invalid_file_format():
    response = client.post(
        "/predict",
        files={
            "file": ("document.pdf", b"dummy content", "application/pdf")
        }
    )

    assert response.status_code == 400
    assert "Only JPG, JPEG and PNG" in response.json()["detail"]


@patch("app.main.predict_image")
def test_valid_image_upload(mock_predict):
    mock_predict.return_value = {
        "image": "test.jpg",
        "detected_objects": 2,
        "inference_time_seconds": 0.5,
        "detections": [],
        "annotated_image": "test_detected.jpg"
    }

    response = client.post(
        "/predict",
        files={
            "file": ("test.jpg", b"fake image content", "image/jpeg")
        }
    )

    assert response.status_code == 200
    assert response.json()["detected_objects"] == 2

    mock_predict.assert_called_once()
