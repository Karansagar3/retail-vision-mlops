
from pathlib import Path
import os
import time

import cv2
import mlflow
from ultralytics import YOLO


# --------------------------------------------------
# Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "data" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Model loading
# --------------------------------------------------

if os.getenv("DOCKER_ENV", "").lower() == "true":

    # Docker environment: load packaged YOLO weights
    MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model weights not found: {MODEL_PATH}"
        )

    print("Loading YOLO model inside Docker...")
    model = YOLO(str(MODEL_PATH))

else:

    # Local environment: load model from MLflow Registry
    MLFLOW_TRACKING_URI = os.getenv(
        "MLFLOW_TRACKING_URI",
        f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    MODEL_URI = "models:/RetailVisionDetector/1"

    print("Loading Retail Vision model from MLflow Registry...")

    registered_model = mlflow.pyfunc.load_model(MODEL_URI)

    # Extract the underlying YOLO model
    model_wrapper = registered_model.unwrap_python_model()
    model = model_wrapper.model


print("Retail Vision model loaded successfully!")


# --------------------------------------------------
# Image inference
# --------------------------------------------------

def predict_image(
    image_path: Path,
    confidence_threshold: float = 0.25
):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Input image not found: {image_path}"
        )

    start_time = time.perf_counter()

    results = model.predict(
        source=str(image_path),
        conf=confidence_threshold,
        verbose=False
    )

    inference_time = time.perf_counter() - start_time

    result = results[0]

    detections = []

    for box in result.boxes:

        coordinates = box.xyxy[0].tolist()
        confidence = float(box.conf[0])
        class_id = int(box.cls[0])

        detections.append({
            "class_id": class_id,
            "class_name": model.names[class_id],
            "confidence": round(confidence, 4),
            "bounding_box": [
                round(value, 2) for value in coordinates
            ]
        })

    # Generate annotated image
    annotated_image = result.plot(
        labels=False,
        conf=False,
        line_width=2
    )

    output_path = OUTPUT_DIR / f"{image_path.stem}_detected.jpg"

    success = cv2.imwrite(
        str(output_path),
        annotated_image
    )

    if not success:
        raise RuntimeError(
            f"Could not save annotated image: {output_path}"
        )

    return {
        "image": image_path.name,
        "detected_objects": len(detections),
        "inference_time_seconds": round(inference_time, 4),
        "detections": detections,
        "annotated_image": str(output_path)
    }
