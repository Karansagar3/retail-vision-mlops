
from pathlib import Path
from functools import lru_cache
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
# Model loading (Lazy loading)
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_model():

    # Docker environment: load packaged YOLO weights
    if os.getenv("DOCKER_ENV", "").lower() == "true":

        model_path = PROJECT_ROOT / "models" / "best.pt"

        if not model_path.exists():
            raise FileNotFoundError(
                f"YOLO model weights not found: {model_path}"
            )

        print("Loading YOLO model inside Docker...")

        model = YOLO(str(model_path))

    else:

        # Local environment: load model from MLflow Registry
        mlflow_tracking_uri = os.getenv(
            "MLFLOW_TRACKING_URI",
            f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
        )

        mlflow.set_tracking_uri(mlflow_tracking_uri)

        model_uri = "models:/RetailVisionDetector/1"

        print("Loading Retail Vision model from MLflow Registry...")

        registered_model = mlflow.pyfunc.load_model(model_uri)

        model_wrapper = registered_model.unwrap_python_model()

        model = model_wrapper.model

    print("Retail Vision model loaded successfully!")

    return model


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

    # Load model only when inference is requested
    model = load_model()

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
