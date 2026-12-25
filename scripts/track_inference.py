from pathlib import Path
import json
import mlflow

from app.inference import predict_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_PATH = PROJECT_ROOT / "data" / "input" / "retail_shelf.jpg"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Retail-Vision")

# Change this value for each experiment
confidence_threshold = 0.40

run_name = f"YOLOv8n-Confidence-{int(confidence_threshold * 100):03d}"

with mlflow.start_run(run_name=run_name):

    mlflow.log_param("model", "YOLOv8n")
    mlflow.log_param("confidence_threshold", confidence_threshold)
    mlflow.log_param("input_image", IMAGE_PATH.name)

    results = predict_image(
        IMAGE_PATH,
        confidence_threshold=confidence_threshold
    )

    mlflow.log_metric(
        "detected_objects",
        results["detected_objects"]
    )

    mlflow.log_metric(
        "inference_time_seconds",
        results["inference_time_seconds"]
    )

    json_path = OUTPUT_DIR / f"mlflow_results_{int(confidence_threshold * 100):03d}.json"

    with open(json_path, "w") as file:
        json.dump(results, file, indent=4)

    mlflow.log_artifact(str(json_path))
    mlflow.log_artifact(results["annotated_image"])

    print("\nMLflow experiment completed!")
    print("Model:", "YOLOv8n")
    print("Confidence threshold:", confidence_threshold)
    print("Detected objects:", results["detected_objects"])
    print("Inference time:", results["inference_time_seconds"])
    print("Run name:", run_name)