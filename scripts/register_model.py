from pathlib import Path

import mlflow
import mlflow.pyfunc

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Retail-Vision")


class RetailVisionModel(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        self.model = YOLO(context.artifacts["weights"])

    def predict(self, context, model_input, params=None):

        image_path = model_input.iloc[0]["image_path"]

        results = self.model.predict(
            source=image_path,
            conf=0.25,
            verbose=False
        )

        detections = []

        for box in results[0].boxes:
            detections.append({
                "class_id": int(box.cls[0]),
                "confidence": float(box.conf[0]),
                "bounding_box": box.xyxy[0].tolist()
            })

        return detections


with mlflow.start_run(run_name="YOLOv8n-Model-Registration"):

    model_info = mlflow.pyfunc.log_model(
        name="retail_vision_detector",
        python_model=RetailVisionModel(),
        artifacts={
            "weights": str(MODEL_PATH)
        },
        registered_model_name="RetailVisionDetector",
        pip_requirements=[
            "mlflow==3.19.0",
            "ultralytics"
        ]
    )

    print("\nModel registered successfully!")
    print("Model URI:", model_info.model_uri)
    print("Registered name: RetailVisionDetector")