from pathlib import Path
import pandas as pd
import mlflow

PROJECT_ROOT = Path(__file__).resolve().parent.parent

mlflow.set_tracking_uri(
    f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
)

MODEL_URI = "models:/RetailVisionDetector/1"

print("Loading model from MLflow Registry...")

model = mlflow.pyfunc.load_model(MODEL_URI)

print("Model loaded successfully!")

IMAGE_PATH = PROJECT_ROOT / "data" / "input" / "retail_shelf.jpg"

input_data = pd.DataFrame({
    "image_path": [str(IMAGE_PATH)]
})

print("\nRunning prediction...")

predictions = model.predict(input_data)

print("\nPrediction completed!")
print("Detected objects:", len(predictions))
print("First detection:", predictions[0] if predictions else "None")