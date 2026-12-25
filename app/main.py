from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
import shutil
import uuid

from app.inference import predict_image

app = FastAPI(
    title="Retail Vision API",
    description="AI-powered retail shelf object detection",
    version="1.0.0"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "data" / "input"
INPUT_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/")
def home():
    return {
        "message": "Welcome to Retail Vision API",
        "status": "running"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    allowed_extensions = {".jpg", ".jpeg", ".png"}

    file_extension = Path(file.filename).suffix.lower()

    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are supported"
        )

    # Generate a unique filename to avoid overwriting uploads
    unique_filename = f"{uuid.uuid4().hex}{file_extension}"
    image_path = INPUT_DIR / unique_filename

    try:
        with image_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        results = predict_image(image_path)

        return results

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:
        await file.close()