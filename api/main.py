"""FastAPI service the React frontend calls. Run: uvicorn api.main:app --reload"""
import io
import os
import zipfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import UnidentifiedImageError

from src import config
from src.predict import predict_image
from src.utils import load_json

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
MODEL_PACKAGE = Path(
    os.getenv("MODEL_PACKAGE", str(config.OUT_DIR / "model_package.zip"))
)


def _allowed_origins():
    configured = os.getenv("CORS_ORIGINS")
    if configured:
        return [origin.strip() for origin in configured.split(",") if origin.strip()]
    return ["http://localhost:5173"]

app = FastAPI(title="AI vs Real Image Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_methods=["*"],
    allow_headers=["*"],
)


def ensure_model():
    """Extract the packaged ONNX model when it is not already available."""
    model_path = config.OUT_DIR / "model.onnx"
    config_path = config.OUT_DIR / "model_config.json"
    if model_path.is_file() and config_path.is_file():
        return
    if not MODEL_PACKAGE.is_file():
        raise FileNotFoundError(
            f"Model package not found at {MODEL_PACKAGE}. "
            "Run the packaging stage before starting the API."
        )

    required = {"model.onnx", "model_config.json"}
    with zipfile.ZipFile(MODEL_PACKAGE) as package:
        names = set(package.namelist())
        missing = required - names
        if missing:
            raise ValueError(
                f"Model package is missing: {', '.join(sorted(missing))}"
            )
        config.OUT_DIR.mkdir(parents=True, exist_ok=True)
        for name in required:
            (config.OUT_DIR / name).write_bytes(package.read(name))


@app.get("/health")
def health():
    model_ready = (
        (config.OUT_DIR / "model.onnx").is_file()
        and (config.OUT_DIR / "model_config.json").is_file()
    )
    return {"status": "ok", "model_ready": model_ready}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Choose a JPG, PNG or WEBP image.",
        )

    image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="This image is over 5 MB. Choose a smaller one.",
        )
    if not image_bytes:
        raise HTTPException(status_code=422, detail="The uploaded image is empty.")

    try:
        ensure_model()
    except (FileNotFoundError, ValueError, zipfile.BadZipFile) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        prediction = predict_image(io.BytesIO(image_bytes))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail="The uploaded file is not a valid image.",
        ) from exc

    model_config = load_json("model_config.json")
    fake_probability = prediction["p_ai"]
    return {
        "label": prediction["label"],
        "fake_probability": fake_probability,
        "probability_ai": fake_probability,
        "model": model_config.get("model", "unknown"),
        "gradcam": None,
    }
