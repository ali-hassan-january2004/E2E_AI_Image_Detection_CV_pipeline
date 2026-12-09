"""FastAPI service the React frontend calls. Run: uvicorn api.main:app --reload"""
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="AI vs Real Image Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # add your Vercel URL after deployment
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    # TODO: load models/checkpoints, preprocess with preprocessing_config.json,
    # run src.predict, optionally return a Grad-CAM overlay (base64).
    return {"label": "unknown", "probability_ai": None, "gradcam": None, "bytes_received": len(image_bytes)}
