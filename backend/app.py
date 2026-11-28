"""
LungAI – FastAPI Backend Server
Exposes the required REST API endpoints:
- POST /upload
- POST /predict
- POST /segment
- POST /gradcam
- GET /model-performance
- GET /health

Run locally with:
  uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import json
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.preprocessing.ct_pipeline import ThoracicCTPreprocessor, CTScanValidationError
from backend.inference.predict import LungAIInferenceEngine

app = FastAPI(
    title="LungAI – Intelligent Lung Lesion Analysis API",
    description="Academic Deep Learning Backend for Thoracic CT Lesion Segmentation & Classification",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".dcm"}
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB

preprocessor = ThoracicCTPreprocessor(target_size=(256, 256))
engine = LungAIInferenceEngine()


async def _save_and_validate_upload(file: UploadFile) -> str:
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Supported formats: PNG, JPG, JPEG, and 2D/3D DICOM (.dcm).",
        )
    content = await file.read()
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=400, detail="Uploaded file exceeds the 25 MB size limit.")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    tmp.write(content)
    tmp.close()
    return tmp.name


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "LungAI Thoracic CT Analysis Backend",
        "trained_weights_loaded": engine.trained_weights_loaded,
        "mode": "TRAINED_INFERENCE" if engine.trained_weights_loaded else "DEMO_MODE",
        "checkpoint_path": engine.checkpoint_path,
        "supported_formats": ["PNG", "JPG", "JPEG", "DICOM (.dcm)"],
    }


@app.post("/upload")
async def upload_ct_scan(file: UploadFile = File(...)):
    tmp_path = await _save_and_validate_upload(file)
    try:
        prep = preprocessor.preprocess(tmp_path)
        return {
            "status": "validated",
            "filename": file.filename,
            "preprocessing": prep["metadata"],
            "trained_weights_loaded": engine.trained_weights_loaded,
            "mode": "TRAINED_INFERENCE" if engine.trained_weights_loaded else "DEMO_MODE",
        }
    except CTScanValidationError as e:
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/segment")
async def segment_ct_scan(file: UploadFile = File(...)):
    tmp_path = await _save_and_validate_upload(file)
    try:
        result = engine.analyze_ct_slice(tmp_path)
        return {
            "endpoint": "/segment",
            "trained_weights_loaded": result["trained_weights_loaded"],
            "mode": result["mode"],
            "segmentation_available": result.get("segmentation_available", True),
            "details": result,
        }
    except CTScanValidationError as e:
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/predict")
async def predict_lesion_class(file: UploadFile = File(...)):
    tmp_path = await _save_and_validate_upload(file)
    try:
        result = engine.analyze_ct_slice(tmp_path)
        return {
            "endpoint": "/predict",
            **result,
        }
    except CTScanValidationError as e:
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/gradcam")
async def generate_gradcam(file: UploadFile = File(...)):
    tmp_path = await _save_and_validate_upload(file)
    try:
        result = engine.analyze_ct_slice(tmp_path)
        return {
            "endpoint": "/gradcam",
            "trained_weights_loaded": result["trained_weights_loaded"],
            "mode": result["mode"],
            "explanation_disclaimer": "Grad-CAM heatmap indicates model spatial attention, not clinical proof of malignancy.",
            "details": result,
        }
    except CTScanValidationError as e:
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.get("/model-performance")
async def get_model_performance():
    history_path = os.path.join("backend", "checkpoints", "training_history.json")
    if not os.path.exists(history_path):
        return {
            "trained": False,
            "status": "Model not trained yet",
            "message": (
                "No training_history.json found in backend/checkpoints/. Run python -m backend.training.train "
                "on prepared LIDC-IDRI / LUNA16 data to populate measured performance metrics."
            ),
        }
    with open(history_path, "r", encoding="utf-8") as f:
        return json.load(f)
