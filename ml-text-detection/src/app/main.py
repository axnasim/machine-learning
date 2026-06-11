from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

from universal_logger import get_logger, init

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel

logger = get_logger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

from src.data.dataset_loader import COCOZipDataset
from src.models.text_detection_model import build_model
from src.inference.inference import Predictor

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

NUM_CLASSES = 80
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.5"))
CHECKPOINT_PATH = os.getenv("CHECKPOINT_PATH", "")
DEVICE = os.getenv("DEVICE", "cpu")

ZIP_PATH = Path(__file__).parent.parent / "data" / "raw" / "mixed.v1i.coco-segmentation.zip"

# ---------------------------------------------------------------------------
# App state
# ---------------------------------------------------------------------------

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init(service_name="ml-text-detection", log_dir=".")
    try:
        dataset = COCOZipDataset(zip_path=ZIP_PATH)
        model = build_model(num_classes=NUM_CLASSES, pretrained=True, device=DEVICE)

        if CHECKPOINT_PATH:
            model.load(CHECKPOINT_PATH, device=DEVICE)

        _state["predictor"] = Predictor(
            model=model,
            categories=dataset.categories,
            score_threshold=SCORE_THRESHOLD,
            device=DEVICE,
        )
        _state["ready"] = True
    except Exception:
        logger.exception("Model failed to load — /detect will be unavailable")
        _state["ready"] = False
    yield
    _state.clear()


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="ML Text Detection",
    description="Detect objects and text regions in images using Faster R-CNN.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})

# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------


class DetectionResult(BaseModel):
    box: list[float]
    label: int
    score: float
    category: str


class DetectResponse(BaseModel):
    detections: list[DetectionResult]
    count: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    score_threshold: float
    device: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model_loaded=_state.get("ready", False),
        score_threshold=SCORE_THRESHOLD,
        device=DEVICE,
    )


@app.post("/detect", response_model=DetectResponse)
async def detect(file: UploadFile = File(...)):
    if not _state.get("ready"):
        raise HTTPException(status_code=503, detail="Model is not loaded. Check server logs.")

    if file.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(status_code=415, detail="Only JPEG and PNG images are supported.")

    contents = await file.read()

    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds the 10 MB size limit.")

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    try:
        predictor: Predictor = _state["predictor"]
        detections = predictor.predict(image)
    except Exception:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="Inference failed. Check server logs.")

    return DetectResponse(
        detections=[DetectionResult(**d.__dict__) for d in detections],
        count=len(detections),
    )
