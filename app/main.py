"""FastAPI service for YOLOv8 object detection.

Configuration (environment variables):
  MODEL_PATH       path to the ONNX model (default: models/yolov8n.onnx)
  ORT_PROVIDERS    comma-separated ONNX Runtime providers
                   (default: CPUExecutionProvider; use CUDAExecutionProvider on a GPU host)
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from app.detector import Detector

BASE_DIR = Path(__file__).resolve().parent.parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

detector: Detector | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    model_path = os.environ.get("MODEL_PATH", str(BASE_DIR / "models" / "yolov8n.onnx"))
    providers = [p.strip() for p in os.environ.get("ORT_PROVIDERS", "CPUExecutionProvider").split(",") if p.strip()]
    labels = json.loads((BASE_DIR / "app" / "coco_names.json").read_text())
    detector = Detector(model_path, labels, imgsz=640, providers=providers)
    yield
    detector = None


app = FastAPI(title="YOLOv8 detection service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    if detector is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ok", "providers": detector.active_providers, "classes": len(detector.labels)}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
):
    if detector is None:
        raise HTTPException(status_code=503, detail="model not loaded")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="file larger than 10 MB")

    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="could not decode image")

    detections = detector.detect(img, conf_thr=conf, iou_thr=iou)
    return {
        "image_size": {"width": int(img.shape[1]), "height": int(img.shape[0])},
        "count": len(detections),
        "detections": [d.__dict__ for d in detections],
    }
