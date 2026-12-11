"""FastAPI inference service for the fine-tuned action classifier.

    MODEL_DIR=artifacts/vit-har uvicorn serve.app:app --port 8000

Endpoints:
    GET  /health   liveness + which model is loaded
    GET  /labels   class names
    POST /predict  multipart image upload -> top-k actions with probabilities
"""
from __future__ import annotations

import io
import os
import time
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

MAX_BYTES = 10 * 1024 * 1024
STATE: dict = {}


class Prediction(BaseModel):
    label: str
    probability: float


class PredictResponse(BaseModel):
    predictions: list[Prediction]
    latency_ms: float


def load_model(model_dir: str) -> None:
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    STATE["processor"] = AutoImageProcessor.from_pretrained(model_dir)
    STATE["model"] = AutoModelForImageClassification.from_pretrained(model_dir).to(dev).eval()
    STATE["device"] = dev
    STATE["model_dir"] = model_dir


@asynccontextmanager
async def lifespan(_: FastAPI):
    if "model" not in STATE:  # tests may preload a model
        load_model(os.environ.get("MODEL_DIR", "artifacts/vit-har"))
    yield


app = FastAPI(title="Human action recognition", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": STATE.get("model_dir"), "device": STATE.get("device")}


@app.get("/labels")
def labels() -> list[str]:
    cfg = STATE["model"].config
    return [cfg.id2label[i] for i in range(cfg.num_labels)]


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...), top_k: int = Query(3, ge=1, le=15)) -> PredictResponse:
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "image larger than 10 MB")
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(415, "file is not a readable image")

    t0 = time.perf_counter()
    model, proc = STATE["model"], STATE["processor"]
    with torch.no_grad():
        px = proc(images=image, return_tensors="pt")["pixel_values"].to(STATE["device"])
        probs = model(pixel_values=px).logits.softmax(-1)[0].cpu()
    top = probs.topk(min(top_k, probs.numel()))
    preds = [Prediction(label=model.config.id2label[int(i)], probability=round(float(p), 4))
             for p, i in zip(top.values, top.indices)]
    return PredictResponse(predictions=preds, latency_ms=round((time.perf_counter() - t0) * 1000, 1))
