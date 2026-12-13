"""Face Emotion AI — Lightweight FastAPI backend with OpenCV + ONNX Runtime (Vercel-ready)."""

from __future__ import annotations

import io
import logging
import os
import tempfile
import time
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("face-emotion-ai")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

MODEL_NAME = "emotion-ferplus-8.onnx"
MODEL_URL = (
    "https://github.com/onnx/models/raw/main/validated/vision/"
    "body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
)
MODEL_CACHE_PATH = Path(tempfile.gettempdir()) / MODEL_NAME

EMOTION_LABELS = [
    "Happy",
    "Sad",
    "Angry",
    "Fear",
    "Surprise",
    "Disgust",
    "Neutral",
]

# FERPlus 8-class output order
FERPLUS_CLASSES = [
    "Neutral",
    "Happy",
    "Surprise",
    "Sad",
    "Angry",
    "Disgust",
    "Fear",
    "Contempt",
]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


class EmotionEngine:
    """Encapsulates face detection (OpenCV Haar) and emotion classification (ONNX FERPlus)."""

    def __init__(self) -> None:
        self.device = "cpu"
        self.session: ort.InferenceSession | None = None
        self.input_name: str = ""
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.ready = False

    def load(self) -> None:
        """Download (if needed) and load the ONNX emotion recognition model."""
        if not MODEL_CACHE_PATH.exists():
            logger.info("Downloading %s to %s...", MODEL_NAME, MODEL_CACHE_PATH)
            urllib.request.urlretrieve(MODEL_URL, MODEL_CACHE_PATH)

        logger.info("Loading ONNX model %s...", MODEL_CACHE_PATH)
        self.session = ort.InferenceSession(
            str(MODEL_CACHE_PATH),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.ready = True
        logger.info("ONNX model loaded successfully.")

    def detect_faces(self, rgb_image: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Detect face bounding boxes (x, y, w, h) in an RGB image."""
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(36, 36),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) == 0:
            return []
        return sorted(
            [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces],
            key=lambda b: b[2] * b[3],
            reverse=True,
        )

    def classify_crop(self, crop_pil: Image.Image) -> dict[str, float]:
        """Run ONNX FERPlus emotion classification on a cropped face PIL image."""
        if not self.ready or self.session is None:
            raise RuntimeError("Emotion model is not loaded.")

        gray = crop_pil.convert("L").resize((64, 64), Image.Resampling.BILINEAR)
        img_data = np.asarray(gray, dtype=np.float32).reshape(1, 1, 64, 64)

        outputs = self.session.run(None, {self.input_name: img_data})
        probs = _softmax(outputs[0][0])

        raw_scores = {
            FERPLUS_CLASSES[i]: float(probs[i]) for i in range(len(FERPLUS_CLASSES))
        }
        # Map 8-class FERPlus to our 7 canonical emotion categories and re-normalize
        scores_7 = {label: raw_scores.get(label, 0.0) for label in EMOTION_LABELS}
        total = sum(scores_7.values()) or 1.0
        return {
            label: round((val / total) * 100.0, 2) for label, val in scores_7.items()
        }

    def analyze_image(self, pil_image: Image.Image) -> dict[str, Any]:
        """Detect faces and predict facial expressions for each face."""
        start = time.perf_counter()
        pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
        width, height = pil_image.size
        rgb_np = np.array(pil_image)

        boxes = self.detect_faces(rgb_np)
        results: list[dict[str, Any]] = []

        for idx, (x, y, w, h) in enumerate(boxes):
            pad_x = int(w * 0.1)
            pad_y = int(h * 0.1)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(width, x + w + pad_x)
            y2 = min(height, y + h + pad_y)

            crop = pil_image.crop((x1, y1, x2, y2))
            scores = self.classify_crop(crop)
            dominant = max(scores, key=lambda k: scores[k])

            results.append(
                {
                    "face_id": idx + 1,
                    "box": {"x": x, "y": y, "w": w, "h": h},
                    "dominant_emotion": dominant,
                    "confidence": scores[dominant],
                    "emotions": scores,
                }
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
        return {
            "faces_detected": len(results),
            "image_size": {"width": width, "height": height},
            "inference_ms": elapsed_ms,
            "faces": results,
        }


engine = EmotionEngine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.load()
    yield


app = FastAPI(
    title="Face Emotion AI",
    description="Deep Learning Facial Expression Recognition API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok" if engine.ready else "loading",
        "model": MODEL_NAME,
        "device": engine.device,
        "emotions": EMOTION_LABELS,
    }


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)) -> dict[str, Any]:
    if not engine.ready:
        engine.load()

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    try:
        pil_image = Image.open(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    return engine.analyze_image(pil_image)
