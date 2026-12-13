"""Face Emotion AI — FastAPI backend with OpenCV face detection and ViT emotion recognition."""

from __future__ import annotations

import io
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("face-emotion-ai")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODEL_ID = "trpakov/vit-face-expression"

EMOTION_LABELS = [
    "Happy",
    "Sad",
    "Angry",
    "Fear",
    "Surprise",
    "Disgust",
    "Neutral",
]

LABEL_NORMALIZATION = {
    "happy": "Happy",
    "sad": "Sad",
    "angry": "Angry",
    "fear": "Fear",
    "surprise": "Surprise",
    "disgust": "Disgust",
    "neutral": "Neutral",
}


class EmotionEngine:
    """Encapsulates face detection (OpenCV Haar) and emotion classification (ViT)."""

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor: AutoImageProcessor | None = None
        self.model: AutoModelForImageClassification | None = None
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.ready = False

    def load(self) -> None:
        """Load the HuggingFace ViT emotion recognition model."""
        logger.info("Loading model %s on %s...", MODEL_ID, self.device)
        self.processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
        self.model.to(self.device)
        self.model.eval()
        self.ready = True
        logger.info("Model loaded successfully.")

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
        # Sort largest faces first
        sorted_faces = sorted(
            [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces],
            key=lambda b: b[2] * b[3],
            reverse=True,
        )
        return sorted_faces

    def classify_crop(self, crop_pil: Image.Image) -> dict[str, float]:
        """Run ViT emotion classification on a cropped face PIL image."""
        if not self.ready or self.processor is None or self.model is None:
            raise RuntimeError("Emotion model is not loaded.")

        inputs = self.processor(images=crop_pil, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0].cpu().tolist()

        id2label = self.model.config.id2label
        scores: dict[str, float] = {label: 0.0 for label in EMOTION_LABELS}
        for idx, prob in enumerate(probs):
            raw_label = str(id2label.get(idx, "")).strip().lower()
            norm_label = LABEL_NORMALIZATION.get(raw_label)
            if norm_label:
                scores[norm_label] = round(float(prob) * 100.0, 2)
        return scores

    def analyze_image(self, pil_image: Image.Image) -> dict[str, Any]:
        """Detect faces and predict facial expressions for each face."""
        start = time.perf_counter()
        pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
        width, height = pil_image.size
        rgb_np = np.array(pil_image)

        boxes = self.detect_faces(rgb_np)
        results: list[dict[str, Any]] = []

        for idx, (x, y, w, h) in enumerate(boxes):
            pad_x = int(w * 0.12)
            pad_y = int(h * 0.12)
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

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok" if engine.ready else "loading",
        "model": MODEL_ID,
        "device": engine.device,
        "emotions": EMOTION_LABELS,
    }


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)) -> dict[str, Any]:
    if not engine.ready:
        raise HTTPException(status_code=503, detail="Model is still loading.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    try:
        pil_image = Image.open(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    return engine.analyze_image(pil_image)
