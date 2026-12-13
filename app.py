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

ANIMAL_MODEL_NAME = "mobilenetv2-12.onnx"
ANIMAL_MODEL_URL = (
    "https://github.com/onnx/models/raw/main/validated/vision/"
    "classification/mobilenet/model/mobilenetv2-12.onnx"
)
ANIMAL_MODEL_CACHE_PATH = Path(tempfile.gettempdir()) / ANIMAL_MODEL_NAME

IMAGENET_LABELS_URL = (
    "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
)
IMAGENET_LABELS_CACHE_PATH = Path(tempfile.gettempdir()) / "imagenet_classes.txt"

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


ANIMAL_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("Dog", ("dog", "terrier", "retriever", "spaniel", "poodle", "hound", "shepherd", "bulldog", "beagle", "husky", "pug", "chihuahua", "collie", "corgi", "dachshund", "doberman", "boxer", "rottweiler", "dalmatian", "pomeranian", "malamute", "samoyed", "shih-tzu", "pekinese", "mastiff", "great_dane", "setter", "pointer", "schnauzer", "pinscher", "whippet", "greyhound", "borzoi", "akita", "chow", "keeshond", "papillon", "basenji", "leonberg", "newfoundland", "bernese", "appenzeller", "entlebucher", "groenendael", "malinois", "briard", "kelpie", "komondor", "kuvasz", "schipperke", "clumber", "vizsla", "weimaraner", "bloodhound", "bluetick", "coonhound", "redbone", "saluki", "afghan", "basset", "ibizan", "norwegian_elkhound", "otterhound", "rhodesian_ridgeback")),
    ("Cat", ("cat", "tabby", "tiger_cat", "persian_cat", "siamese_cat", "egyptian_cat", "lynx", "cougar", "puma")),
    ("Lion", ("lion",)),
    ("Tiger", ("tiger",)),
    ("Leopard", ("leopard", "jaguar", "cheetah")),
    ("Bear", ("bear", "polar_bear", "grizzly", "sloth_bear")),
    ("Wolf", ("wolf", "coyote", "dingo", "dhole", "hyena")),
    ("Fox", ("fox", "kit_fox", "red_fox", "arctic_fox", "grey_fox")),
    ("Horse", ("horse", "sorrel", "zebra", "mustang", "pony")),
    ("Cow", ("cow", "ox", "bull", "bison", "water_buffalo", "yak")),
    ("Sheep", ("sheep", "ram", "bighorn", "lamb")),
    ("Goat", ("goat", "ibex")),
    ("Pig", ("pig", "hog", "boar", "warthog")),
    ("Elephant", ("elephant", "tusker")),
    ("Monkey", ("monkey", "ape", "baboon", "chimpanzee", "gorilla", "orangutan", "gibbon", "macaque", "marmoset", "capuchin", "howler", "langur", "colobus", "proboscis", "squirrel_monkey", "spider_monkey", "titi", "patas", "guenon")),
    ("Rabbit", ("rabbit", "hare", "cottontail", "angora")),
    ("Deer", ("deer", "gazelle", "impala", "hartebeest", "elk", "moose")),
    ("Bird", ("bird", "eagle", "hawk", "owl", "falcon", "parrot", "macaw", "cockatoo", "lorikeet", "parakeet", "sparrow", "robin", "jay", "magpie", "crow", "raven", "swan", "goose", "duck", "pelican", "flamingo", "stork", "heron", "crane", "penguin", "ostrich", "peacock", "hen", "cock", "rooster", "chicken", "turkey", "pigeon", "dove", "woodpecker", "kingfisher", "hummingbird", "toucan", "vulture", "kite", "albatross", "seagull", "gull")),
    ("Fish", ("fish", "goldfish", "shark", "ray", "sturgeon", "salmon", "trout", "eel", "puffer", "lionfish", "anemone_fish", "gar", "tench", "barracouta", "coho")),
    ("Turtle", ("turtle", "tortoise", "terrapin", "loggerhead", "leatherback")),
    ("Frog", ("frog", "toad", "bullfrog", "tree_frog")),
    ("Snake", ("snake", "cobra", "python", "boa", "viper", "rattlesnake", "mamba", "adder", "garter_snake", "water_snake", "green_snake", "king_snake", "sea_snake")),
    ("Lizard", ("lizard", "iguana", "chameleon", "gecko", "komodo", "monitor", "alligator", "crocodile")),
    ("Insect", ("butterfly", "monarch", "bee", "ant", "beetle", "ladybug", "dragonfly", "grasshopper", "cricket", "mantis", "cockroach", "fly", "mosquito", "moth", "cicada", "weevil")),
    ("Spider", ("spider", "tarantula", "black_widow")),
    ("Squirrel", ("squirrel", "marmot", "beaver", "hamster", "guinea_pig", "mouse", "rat", "hedgehog", "porcupine")),
    ("Giraffe", ("giraffe",)),
    ("Kangaroo", ("kangaroo", "wallaby", "koala", "wombat")),
    ("Panda", ("panda", "giant_panda", "lesser_panda")),
    ("Camel", ("camel", "llama")),
    ("Hippopotamus", ("hippopotamus",)),
    ("Rhinoceros", ("rhinoceros",)),
    ("Whale", ("whale", "dolphin", "porpoise", "killer_whale", "orca")),
]


def _normalize_animal_label(raw_label: str) -> str | None:
    low = raw_label.strip().lower().replace(" ", "_")
    for normal_name, keywords in ANIMAL_GROUPS:
        for kw in keywords:
            if kw in low:
                return normal_name
    return None


class AnimalEngine:
    """Encapsulates animal / object identity classification using MobileNetV2 ONNX."""

    def __init__(self) -> None:
        self.session: ort.InferenceSession | None = None
        self.input_name: str = ""
        self.labels: list[str] = []
        self.ready = False

    def load(self) -> None:
        if not ANIMAL_MODEL_CACHE_PATH.exists():
            logger.info("Downloading %s to %s...", ANIMAL_MODEL_NAME, ANIMAL_MODEL_CACHE_PATH)
            urllib.request.urlretrieve(ANIMAL_MODEL_URL, ANIMAL_MODEL_CACHE_PATH)

        if not IMAGENET_LABELS_CACHE_PATH.exists():
            logger.info("Downloading ImageNet labels...")
            urllib.request.urlretrieve(IMAGENET_LABELS_URL, IMAGENET_LABELS_CACHE_PATH)

        self.labels = [
            line.strip()
            for line in IMAGENET_LABELS_CACHE_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.session = ort.InferenceSession(
            str(ANIMAL_MODEL_CACHE_PATH),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.ready = True
        logger.info("AnimalEngine loaded (%d classes).", len(self.labels))

    def predict(self, pil_image: Image.Image, top_k: int = 5) -> dict[str, Any]:
        if not self.ready or self.session is None:
            raise RuntimeError("Animal model is not loaded.")

        start = time.perf_counter()
        pil_rgb = ImageOps.exif_transpose(pil_image).convert("RGB")
        rgb_np = np.array(pil_rgb)

        # First check if a human face is detected
        human_faces = engine.detect_faces(rgb_np)
        is_human = len(human_faces) > 0

        img = pil_rgb.resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        nchw = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]

        outputs = self.session.run(None, {self.input_name: nchw})
        probs = _softmax(outputs[0][0])

        grouped_scores: dict[str, float] = {}
        for idx, prob in enumerate(probs):
            if idx < len(self.labels):
                normal_name = _normalize_animal_label(self.labels[idx])
                if normal_name:
                    grouped_scores[normal_name] = grouped_scores.get(normal_name, 0.0) + float(prob)

        sorted_animals = sorted(grouped_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        predictions = [
            {"label": name, "confidence": round(score * 100.0, 2)}
            for name, score in sorted_animals
            if score * 100.0 >= 0.5
        ]

        if is_human:
            top_prediction = "Human"
            confidence = 95.0
            predictions = [{"label": "Human", "confidence": 95.0}] + predictions[: top_k - 1]
        elif predictions:
            top_prediction = predictions[0]["label"]
            confidence = predictions[0]["confidence"]
        else:
            top_prediction = "Not an Animal / Unknown"
            confidence = 0.0

        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
        return {
            "is_human": is_human,
            "top_prediction": top_prediction,
            "confidence": confidence,
            "predictions": predictions,
            "inference_ms": elapsed_ms,
        }


animal_engine = AnimalEngine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.load()
    animal_engine.load()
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
        "status": "ok" if (engine.ready and animal_engine.ready) else "loading",
        "model": MODEL_NAME,
        "animal_model": ANIMAL_MODEL_NAME,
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


@app.post("/api/analyze-animal")
async def analyze_animal(file: UploadFile = File(...)) -> dict[str, Any]:
    if not animal_engine.ready:
        animal_engine.load()

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    try:
        pil_image = Image.open(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    return animal_engine.predict(pil_image)
