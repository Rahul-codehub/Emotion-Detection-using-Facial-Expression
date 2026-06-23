"""Utility helpers for the emotion detection project."""

from __future__ import annotations

import csv
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


# FER2013's official numeric label order.
EMOTION_LABELS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
]

IMAGE_SIZE = (48, 48)
MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "emotion_cnn.h5"
LABELS_PATH = MODEL_DIR / "labels.json"
DEFAULT_LOG_PATH = Path("logs") / "emotion_log.csv"


def configure_tensorflow_runtime() -> None:
    """Set TensorFlow runtime defaults before TensorFlow is imported."""
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    logging.getLogger("tensorflow").setLevel(logging.ERROR)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not exist and return it as a Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_labels(labels: Iterable[str], labels_path: str | Path = LABELS_PATH) -> None:
    """Save class labels beside the trained model."""
    labels_path = Path(labels_path)
    ensure_dir(labels_path.parent)
    labels_path.write_text(
        json.dumps({"labels": list(labels)}, indent=2),
        encoding="utf-8",
    )


def load_labels(labels_path: str | Path = LABELS_PATH) -> list[str]:
    """Load class labels from disk, falling back to FER2013 defaults."""
    labels_path = Path(labels_path)
    if not labels_path.exists():
        return EMOTION_LABELS.copy()

    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "labels" in payload:
        return list(payload["labels"])
    if isinstance(payload, list):
        return list(payload)

    raise ValueError(f"Invalid label file format: {labels_path}")


def load_face_detector(cascade_path: str | Path | None = None) -> cv2.CascadeClassifier:
    """Load an OpenCV Haar cascade face detector."""
    if cascade_path is None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    else:
        cascade_path = Path(cascade_path)

    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise FileNotFoundError(f"Could not load Haar cascade: {cascade_path}")
    return detector


def detect_faces(
    gray_frame: np.ndarray,
    detector: cv2.CascadeClassifier,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
) -> np.ndarray:
    """Detect faces in a grayscale frame and return them largest-first."""
    faces = detector.detectMultiScale(
        gray_frame,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    if len(faces) == 0:
        return faces
    return np.array(sorted(faces, key=lambda item: item[2] * item[3], reverse=True))


def preprocess_face(face_roi: np.ndarray, image_size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Resize, grayscale, normalize, and batch a detected face ROI."""
    if face_roi.size == 0:
        raise ValueError("Cannot preprocess an empty face ROI.")

    if len(face_roi.shape) == 3:
        face_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)

    resized = cv2.resize(face_roi, image_size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype("float32") / 255.0
    return np.expand_dims(normalized, axis=(0, -1))


def draw_prediction(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    label: str,
    confidence: float,
) -> None:
    """Draw the face box and emotion label onto a video frame."""
    x, y, width, height = box
    color = (0, 200, 120)
    text = f"{label}: {confidence * 100:.1f}%"

    cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)

    text_size, baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    text_width, text_height = text_size
    label_y = max(y, text_height + baseline + 8)

    cv2.rectangle(
        frame,
        (x, label_y - text_height - baseline - 8),
        (x + text_width + 10, label_y + baseline - 4),
        color,
        thickness=cv2.FILLED,
    )
    cv2.putText(
        frame,
        text,
        (x + 5, label_y - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )


def append_emotion_log(
    emotion: str,
    confidence: float,
    log_path: str | Path = DEFAULT_LOG_PATH,
) -> None:
    """Append a timestamped emotion prediction to a CSV log file."""
    log_path = Path(log_path)
    ensure_dir(log_path.parent)
    file_exists = log_path.exists()

    with log_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["timestamp", "emotion", "confidence"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), emotion, f"{confidence:.4f}"])
