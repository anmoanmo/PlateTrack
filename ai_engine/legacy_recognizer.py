from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


CHARACTERS = [
    "京", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "皖", "闽", "赣", "鲁", "豫",
    "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新", "0", "1", "2",
    "3", "4", "5", "6", "7", "8", "9", "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M",
    "N", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
]
PLATE_LENGTH = 7
NUM_CLASSES = len(CHARACTERS)
INPUT_SIZE = (80, 240)


@dataclass(frozen=True)
class RecognitionResult:
    image: np.ndarray
    text: str
    raw_text: str
    avg_confidence: float
    min_confidence: float
    char_confidences: list[float]
    recognizer: str


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values.astype("float32") - values.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.clip(exp.sum(axis=-1, keepdims=True), 1e-12, None)


def _ensure_probabilities(values: np.ndarray) -> np.ndarray:
    values = np.array(values, dtype="float32").reshape(PLATE_LENGTH, NUM_CLASSES)
    if np.all(values >= 0) and np.allclose(values.sum(axis=-1), 1.0, atol=1e-3):
        return values
    return _softmax(values)


def _prediction_from_probabilities(image: np.ndarray, values: np.ndarray) -> RecognitionResult:
    probabilities = _ensure_probabilities(values)
    indices = np.argmax(probabilities, axis=-1)
    confidences = probabilities[np.arange(PLATE_LENGTH), indices]
    raw_text = "".join(CHARACTERS[int(index)] for index in indices)
    return RecognitionResult(
        image=image,
        text=raw_text[:2] + "·" + raw_text[2:],
        raw_text=raw_text,
        avg_confidence=float(np.mean(confidences)),
        min_confidence=float(np.min(confidences)),
        char_confidences=[float(value) for value in confidences],
        recognizer="legacy_keras_7char",
    )


class LegacyKerasPlateRecognizer:
    def __init__(self, weights_path: str | Path):
        from tensorflow import keras

        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"未找到兼容 Keras 识别器权重: {self.weights_path}")
        self.model = keras.models.load_model(str(self.weights_path))

    def warmup(self) -> None:
        self.model.predict(np.zeros((1, INPUT_SIZE[0], INPUT_SIZE[1], 3), dtype=np.float32), verbose=0)

    def predict(self, plate_images: Iterable[np.ndarray]) -> list[RecognitionResult]:
        predictions: list[RecognitionResult] = []
        for image in plate_images:
            if image is None or image.size == 0:
                continue
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            resized = cv2.resize(image, (INPUT_SIZE[1], INPUT_SIZE[0])).astype("float32") / 255.0
            output = self.model.predict(resized.reshape(1, INPUT_SIZE[0], INPUT_SIZE[1], 3), verbose=0)
            predictions.append(_prediction_from_probabilities(image, np.array(output)))
        return predictions
