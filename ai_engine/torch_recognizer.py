from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ai_engine.legacy_recognizer import RecognitionResult
from training.models.crnn import PlateCrnn


class TorchCrnnPlateRecognizer:
    """加载远端 CBLPRD 训练得到的 CRNN+CTC 车牌识别器。"""

    name = "crnn_ctc"

    def __init__(self, weights_path: str | Path, device: str = ""):
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"未找到 CRNN 识别器权重: {self.weights_path}")
        self.device = _select_device(device)
        try:
            checkpoint = torch.load(self.weights_path, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(self.weights_path, map_location=self.device)
        self.config = checkpoint.get("config", {})
        self.vocab = checkpoint["vocab"]
        self.index_to_char = {int(key): value for key, value in self.vocab["index_to_char"].items()}
        self.image_size = tuple(int(value) for value in self.config.get("image_size", [48, 128]))
        self.model = PlateCrnn(
            num_classes=len(self.vocab["characters"]) + 1,
            hidden_size=int(self.config.get("hidden_size", 128)),
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    def warmup(self) -> None:
        image = torch.zeros((1, 3, self.image_size[0], self.image_size[1]), dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            self.model(image)

    def predict(self, plate_images: Iterable[np.ndarray]) -> list[RecognitionResult]:
        images = [image for image in plate_images if image is not None and image.size > 0]
        if not images:
            return []
        tensor = torch.cat([self._preprocess(image) for image in images], dim=0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = F.softmax(logits, dim=-1)
        return [
            self._decode_prediction(image, probabilities[:, index, :])
            for index, image in enumerate(images)
        ]

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        height, width = self.image_size
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
        return torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0)

    def _decode_prediction(self, image: np.ndarray, probabilities: torch.Tensor) -> RecognitionResult:
        indices = torch.argmax(probabilities, dim=-1).detach().cpu().tolist()
        confidence_rows = probabilities.detach().cpu()
        chars: list[str] = []
        confidences: list[float] = []
        last_index = None
        for time_index, class_index in enumerate(indices):
            if class_index != 0 and class_index != last_index:
                chars.append(self.index_to_char.get(int(class_index), ""))
                confidences.append(float(confidence_rows[time_index, class_index]))
            last_index = class_index
        raw_text = "".join(chars)
        avg_confidence = float(np.mean(confidences)) if confidences else 0.0
        min_confidence = float(np.min(confidences)) if confidences else 0.0
        return RecognitionResult(
            image=image,
            text=raw_text,
            raw_text=raw_text,
            avg_confidence=avg_confidence,
            min_confidence=min_confidence,
            char_confidences=confidences,
            recognizer=self.name,
        )


def _select_device(name: str = "") -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
