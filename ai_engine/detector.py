from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ai_engine.tracking import Box


@dataclass(frozen=True)
class PlateDetection:
    box: Box
    confidence: float
    class_id: int


class YoloPlateDetector:
    def __init__(self, weights_path: str | Path):
        from ultralytics import YOLO

        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"未找到检测权重: {self.weights_path}")
        self.model = YOLO(str(self.weights_path))

    def warmup(self) -> None:
        self.model.predict(np.zeros((48, 48, 3), dtype=np.uint8), verbose=False)

    def detect(self, image: np.ndarray, conf: float = 0.25) -> list[PlateDetection]:
        result = next(iter(self.model.predict(source=image, show=False, save=False, verbose=False, conf=conf)))
        detections: list[PlateDetection] = []
        for box, score, cls in zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls):
            x1, y1, x2, y2 = [float(value) for value in box.tolist()]
            detections.append(
                PlateDetection(
                    box=Box(x1, y1, x2, y2),
                    confidence=float(score),
                    class_id=int(cls),
                )
            )
        return detections
