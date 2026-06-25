from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class EngineSettings:
    project_root: Path = PROJECT_ROOT
    detector_weights: Path = PROJECT_ROOT / "models" / "detector" / "plate_detector.pt"
    legacy_recognizer_weights: Path = PROJECT_ROOT / "models" / "legacy" / "best_model.h5"
    recognizer_weights: Path = PROJECT_ROOT / "models" / "recognizer" / "current.pt"
    storage_root: Path = PROJECT_ROOT / "storage"
    upload_dir: Path = PROJECT_ROOT / "storage" / "uploads"
    snapshot_dir: Path = PROJECT_ROOT / "storage" / "snapshots"
    preview_dir: Path = PROJECT_ROOT / "storage" / "previews"
    annotated_video_dir: Path = PROJECT_ROOT / "storage" / "annotated_videos"
    db_path: Path = PROJECT_ROOT / "storage" / "db" / "platetrack.sqlite"
    yolo_config_dir: Path = PROJECT_ROOT / "storage" / "cache" / "ultralytics"
    mpl_config_dir: Path = PROJECT_ROOT / "storage" / "cache" / "matplotlib"
    device: str = ""
    detector_confidence: float = 0.25
    image_detector_confidence: float = 0.03
    ocr_avg_confidence: float = 0.50
    ocr_min_confidence: float = 0.20

    @classmethod
    def from_env(cls) -> "EngineSettings":
        root = Path(os.getenv("PLATETRACK_ROOT", PROJECT_ROOT)).resolve()
        storage = Path(os.getenv("PLATETRACK_STORAGE", root / "storage")).resolve()
        return cls(
            project_root=root,
            detector_weights=Path(os.getenv("PLATETRACK_DETECTOR_WEIGHTS", root / "models" / "detector" / "plate_detector.pt")),
            legacy_recognizer_weights=Path(
                os.getenv(
                    "PLATETRACK_COMPAT_RECOGNIZER_WEIGHTS",
                    os.getenv("PLATETRACK_LEGACY_RECOGNIZER_WEIGHTS", root / "models" / "legacy" / "best_model.h5"),
                )
            ),
            recognizer_weights=Path(os.getenv("PLATETRACK_RECOGNIZER_WEIGHTS", root / "models" / "recognizer" / "current.pt")),
            storage_root=storage,
            upload_dir=storage / "uploads",
            snapshot_dir=storage / "snapshots",
            preview_dir=storage / "previews",
            annotated_video_dir=storage / "annotated_videos",
            db_path=storage / "db" / "platetrack.sqlite",
            yolo_config_dir=storage / "cache" / "ultralytics",
            mpl_config_dir=storage / "cache" / "matplotlib",
            device=os.getenv("PLATETRACK_DEVICE", ""),
            detector_confidence=float(os.getenv("PLATETRACK_DETECTOR_CONFIDENCE", "0.25")),
            image_detector_confidence=float(os.getenv("PLATETRACK_IMAGE_DETECTOR_CONFIDENCE", "0.03")),
            ocr_avg_confidence=float(os.getenv("PLATETRACK_OCR_AVG_CONFIDENCE", "0.50")),
            ocr_min_confidence=float(os.getenv("PLATETRACK_OCR_MIN_CONFIDENCE", "0.20")),
        )

    def prepare_runtime_dirs(self) -> None:
        for path in [
            self.upload_dir,
            self.snapshot_dir,
            self.preview_dir,
            self.annotated_video_dir,
            self.db_path.parent,
            self.yolo_config_dir,
            self.mpl_config_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(self.yolo_config_dir))
        os.environ.setdefault("MPLCONFIGDIR", str(self.mpl_config_dir))


DEFAULT_SETTINGS = EngineSettings.from_env()
