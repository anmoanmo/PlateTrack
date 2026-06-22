import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ai_engine.config import EngineSettings
from ai_engine.image_io import write_image
from ai_engine.pipeline import PlateTrackEngine
from ai_engine.torch_recognizer import TorchCrnnPlateRecognizer
from training.models.crnn import PlateCrnn


def write_biased_checkpoint(weights_path: Path) -> None:
    model = PlateCrnn(num_classes=2, hidden_size=4)
    state = model.state_dict()
    for key, value in state.items():
        state[key] = torch.zeros_like(value)
    state["classifier.bias"][1] = 10.0
    torch.save(
        {
            "model_state": state,
            "config": {"hidden_size": 4, "image_size": [48, 128]},
            "vocab": {
                "characters": ["A"],
                "index_to_char": {"1": "A"},
            },
        },
        weights_path,
    )


class TorchRecognizerTests(unittest.TestCase):
    def test_loads_training_checkpoint_and_predicts_plate_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights_path = Path(tmp) / "recognizer.pt"
            write_biased_checkpoint(weights_path)

            recognizer = TorchCrnnPlateRecognizer(weights_path, device="cpu")
            result = recognizer.predict([np.zeros((48, 128, 3), dtype=np.uint8)])[0]

        self.assertEqual(result.raw_text, "A")
        self.assertEqual(result.recognizer, "crnn_ctc")
        self.assertGreater(result.avg_confidence, 0.9)

    def test_engine_prefers_crnn_checkpoint_when_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights_path = root / "recognizer.pt"
            image_path = root / "plate.jpg"
            write_biased_checkpoint(weights_path)
            write_image(image_path, np.zeros((48, 128, 3), dtype=np.uint8))
            settings = EngineSettings(
                project_root=root,
                detector_weights=root / "missing.pt",
                legacy_recognizer_weights=root / "missing.h5",
                recognizer_weights=weights_path,
                storage_root=root / "storage",
                upload_dir=root / "storage" / "uploads",
                snapshot_dir=root / "storage" / "snapshots",
                preview_dir=root / "storage" / "previews",
                annotated_video_dir=root / "storage" / "annotated",
                db_path=root / "storage" / "db" / "platetrack.sqlite",
                yolo_config_dir=root / "storage" / "cache" / "ultralytics",
                mpl_config_dir=root / "storage" / "cache" / "matplotlib",
                device="cpu",
            )

            result = PlateTrackEngine(settings).recognize_image(image_path, task_id="test")

        self.assertEqual(result["summary"]["recognizer"], "crnn_ctc")
        self.assertEqual(result["observations"][0]["raw_text"], "A")
        self.assertEqual(result["tracks"], [])
        self.assertFalse(result["summary"]["legacy_recognizer"])


if __name__ == "__main__":
    unittest.main()
