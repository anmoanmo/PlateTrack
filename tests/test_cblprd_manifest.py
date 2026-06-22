import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

from training.data.cblprd_manifest import build_cblprd_manifests
from training.ocr_dataset import CblprdZipOcrDataset


def _image_bytes():
    image = np.full((48, 128, 3), 120, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("failed to encode image")
    return encoded.tobytes()


class CblprdManifestTests(unittest.TestCase):
    def test_writes_train_val_manifests_and_vocab(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zip_path = root / "sample.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                for name in ["000000001.jpg", "000000002.jpg"]:
                    archive.writestr(f"CBLPRD-330k/{name}", _image_bytes())
                archive.writestr(
                    "data.txt",
                    "CBLPRD-330k/000000001.jpg 粤B12345 普通蓝牌\n"
                    "CBLPRD-330k/000000002.jpg 粤BD12345 新能源小型车\n",
                )
                archive.writestr("train.txt", "CBLPRD-330k/000000001.jpg 粤B12345 普通蓝牌\n")
                archive.writestr("val.txt", "CBLPRD-330k/000000002.jpg 粤BD12345 新能源小型车\n")

            build_cblprd_manifests(zip_path, root / "out")
            train_rows = (root / "out" / "train.jsonl").read_text(encoding="utf-8").splitlines()
            val_rows = (root / "out" / "val.jsonl").read_text(encoding="utf-8").splitlines()
            vocab = json.loads((root / "out" / "char_vocab.json").read_text(encoding="utf-8"))

        self.assertEqual(len(train_rows), 1)
        self.assertEqual(len(val_rows), 1)
        self.assertIn("粤", vocab["characters"])
        self.assertIn("D", vocab["characters"])
        self.assertEqual(json.loads(val_rows[0])["plate_length"], 8)

    def test_preserves_relative_zip_path_for_rsync(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zip_path = root / "CBLPRD-330k_v1.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("CBLPRD-330k/000000001.jpg", _image_bytes())
                line = "CBLPRD-330k/000000001.jpg 粤B12345 普通蓝牌\n"
                archive.writestr("data.txt", line)
                archive.writestr("train.txt", line)
                archive.writestr("val.txt", line)

            old_cwd = Path.cwd()
            try:
                import os

                os.chdir(root)
                build_cblprd_manifests("CBLPRD-330k_v1.zip", root / "out")
            finally:
                os.chdir(old_cwd)

            row = json.loads((root / "out" / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])

        self.assertEqual(row["zip_path"], "CBLPRD-330k_v1.zip")
        self.assertFalse(Path(row["zip_path"]).is_absolute())

    def test_repository_sample_dataset_is_readable(self):
        dataset = CblprdZipOcrDataset(
            "datasets/cblprd_sample_manifests/train.jsonl",
            "datasets/cblprd_sample_manifests/char_vocab.json",
        )

        image, target, text = dataset[0]

        self.assertEqual(tuple(image.shape), (3, 48, 128))
        self.assertGreater(len(target), 0)
        self.assertEqual(len(text), len(target))


if __name__ == "__main__":
    unittest.main()
