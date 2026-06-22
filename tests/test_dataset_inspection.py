import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

from ai_engine.dataset import inspect_cblprd_zip


def _jpg_bytes(color):
    image = np.full((48, 128, 3), color, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("failed to encode test image")
    return encoded.tobytes()


class CblprdInspectionTests(unittest.TestCase):
    def test_reports_label_shape_and_split_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "sample.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("CBLPRD-330k/000000001.jpg", _jpg_bytes(32))
                archive.writestr("CBLPRD-330k/000000002.jpg", _jpg_bytes(64))
                archive.writestr("CBLPRD-330k/000000003.jpg", _jpg_bytes(96))
                archive.writestr(
                    "data.txt",
                    "\n".join(
                        [
                            "CBLPRD-330k/000000001.jpg 粤B12345 普通蓝牌",
                            "CBLPRD-330k/000000002.jpg 粤BD12345 新能源小型车",
                            "CBLPRD-330k/000000003.jpg 黑X8GR5学 单层黄牌",
                        ]
                    ),
                )
                archive.writestr(
                    "train.txt",
                    "CBLPRD-330k/000000001.jpg 粤B12345 普通蓝牌\n"
                    "CBLPRD-330k/000000002.jpg 粤BD12345 新能源小型车\n",
                )
                archive.writestr("val.txt", "CBLPRD-330k/000000003.jpg 黑X8GR5学 单层黄牌\n")

            report = inspect_cblprd_zip(zip_path, image_sample_limit=2)

        self.assertEqual(report.image_count, 3)
        self.assertEqual(report.annotation_count, 3)
        self.assertEqual(report.split_counts, {"train": 2, "val": 1})
        self.assertEqual(report.train_val_overlap, 0)
        self.assertEqual(report.length_counts[7], 2)
        self.assertEqual(report.length_counts[8], 1)
        self.assertEqual(report.type_counts["普通蓝牌"], 1)
        self.assertIn("粤", report.characters)
        self.assertEqual(report.image_size_counts[(128, 48)], 2)
        self.assertIn("recognition", report.recommended_uses)
        self.assertNotIn("scene_detection", report.recommended_uses)


if __name__ == "__main__":
    unittest.main()
