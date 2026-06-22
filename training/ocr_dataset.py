from __future__ import annotations

from pathlib import Path
import json
import zipfile

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def load_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as input_file:
        return [json.loads(line) for line in input_file if line.strip()]


def load_vocab(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class CblprdZipOcrDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        vocab_path: str | Path,
        image_size: tuple[int, int] = (48, 128),
    ):
        self.manifest_path = Path(manifest_path)
        self.manifest_dir = self.manifest_path.resolve().parent
        self.rows = load_jsonl(manifest_path)
        self.vocab = load_vocab(vocab_path)
        self.char_to_index = self.vocab["char_to_index"]
        self.image_size = image_size
        self._zip_cache: dict[str, zipfile.ZipFile] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = self._read_image(row["zip_path"], row["image_path"])
        width = self.image_size[1]
        height = self.image_size[0]
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
        tensor = torch.from_numpy(image.transpose(2, 0, 1))
        target = torch.tensor([self.char_to_index[char] for char in row["plate_text"]], dtype=torch.long)
        return tensor, target, row["plate_text"]

    def _read_image(self, zip_path: str, image_path: str) -> np.ndarray:
        resolved_zip_path = self._resolve_zip_path(zip_path)
        cache_key = str(resolved_zip_path)
        archive = self._zip_cache.get(cache_key)
        if archive is None:
            archive = zipfile.ZipFile(resolved_zip_path)
            self._zip_cache[cache_key] = archive
        data = np.frombuffer(archive.read(image_path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法解码图片: {image_path}")
        return image

    def _resolve_zip_path(self, zip_path: str) -> Path:
        path = Path(zip_path)
        if path.is_absolute():
            return path

        candidates = [
            Path.cwd() / path,
            self.manifest_dir / path,
            self.manifest_dir.parent.parent / path,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return candidates[0]


def ocr_collate(batch):
    images, targets, texts = zip(*batch)
    target_lengths = torch.tensor([len(target) for target in targets], dtype=torch.long)
    return (
        torch.stack(list(images)),
        torch.cat(list(targets)),
        target_lengths,
        list(texts),
    )
