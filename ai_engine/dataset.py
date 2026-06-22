from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json
import zipfile

import cv2
import numpy as np


@dataclass(frozen=True)
class CblprdRecord:
    image_path: str
    plate_text: str
    plate_type: str


@dataclass(frozen=True)
class CblprdReport:
    zip_path: str
    entry_count: int
    image_count: int
    annotation_count: int
    split_counts: dict[str, int]
    train_val_overlap: int
    type_counts: dict[str, int]
    length_counts: dict[int, int]
    characters: str
    image_size_counts: dict[tuple[int, int], int]
    examples: list[dict[str, str]]
    recommended_uses: list[str]
    notes: list[str]

    def to_jsonable(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["image_size_counts"] = {
            f"{width}x{height}": count
            for (width, height), count in self.image_size_counts.items()
        }
        payload["length_counts"] = {str(length): count for length, count in self.length_counts.items()}
        return payload

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_jsonable(), ensure_ascii=False, indent=indent)


def parse_cblprd_line(line: str) -> CblprdRecord:
    parts = line.strip().split()
    if len(parts) != 3:
        raise ValueError(f"CBLPRD 标注行格式无效: {line!r}")
    return CblprdRecord(image_path=parts[0], plate_text=parts[1], plate_type=parts[2])


def _read_records(archive: zipfile.ZipFile, name: str) -> list[CblprdRecord]:
    try:
        text = archive.read(name).decode("utf-8")
    except KeyError as exc:
        raise FileNotFoundError(f"压缩包中未找到 {name}") from exc
    return [parse_cblprd_line(line) for line in text.splitlines() if line.strip()]


def _sample_image_sizes(
    archive: zipfile.ZipFile,
    records: list[CblprdRecord],
    image_sample_limit: int,
) -> Counter[tuple[int, int]]:
    counts: Counter[tuple[int, int]] = Counter()
    for record in records[: max(0, image_sample_limit)]:
        image_bytes = np.frombuffer(archive.read(record.image_path), dtype=np.uint8)
        image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        if image is None:
            continue
        height, width = image.shape[:2]
        counts[(int(width), int(height))] += 1
    return counts


def inspect_cblprd_zip(zip_path: str | Path, image_sample_limit: int = 64) -> CblprdReport:
    path = Path(zip_path)
    if not path.exists():
        raise FileNotFoundError(f"未找到 CBLPRD 压缩包: {path}")

    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        image_names = [
            name for name in names
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        ]
        all_records = _read_records(archive, "data.txt")
        train_records = _read_records(archive, "train.txt")
        val_records = _read_records(archive, "val.txt")
        train_lines = {f"{record.image_path} {record.plate_text} {record.plate_type}" for record in train_records}
        val_lines = {f"{record.image_path} {record.plate_text} {record.plate_type}" for record in val_records}

        type_counts = Counter(record.plate_type for record in all_records)
        length_counts = Counter(len(record.plate_text) for record in all_records)
        characters = "".join(sorted(set("".join(record.plate_text for record in all_records))))
        image_size_counts = _sample_image_sizes(archive, all_records, image_sample_limit)

    recommended_uses = ["recognition", "ocr", "plate_type_classification"]
    notes = [
        "标注只包含图片路径、车牌文本和车牌类型。",
        "数据集中没有场景级检测框或四角点。",
        "该数据适合直接作为车牌裁剪图识别/OCR 数据，不应用于宣称场景检测指标。",
    ]

    return CblprdReport(
        zip_path=str(path),
        entry_count=len(names),
        image_count=len(image_names),
        annotation_count=len(all_records),
        split_counts={"train": len(train_records), "val": len(val_records)},
        train_val_overlap=len(train_lines & val_lines),
        type_counts=dict(type_counts),
        length_counts=dict(length_counts),
        characters=characters,
        image_size_counts=dict(image_size_counts),
        examples=[
            {
                "image_path": record.image_path,
                "plate_text": record.plate_text,
                "plate_type": record.plate_type,
            }
            for record in all_records[:12]
        ],
        recommended_uses=recommended_uses,
        notes=notes,
    )
