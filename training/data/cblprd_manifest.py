from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
from typing import Iterable
import json
import zipfile

from ai_engine.dataset import CblprdRecord, inspect_cblprd_zip, parse_cblprd_line


def _read_records(archive: zipfile.ZipFile, name: str) -> list[CblprdRecord]:
    return [
        parse_cblprd_line(line)
        for line in archive.read(name).decode("utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def _manifest_zip_path(zip_arg: str | Path, read_path: Path) -> str:
    """生成写入清单的 zip 路径，优先使用可迁移的相对路径。"""

    original = Path(zip_arg)
    if not original.is_absolute():
        return original.as_posix()

    try:
        return original.relative_to(Path.cwd()).as_posix()
    except ValueError:
        rel = Path(os.path.relpath(read_path, Path.cwd()))
        if not rel.as_posix().startswith("../"):
            return rel.as_posix()
        return original.as_posix()


def _manifest_rows(records: list[CblprdRecord], zip_path: str) -> list[dict]:
    return [
        {
            "zip_path": str(zip_path),
            "image_path": record.image_path,
            "plate_text": record.plate_text,
            "plate_type": record.plate_type,
            "plate_length": len(record.plate_text),
        }
        for record in records
    ]


def build_cblprd_manifests(zip_path: str | Path, output_dir: str | Path, max_rows: int = 0) -> dict:
    zip_arg = zip_path
    zip_path = Path(zip_path)
    read_zip_path = zip_path if zip_path.exists() else zip_path.resolve()
    manifest_zip_path = _manifest_zip_path(zip_arg, read_zip_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(read_zip_path) as archive:
        all_records = _read_records(archive, "data.txt")
        train_records = _read_records(archive, "train.txt")
        val_records = _read_records(archive, "val.txt")

    if max_rows > 0:
        train_records = train_records[:max_rows]
        val_records = val_records[:max(1, int(max_rows * 0.1))]
        all_records = train_records + val_records

    characters = sorted(set("".join(record.plate_text for record in all_records)))
    type_counts = Counter(record.plate_type for record in all_records)
    length_counts = Counter(len(record.plate_text) for record in all_records)

    _write_jsonl(output_dir / "train.jsonl", _manifest_rows(train_records, manifest_zip_path))
    _write_jsonl(output_dir / "val.jsonl", _manifest_rows(val_records, manifest_zip_path))
    vocab = {
        "characters": characters,
        "blank_index": 0,
        "char_to_index": {char: index + 1 for index, char in enumerate(characters)},
        "index_to_char": {str(index + 1): char for index, char in enumerate(characters)},
        "ctc": True,
    }
    (output_dir / "char_vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = inspect_cblprd_zip(read_zip_path, image_sample_limit=64).to_jsonable()
    report["manifest"] = {
        "train_rows": len(train_records),
        "val_rows": len(val_records),
        "zip_path": manifest_zip_path,
        "characters": characters,
        "type_counts": dict(type_counts),
        "length_counts": {str(key): value for key, value in length_counts.items()},
    }
    (output_dir / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
