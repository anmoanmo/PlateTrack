from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.data.cblprd_manifest import build_cblprd_manifests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从 CBLPRD-330k 压缩包生成 PlateTrack OCR 清单。")
    parser.add_argument("--zip", default="CBLPRD-330k_v1.zip", help="原始 CBLPRD 压缩包路径。")
    parser.add_argument("--output-dir", default="datasets/cblprd_manifests", help="清单输出目录。")
    parser.add_argument("--max-rows", type=int, default=0, help="可选的小样本行数，用于冒烟测试。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_cblprd_manifests(args.zip, args.output_dir, max_rows=args.max_rows)
    print(f"训练行数={report['manifest']['train_rows']} 验证行数={report['manifest']['val_rows']}")
    print(f"字符数={len(report['manifest']['characters'])}")


if __name__ == "__main__":
    main()
