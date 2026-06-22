from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_engine.dataset import inspect_cblprd_zip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查 CBLPRD-330k 压缩包结构和标注。")
    parser.add_argument("--zip", default="CBLPRD-330k_v1.zip", help="CBLPRD 压缩包路径。")
    parser.add_argument("--image-sample-limit", type=int, default=64, help="用于检查图片尺寸的抽样数量。")
    parser.add_argument("--output-json", default="", help="可选的 JSON 报告输出路径。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = inspect_cblprd_zip(args.zip, image_sample_limit=args.image_sample_limit)
    text = report.to_json()
    print(text)
    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
