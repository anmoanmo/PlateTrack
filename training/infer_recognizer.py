from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

from training.models.crnn import PlateCrnn, greedy_decode
from training.train_recognizer import select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对车牌裁剪图运行 PlateTrack OCR 推理。")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", default="")
    return parser.parse_args()


def read_image(path: str | Path, image_size: tuple[int, int]) -> torch.Tensor:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片: {path}")
    image = cv2.resize(image, (int(image_size[1]), int(image_size[0])))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
    return torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0)


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    try:
        checkpoint = torch.load(args.weights, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(args.weights, map_location=device)
    vocab = checkpoint["vocab"]
    config = checkpoint.get("config", {})
    image_size = tuple(config.get("image_size", [48, 128]))
    index_to_char = {int(key): value for key, value in vocab["index_to_char"].items()}
    model = PlateCrnn(
        num_classes=len(vocab["characters"]) + 1,
        hidden_size=int(config.get("hidden_size", 128)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    with torch.inference_mode():
        logits = model(read_image(args.image, (int(image_size[0]), int(image_size[1]))).to(device))
    print(greedy_decode(logits, index_to_char)[0])


if __name__ == "__main__":
    main()
