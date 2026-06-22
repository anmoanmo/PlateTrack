from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from training.models.crnn import PlateCrnn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出 PlateTrack OCR 识别器权重。")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", default="training/outputs/recognizer.torchscript")
    parser.add_argument("--format", choices=["torchscript", "onnx"], default="torchscript")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(args.weights, map_location="cpu")
    vocab = checkpoint["vocab"]
    config = checkpoint.get("config", {})
    image_size = tuple(config.get("image_size", [48, 128]))
    model = PlateCrnn(
        num_classes=len(vocab["characters"]) + 1,
        hidden_size=int(config.get("hidden_size", 128)),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, 3, int(image_size[0]), int(image_size[1])), dtype=torch.float32)
    if args.format == "torchscript":
        traced = torch.jit.trace(model, dummy)
        traced.save(str(output))
    else:
        torch.onnx.export(
            model,
            dummy,
            str(output),
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}, "logits": {1: "batch"}},
            opset_version=17,
        )
    print(output)


if __name__ == "__main__":
    main()
