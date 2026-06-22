from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.utils.data import DataLoader

from training.models.crnn import PlateCrnn
from training.ocr_dataset import CblprdZipOcrDataset, ocr_collate
from training.train_recognizer import evaluate, load_config, select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="验证 PlateTrack OCR 识别器。")
    parser.add_argument("--config", default="training/configs/cblprd_recognizer.yaml")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--device", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = select_device(args.device or config.get("device", ""))
    try:
        checkpoint = torch.load(args.weights, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(args.weights, map_location=device)
    vocab = checkpoint.get("vocab") or __import__("json").loads(Path(config["vocab_path"]).read_text(encoding="utf-8"))
    checkpoint_config = checkpoint.get("config", {})
    hidden_size = int(checkpoint_config.get("hidden_size", config.get("hidden_size", 128)))
    index_to_char = {int(key): value for key, value in vocab["index_to_char"].items()}
    model = PlateCrnn(num_classes=len(vocab["characters"]) + 1, hidden_size=hidden_size).to(device)
    model.load_state_dict(checkpoint["model_state"])
    dataset = CblprdZipOcrDataset(config["val_manifest"], config["vocab_path"], tuple(config["image_size"]))
    loader = DataLoader(dataset, batch_size=int(config["batch_size"]), shuffle=False, num_workers=0, collate_fn=ocr_collate)
    metrics = evaluate(model, loader, nn.CTCLoss(blank=0, zero_infinity=True), device, index_to_char)
    print(metrics)


if __name__ == "__main__":
    main()
