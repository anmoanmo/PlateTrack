from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader

from training.models.crnn import PlateCrnn, greedy_decode
from training.ocr_dataset import CblprdZipOcrDataset, load_vocab, ocr_collate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 CBLPRD 清单训练 PlateTrack CRNN+CTC 识别器。")
    parser.add_argument("--config", default="training/configs/cblprd_recognizer.yaml")
    parser.add_argument("--resume", default="", help="可选的断点权重路径，用于继续训练。")
    parser.add_argument("--device", default="", help="cpu、cuda、cuda:0、mps；留空时自动选择。")
    parser.add_argument("--max-train-batches", type=int, default=0, help="小规模冒烟测试的训练 batch 上限。")
    return parser.parse_args()


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def select_device(name: str = "") -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, criterion, optimizer, device, max_batches: int = 0):
    model.train()
    total_loss = 0.0
    seen = 0
    for batch_index, (images, targets, target_lengths, _) in enumerate(loader, start=1):
        images = images.to(device)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)
        logits = model(images)
        log_probs = F.log_softmax(logits, dim=-1)
        input_lengths = torch.full((images.shape[0],), logits.shape[0], dtype=torch.long, device=device)
        loss = criterion(log_probs, targets, input_lengths, target_lengths)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * images.shape[0]
        seen += images.shape[0]
        if max_batches and batch_index >= max_batches:
            break
    return total_loss / max(seen, 1)


@torch.inference_mode()
def evaluate(model, loader, criterion, device, index_to_char: dict[int, str], max_batches: int = 0) -> dict:
    model.eval()
    total_loss = 0.0
    seen = 0
    plate_correct = 0
    char_correct = 0
    char_total = 0
    for batch_index, (images, targets, target_lengths, texts) in enumerate(loader, start=1):
        images = images.to(device)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)
        logits = model(images)
        log_probs = F.log_softmax(logits, dim=-1)
        input_lengths = torch.full((images.shape[0],), logits.shape[0], dtype=torch.long, device=device)
        loss = criterion(log_probs, targets, input_lengths, target_lengths)
        total_loss += float(loss.item()) * images.shape[0]
        seen += images.shape[0]
        predictions = greedy_decode(logits, index_to_char)
        for expected, predicted in zip(texts, predictions):
            plate_correct += int(expected == predicted)
            for left, right in zip(expected, predicted):
                char_correct += int(left == right)
            char_total += len(expected)
        if max_batches and batch_index >= max_batches:
            break
    return {
        "loss": total_loss / max(seen, 1),
        "plate_acc": plate_correct / max(seen, 1),
        "char_acc": char_correct / max(char_total, 1),
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    vocab = load_vocab(config["vocab_path"])
    index_to_char = {int(key): value for key, value in vocab["index_to_char"].items()}
    num_classes = len(vocab["characters"]) + 1
    device = select_device(args.device or config.get("device", ""))

    train_ds = CblprdZipOcrDataset(config["train_manifest"], config["vocab_path"], tuple(config["image_size"]))
    val_ds = CblprdZipOcrDataset(config["val_manifest"], config["vocab_path"], tuple(config["image_size"]))
    workers = int(config.get("workers", 0))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=workers,
        collate_fn=ocr_collate,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=workers,
        collate_fn=ocr_collate,
        pin_memory=device.type == "cuda",
    )

    model = PlateCrnn(num_classes=num_classes, hidden_size=int(config.get("hidden_size", 128))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"]))
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    start_epoch = 1
    best_plate_acc = -1.0

    resume_path = args.resume or config.get("resume", "")
    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_plate_acc = float(checkpoint.get("best_plate_acc", -1.0))

    log_path = output_dir / "training_log.csv"
    if start_epoch == 1:
        with log_path.open("w", newline="", encoding="utf-8") as output:
            csv.DictWriter(output, fieldnames=["epoch", "train_loss", "val_loss", "val_char_acc", "val_plate_acc", "seconds"]).writeheader()

    for epoch in range(start_epoch, int(config["epochs"]) + 1):
        epoch_start = time.perf_counter()
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, args.max_train_batches)
        metrics = evaluate(model, val_loader, criterion, device, index_to_char, max_batches=int(config.get("max_val_batches", 0)))
        seconds = round(time.perf_counter() - epoch_start, 2)
        row = {
            "epoch": epoch,
            "train_loss": f"{train_loss:.6f}",
            "val_loss": f"{metrics['loss']:.6f}",
            "val_char_acc": f"{metrics['char_acc']:.6f}",
            "val_plate_acc": f"{metrics['plate_acc']:.6f}",
            "seconds": seconds,
        }
        with log_path.open("a", newline="", encoding="utf-8") as output:
            csv.DictWriter(output, fieldnames=row.keys()).writerow(row)
        checkpoint = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "best_plate_acc": best_plate_acc,
            "config": config,
            "vocab": vocab,
        }
        torch.save(checkpoint, output_dir / "last_checkpoint.pt")
        if metrics["plate_acc"] > best_plate_acc:
            best_plate_acc = metrics["plate_acc"]
            checkpoint["best_plate_acc"] = best_plate_acc
            torch.save(checkpoint, output_dir / "best_recognizer.pt")
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} val_loss={metrics['loss']:.4f} "
            f"char_acc={metrics['char_acc']:.4f} plate_acc={metrics['plate_acc']:.4f}"
        )


if __name__ == "__main__":
    main()
