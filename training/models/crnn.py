from __future__ import annotations

import torch
from torch import nn


class PlateCrnn(nn.Module):
    def __init__(self, num_classes: int, hidden_size: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            self._block(3, 32),
            nn.MaxPool2d(2, 2),
            self._block(32, 64),
            nn.MaxPool2d(2, 2),
            self._block(64, 128),
            self._block(128, 128),
            nn.MaxPool2d((2, 1), (2, 1)),
            self._block(128, 256),
            self._block(256, 256),
            nn.AdaptiveAvgPool2d((1, None)),
        )
        self.sequence = nn.LSTM(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=False,
            dropout=0.1,
        )
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    @staticmethod
    def _block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images).squeeze(2)
        sequence = features.permute(2, 0, 1)
        sequence, _ = self.sequence(sequence)
        return self.classifier(sequence)


def greedy_decode(logits: torch.Tensor, index_to_char: dict[int, str], blank_index: int = 0) -> list[str]:
    indices = torch.argmax(logits, dim=-1).transpose(0, 1).cpu().tolist()
    texts: list[str] = []
    for row in indices:
        chars = []
        last = None
        for index in row:
            if index != blank_index and index != last:
                chars.append(index_to_char.get(int(index), ""))
            last = index
        texts.append("".join(chars))
    return texts
