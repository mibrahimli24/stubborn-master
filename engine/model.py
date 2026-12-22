"""GenreNet: a residual CNN over log-mel spectrograms, trained from random weights."""
import torch
from torch import nn

from engine.features import MELS
from engine.genres import GENRE_IDS


class Block(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False), nn.BatchNorm2d(outputs))
        self.attention = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(outputs, outputs // 8, 1),
                                       nn.ReLU(inplace=True), nn.Conv2d(outputs // 8, outputs, 1), nn.Sigmoid())
        self.skip = nn.Identity() if stride == 1 and inputs == outputs else nn.Sequential(
            nn.Conv2d(inputs, outputs, 1, stride, bias=False), nn.BatchNorm2d(outputs))

    def forward(self, x):
        y = self.body(x)
        return torch.relu(y * self.attention(y) + self.skip(x))


class GenreNet(nn.Module):
    """Input (batch, MELS, time), output (batch, 20) logits."""

    def __init__(self, sizes=(48, 96, 192, 320), dropout=0.25):
        super().__init__()
        self.bands = nn.BatchNorm1d(MELS)
        self.stem = nn.Sequential(nn.Conv2d(1, sizes[0], 5, 2, 2, bias=False), nn.BatchNorm2d(sizes[0]), nn.ReLU(inplace=True))
        layers, previous = [], sizes[0]
        for index, size in enumerate(sizes):
            layers += [Block(previous, size, 1 if index == 0 else 2), Block(size, size, 1)]
            previous = size
        self.blocks = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * previous, 256), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(256, len(GENRE_IDS)))

    def forward(self, x):
        x = self.blocks(self.stem(self.bands(x).unsqueeze(1))).mean(dim=2)
        return self.head(torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1))
