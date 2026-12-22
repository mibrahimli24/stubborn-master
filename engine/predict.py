"""Load the released genre classifiers and suggest a song's genre."""
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn

from engine.genres import GENRE_IDS
from engine.maest import FEATURES, Maest, MaestMissing, crops

MODELS = Path(__file__).resolve().parent.parent / "models"
LAYER_7, LAYER_12, STYLES, ALL = (0, 2304), (2304, 4608), (4608, FEATURES), (0, FEATURES)


class ModelUnavailable(RuntimeError):
    pass


class Head(nn.Module):
    """A small classifier on one slice of MAEST's features."""

    def __init__(self, columns, hidden):
        super().__init__()
        self.first, self.last = columns
        size = self.last - self.first
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("deviation", torch.ones(size))
        layers = [nn.Dropout(0.5), nn.Linear(size, hidden), nn.GELU()] if hidden else []
        self.layers = nn.Sequential(*layers, nn.Dropout(0.5), nn.Linear(hidden or size, len(GENRE_IDS)))

    def forward(self, features):
        return self.layers((features[:, self.first:self.last] - self.mean) / self.deviation)


class Heads(nn.Module):
    """Seven classifiers that see different features; their average beats any one of them."""
    DESIGN = ((ALL, 0), (STYLES, 0), (STYLES, 256), (STYLES, 256), (LAYER_7, 256), (LAYER_12, 256), (ALL, 256))

    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList(Head(columns, hidden) for columns, hidden in self.DESIGN)

    def forward(self, features):
        return torch.stack([torch.log_softmax(head(features), dim=1) for head in self.heads]).mean(dim=0)


class Suggester:
    def __init__(self, embedder, heads, temperature, metrics):
        self.embedder, self.heads = embedder, heads.eval()
        self.temperature, self.metrics = temperature, metrics

    @torch.inference_mode()
    def suggest(self, audio, rate):
        """All 20 genres with confidences, likeliest first."""
        features = torch.from_numpy(self.embedder.features([crops(audio, rate)]))
        probabilities = torch.softmax(self.heads(features)[0].double() / self.temperature, dim=0).tolist()
        ranked = sorted(zip(GENRE_IDS, probabilities), key=lambda pair: -pair[1])
        return [{"genre": genre, "confidence": value} for genre, value in ranked]


def load_suggester(folder=MODELS, embedder=None):
    folder = Path(folder)
    try:
        description = json.loads((folder / "release.json").read_text(encoding="utf-8"))
        data = (folder / description["model_file"]).read_bytes()
    except FileNotFoundError as error:
        raise ModelUnavailable("No genre model has been released yet.") from error
    if hashlib.sha256(data).hexdigest() != description["sha256"]:
        raise ModelUnavailable("The genre model file does not match its release checksum.")
    if description["genres"] != list(GENRE_IDS):
        raise ModelUnavailable("The released model was trained for a different genre list.")
    heads = Heads()
    heads.load_state_dict(torch.load(io.BytesIO(data), map_location="cpu", weights_only=True))
    try:
        embedder = embedder or Maest()
    except MaestMissing as error:
        raise ModelUnavailable(str(error)) from error
    return Suggester(embedder, heads, description["temperature"], description["metrics"])


@lru_cache(maxsize=1)
def released_suggester():
    return load_suggester()
