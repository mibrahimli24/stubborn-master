"""Load the released model and identify a song's genre."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch

from engine.features import log_mel, windows
from engine.genres import GENRE_IDS
from engine.model import GenreNet

MODELS = Path(__file__).resolve().parent.parent / "models"
WINDOWS = 12


class ModelUnavailable(RuntimeError):
    pass


class Predictor:
    def __init__(self, model, temperature, threshold):
        self.model, self.temperature, self.threshold = model.eval(), temperature, threshold

    @torch.inference_mode()
    def predict(self, audio, rate):
        logits = self.model(torch.from_numpy(windows(log_mel(audio, rate), WINDOWS))).mean(dim=0)
        probabilities = torch.softmax(logits.double() / self.temperature, dim=0).tolist()
        ranked = sorted(zip(GENRE_IDS, probabilities), key=lambda pair: -pair[1])
        return {"genre": ranked[0][0], "confident": ranked[0][1] >= self.threshold,
                "top": [{"genre": genre, "confidence": value} for genre, value in ranked[:3]],
                "probabilities": dict(zip(GENRE_IDS, probabilities))}


def load_predictor(folder=MODELS):
    folder = Path(folder)
    try:
        description = json.loads((folder / "release.json").read_text(encoding="utf-8"))
        path = folder / description["model_file"]
        data = path.read_bytes()
    except FileNotFoundError as error:
        raise ModelUnavailable("No genre model has been released yet.") from error
    if hashlib.sha256(data).hexdigest() != description["sha256"]:
        raise ModelUnavailable("The genre model file does not match its release checksum.")
    if description["genres"] != list(GENRE_IDS):
        raise ModelUnavailable("The released model was trained for a different genre list.")
    model = GenreNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return Predictor(model, description["temperature"], description["threshold"])


@lru_cache(maxsize=1)
def released_predictor():
    return load_predictor()
