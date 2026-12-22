"""MAEST, the pretrained music model that genre suggestions are built on.

Made by the Music Technology Group, Universitat Pompeu Fabra (https://github.com/palonso/MAEST),
CC BY-NC-SA 4.0. The weights are 350 MB, so they are downloaded rather than kept in git:
python -m engine.maest
"""
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from scipy.fft import rfft
from scipy.signal import resample_poly

FOLDER = Path(__file__).resolve().parent.parent / "models" / "maest"
SOURCE = "https://huggingface.co/mtg-upf/discogs-maest-30s-pw-129e/resolve/e5d670316c61b18aaef46ce66242fcd73870d792"
FILES = {
    "config.json": "d2ef79304345f799fc1ed4bfdf478549583d22a275f6ee1520e3802c85d37a59",
    "model.safetensors": "6388a37985f418f7b44f5aeb3c8209afbb7188d52c67f2f9fb73271bbd7f5137",
}
RATE = 16000
CROP = 30 * RATE
FRAMES = 1876
EXCERPT_SECONDS = 45  # the length the genre classifiers were trained on
LAYERS = (7, 12)
FEATURES = 2 * 3 * 768 + 400  # class, distillation and mean tokens of both layers, then 400 Discogs styles
MEAN, DEVIATION = 2.06755686098554, 1.268292820667291  # published with the model
TYPICAL_LEVEL = 0.16  # RMS; finished songs in the corpus mostly lie between 0.14 and 0.26


class MaestMissing(RuntimeError):
    pass


def _mel_filters(bands=96, fft=512):
    """Slaney filters with equal area, as the model was trained with."""
    step = 27 / np.log(6.4)
    to_mel = lambda hz: 15 + np.log(hz / 1000) * step if hz >= 1000 else hz * 3 / 200
    mels = np.linspace(0, to_mel(RATE / 2), bands + 2)
    edges = np.where(mels >= 15, 1000 * np.exp((mels - 15) / step), mels * 200 / 3)
    bins = np.linspace(0, RATE / 2, fft // 2 + 1)[:, None]
    rising = (bins - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - bins) / (edges[2:] - edges[1:-1])
    return (np.maximum(0, np.minimum(rising, falling)) * 2 / (edges[2:] - edges[:-2])).astype(np.float32)


_FILTERS = _mel_filters()
_WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(512) / 512)).astype(np.float32)


def spectrogram(mono):
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(mono.astype(np.float32), 256), 512)[::256]
    spectrum = rfft(frames * _WINDOW, axis=1)
    power = (spectrum.real ** 2 + spectrum.imag ** 2) @ _FILTERS
    return ((np.log10(1 + 10000 * power) - MEAN) / (2 * DEVIATION)).astype(np.float32)


def crops(audio, rate, level=TYPICAL_LEVEL):
    """First and last 30 seconds of the song's middle 45, as (2, FRAMES, 96) model input.

    MAEST hears loudness, and unmastered songs are quiet, so songs are brought to a typical
    level first. Pass level=None to keep the song's own.
    """
    excerpt = EXCERPT_SECONDS * rate
    start = max(0, (len(audio) - excerpt) // 2)
    audio = audio[start:start + excerpt]
    mono = audio.mean(axis=1)
    if np.abs(mono).max() < 1e-4 * np.abs(audio).max():  # opposite-polarity stereo cancels in mono
        mono = audio[:, 0]
    if level is not None:
        mono = mono * (level / max(np.sqrt(np.mean(mono ** 2)), 1e-9))
    divisor = np.gcd(rate, RATE)
    mono = resample_poly(mono, RATE // divisor, rate // divisor)
    if len(mono) < CROP:
        mono = np.resize(mono, CROP)
    return np.stack([spectrogram(mono[s:s + CROP])[:FRAMES] for s in (0, len(mono) - CROP)])


class Maest:
    def __init__(self, folder=FOLDER, device="cpu"):
        from transformers import ASTForAudioClassification  # slow import, only needed with the weights
        if not all((Path(folder) / name).is_file() for name in FILES):
            raise MaestMissing("The pretrained music model is not downloaded. Run python -m engine.maest first.")
        self.device, self.type = device, torch.float16 if device == "cuda" else torch.float32
        self.model = ASTForAudioClassification.from_pretrained(
            folder, local_files_only=True, use_safetensors=True).to(device, self.type).eval()

    @torch.inference_mode()
    def features(self, songs):
        """(songs, 2, FRAMES, 96) input to (songs, FEATURES), averaged over the two crops."""
        batch = torch.from_numpy(np.concatenate(songs)).to(self.device, self.type)
        output = self.model(batch, output_hidden_states=True)
        parts = [torch.cat([hidden[:, 0], hidden[:, 1], hidden[:, 2:].mean(dim=1)], dim=1)
                 for hidden in (output.hidden_states[layer] for layer in LAYERS)]
        return torch.cat([*parts, output.logits], dim=1).view(len(songs), 2, -1).mean(dim=1).float().cpu().numpy()


def download(folder=FOLDER):
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = folder / name
        if path.is_file() and _sha256(path) == digest:
            continue
        temporary = path.with_suffix(".part")
        with urlopen(f"{SOURCE}/{name}", timeout=60) as response, open(temporary, "wb") as output:
            while chunk := response.read(1 << 20):
                output.write(chunk)
        if _sha256(temporary) != digest:
            temporary.unlink()
            raise SystemExit(f"{name} did not match its checksum and was discarded.")
        os.replace(temporary, path)
    print(f"MAEST is ready in {folder}")


def _sha256(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


if __name__ == "__main__":
    download()
