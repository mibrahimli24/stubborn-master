"""The release gate: only a model that meets the bar reaches models/."""
import hashlib
import io
import json
import os
from pathlib import Path

import torch

from engine.genres import GENRE_IDS

# Lowered from 0.50 and 0.80 when the operator accepted a suggester that never picks the genre itself (D-6).
MACRO_F1_BAR = 0.45
TOP3_BAR = 0.75
BASELINE_MACRO_F1 = 0.2173  # logistic regression on spectrogram statistics, same test split


class ReleaseRefused(RuntimeError):
    pass


def failed_conditions(metrics):
    checks = [
        (metrics["macro_f1"] >= MACRO_F1_BAR, f"macro_f1 {metrics['macro_f1']:.4f} is below {MACRO_F1_BAR}"),
        (metrics["top3_accuracy"] >= TOP3_BAR, f"top3_accuracy {metrics['top3_accuracy']:.4f} is below {TOP3_BAR}"),
        (metrics["macro_f1"] > metrics["baseline_macro_f1"],
         f"the baseline scored {metrics['baseline_macro_f1']:.4f}, not below the model"),
    ]
    return [message for passed, message in checks if not passed]


def release(state, report, folder):
    failures = failed_conditions(report["metrics"])
    if failures:
        raise ReleaseRefused("Release refused: " + "; ".join(failures))
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    torch.save({key: value.cpu() for key, value in state.items()}, buffer)
    digest = hashlib.sha256(buffer.getvalue()).hexdigest()
    name = f"genre_heads_{digest[:12]}.pt"
    description = {"model_file": name, "sha256": digest, "genres": list(GENRE_IDS), **report}
    for filename, data in ((name, buffer.getvalue()), ("release.json", json.dumps(description, indent=1).encode())):
        temporary = folder / (filename + ".tmp")
        temporary.write_bytes(data)
        os.replace(temporary, folder / filename)  # release.json last: it makes the release visible
    for old in folder.glob("genre_heads_*.pt"):
        if old.name != name:
            old.unlink()
