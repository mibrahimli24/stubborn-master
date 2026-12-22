"""Train the genre classifiers on MAEST features, evaluate on held-out artists, and release if they pass."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn

from engine.genres import GENRE_IDS, primary_genre
from engine.maest import SOURCE
from engine.predict import MODELS, Heads
from training.corpus import EXTRA, MANIFEST, read_manifest
from training.embed import CACHE
from training.release import BASELINE_MACRO_F1, ReleaseRefused, failed_conditions, release
from training.split import SPLIT_SEED, check_split, make_split

PRIMARY_SHARE = 0.6  # of a multi-genre track's target; its other genres share the rest
SHARED_TAGS = (False, False, False, True, False, False, True)  # which classifiers learn from every tag
DECAY = (1.0, 0.1, 0.3, 0.3, 1.0, 1.0, 1.0)
STEPS, BATCH = 400, 1024


def load_features(ids, folder):
    with ThreadPoolExecutor(24) as pool:
        return np.stack(list(pool.map(lambda i: np.load(folder / f"{i}.npy"), ids))).astype(np.float32)


def genre_targets(tracks, shared):
    """One row per track summing to 1. Tracks without one clear genre always share their target."""
    targets = np.zeros((len(tracks), len(GENRE_IDS)), np.float32)
    for row, track in zip(targets, tracks):
        genres, primary = track["genres"], primary_genre(track["genres"])
        for genre in genres:
            if primary is None or len(genres) == 1:
                row[GENRE_IDS.index(genre)] = 1 / len(genres)
            elif not shared:
                row[GENRE_IDS.index(genre)] = float(genre == primary)
            else:
                row[GENRE_IDS.index(genre)] = PRIMARY_SHARE if genre == primary else (1 - PRIMARY_SHARE) / (len(genres) - 1)
    return targets


def fit(features, tracks, seed, device):
    heads = Heads().to(device)
    labels = np.array([GENRE_IDS.index(t["genre"]) for t in tracks])
    weights = 1 / np.bincount(labels, minlength=len(GENRE_IDS)).clip(1)[labels]
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)
    everything = torch.from_numpy(features).to(device)
    targets = {shared: torch.from_numpy(genre_targets(tracks, shared)).to(device) for shared in (False, True)}
    for head, shared, decay in zip(heads.heads, SHARED_TAGS, DECAY):
        torch.manual_seed(seed)
        for layer in head.layers:
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()
        part = everything[:, head.first:head.last]
        head.mean.copy_(part.mean(dim=0))
        head.deviation.copy_(part.std(dim=0) + 1e-3)
        optimiser = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=decay)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, total_steps=STEPS)
        head.train()
        for _ in range(STEPS):
            chosen = torch.randint(0, len(tracks), (BATCH,), device=device)
            losses = nn.functional.cross_entropy(head(everything[chosen]), targets[shared][chosen], reduction="none")
            optimiser.zero_grad()
            (losses * weights[chosen]).mean().backward()
            optimiser.step()
            schedule.step()
    return heads.cpu().eval()


@torch.inference_mode()
def predict_logits(heads, features):
    return heads(torch.from_numpy(features)).numpy()


def softmax(logits, temperature=1.0):
    scaled = logits / temperature
    scaled = np.exp(scaled - scaled.max(axis=1, keepdims=True))
    return scaled / scaled.sum(axis=1, keepdims=True)


def scores(logits, labels):
    order = np.argsort(-logits, axis=1)
    return {"macro_f1": float(f1_score(labels, order[:, 0], average="macro")),
            "top1_accuracy": float((order[:, 0] == labels).mean()),
            "top3_accuracy": float((order[:, :3] == labels[:, None]).any(axis=1).mean())}


def calibrate(logits, labels):
    """The temperature that makes the shown percentages fit validation best."""
    loss = lambda t: -np.log(softmax(logits, t)[np.arange(len(labels)), labels] + 1e-12).mean()
    return float(min(np.geomspace(0.2, 5, 120), key=loss))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-only", action="store_true", help="stop before the test set and release nothing")
    args = parser.parse_args()
    tracks, extra = read_manifest(), read_manifest(EXTRA) if EXTRA.exists() else []
    split = make_split(tracks, SPLIT_SEED)
    split["train"] += [t["track_id"] for t in extra]
    check_split(split, tracks + extra)
    by_id = {t["track_id"]: t for t in tracks + extra}
    label = lambda ids: np.array([GENRE_IDS.index(by_id[i]["genre"]) for i in ids])
    heads = fit(load_features(split["train"], CACHE), [by_id[i] for i in split["train"]], args.seed,
                "cuda" if torch.cuda.is_available() else "cpu")
    logits, labels = predict_logits(heads, load_features(split["validation"], CACHE / "served")), label(split["validation"])
    temperature, on_validation = calibrate(logits, labels), scores(logits, labels)
    print("validation", json.dumps(on_validation), flush=True)
    failures = failed_conditions({**on_validation, "baseline_macro_f1": BASELINE_MACRO_F1})
    if failures or args.validation_only:
        # The test artists stay unseen until a model is good enough, so repeated attempts cannot tune to them.
        raise SystemExit("; ".join(failures) or "Stopped before the test set.")
    logits, labels = predict_logits(heads, load_features(split["test"], CACHE / "served")), label(split["test"])
    predicted = logits.argmax(axis=1)
    per_genre = f1_score(labels, predicted, average=None, labels=range(len(GENRE_IDS)))
    report = {
        "metrics": {**scores(logits, labels), "baseline_macro_f1": BASELINE_MACRO_F1}, "validation": on_validation,
        "per_genre_f1": dict(zip(GENRE_IDS, map(float, per_genre))),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=range(len(GENRE_IDS))).tolist(),
        "temperature": temperature,
        "data": {"manifest_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in (MANIFEST, EXTRA) if p.exists())).hexdigest(),
                 "split_seed": SPLIT_SEED, "tracks": {part: len(ids) for part, ids in split.items()}},
        "training": {"seed": args.seed, "pretrained": SOURCE, "pretrained_license": "CC BY-NC-SA 4.0"},
    }
    print(json.dumps({key: report[key] for key in ("metrics", "per_genre_f1", "temperature")}, indent=1))
    try:
        release(heads.state_dict(), report, MODELS)
        print(f"Released to {MODELS}")
    except ReleaseRefused as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
