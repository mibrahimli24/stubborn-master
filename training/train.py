"""Train GenreNet from random weights, evaluate it on held-out artists, and release it if it passes."""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from engine.features import MELS, WINDOW_FRAMES, normalise
from engine.genres import GENRE_IDS, primary_genre
from engine.model import GenreNet
from engine.predict import MODELS
from training.corpus import EXTRA, MANIFEST, ROOT, read_manifest
from training.prepare import FRAMES, load_mel, unpack
from training.release import MACRO_F1_BAR, TOP3_BAR, ReleaseRefused, release
from training.split import SPLIT_SEED, check_split, make_split

REPORTS = ROOT / "corpus" / "cache" / "runs"
EVAL_WINDOWS = 6
TARGET_PRECISION = 0.75
PRIMARY_SHARE = 0.6  # of a multi-genre track's target; its other genres share the rest


def load_part(ids, genre_of):
    """Spectrograms in one byte array (tiled to equal length), true lengths and labels."""
    mels = np.zeros((len(ids), MELS, FRAMES), np.uint8)
    lengths = np.zeros(len(ids), np.int64)
    for index, track_id in enumerate(ids):
        mel = load_mel(track_id)
        lengths[index] = mel.shape[1]
        mels[index] = np.pad(mel, ((0, 0), (0, FRAMES - mel.shape[1])), mode="wrap")
    labels = np.array([GENRE_IDS.index(genre_of[i]) for i in ids])
    return mels, lengths, labels


def genre_targets(tracks):
    """One row per track summing to 1, so a song tagged funk and soul is not taught that soul is wrong."""
    targets = np.zeros((len(tracks), len(GENRE_IDS)), np.float32)
    for row, track in zip(targets, tracks):
        genres = track["genres"]
        primary = primary_genre(genres)
        for genre in genres:
            row[GENRE_IDS.index(genre)] = 1 / len(genres) if primary is None or len(genres) == 1 else \
                PRIMARY_SHARE if genre == primary else (1 - PRIMARY_SHARE) / (len(genres) - 1)
    return targets


def sampling_weights(targets):
    """Between natural and fully balanced sampling, so scarce genres are seen often without being memorised."""
    weights = targets @ (1 / np.maximum(targets.sum(axis=0), 1)) ** 0.7
    return weights / weights.sum()


def random_eq(batch):
    """Smooth random tone curves, up to about 8 dB: users submit unmastered songs, the corpus is mastered."""
    knots = torch.randn(len(batch), 1, 7, device=batch.device) * 4
    return batch + nn.functional.interpolate(knots, size=MELS, mode="linear", align_corners=True).transpose(1, 2)


def mask(batch):
    for axis, size, most, count in ((1, MELS, 14, 2), (2, WINDOW_FRAMES, 60, 2)):
        for _ in range(count):
            width = torch.randint(0, most, (len(batch), 1), device=batch.device)
            start = (torch.rand(len(batch), 1, device=batch.device) * (size - width)).long()
            position = torch.arange(size, device=batch.device)[None]
            hidden = (position >= start) & (position < start + width)
            batch = batch.masked_fill(hidden.unsqueeze(2 if axis == 1 else 1), 0.0)
    return batch


def training_batch(mels, lengths, targets, chosen, rng, device):
    starts = [rng.integers(0, max(lengths[i] - WINDOW_FRAMES, 0) + 1) for i in chosen]
    batch = np.stack([mels[i, :, s:s + WINDOW_FRAMES] for i, s in zip(chosen, starts)])
    batch = torch.from_numpy(batch).to(device).float() / 2.55 - 100
    batch = random_eq(batch)
    batch = mask(normalise(batch))
    targets = torch.from_numpy(targets[chosen]).to(device)
    share, order = float(rng.beta(0.3, 0.3)), torch.randperm(len(batch), device=device)
    return batch * share + batch[order] * (1 - share), targets * share + targets[order] * (1 - share)


def evaluation_windows(part):
    """The evenly spaced windows used when serving, cut once and kept as bytes."""
    mels, lengths, _ = part
    cuts = []
    for mel, length in zip(mels, lengths):
        starts = np.linspace(0, max(length - WINDOW_FRAMES, 0), EVAL_WINDOWS).round().astype(int)
        cuts.append(np.stack([mel[:, s:s + WINDOW_FRAMES] for s in starts]))
    return torch.from_numpy(np.stack(cuts))


@torch.inference_mode()
def predict_logits(model, cuts, device):
    model.eval()
    results = []
    for group in cuts.split(32):
        batch = normalise(group.to(device).flatten(0, 1).float() / 2.55 - 100)
        with torch.autocast(device, enabled=device == "cuda"):
            results.append(model(batch).float().view(len(group), EVAL_WINDOWS, -1).mean(dim=1).cpu())
    return torch.cat(results).numpy()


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
    """Temperature that best fits validation, then the lowest confidence that is right 75% of the time."""
    loss = lambda t: -np.log(softmax(logits, t)[np.arange(len(labels)), labels] + 1e-12).mean()
    temperature = float(min(np.geomspace(0.3, 5, 80), key=loss))
    probabilities = softmax(logits, temperature)
    confidence, correct = probabilities.max(axis=1), probabilities.argmax(axis=1) == labels
    for threshold in np.arange(0.05, 1.0, 0.01):
        accepted = confidence >= threshold
        if accepted.any() and correct[accepted].mean() >= TARGET_PRECISION:
            return temperature, float(threshold)
    return temperature, 1.0


def baseline_score(train, test):
    """Logistic regression on per-band mean and spread, on the same split."""
    def summary(part):
        mels, lengths, _ = part
        rows = [unpack(m[:, :n]) for m, n in zip(mels, lengths)]
        return np.stack([np.concatenate([r.mean(axis=1) - r.mean(), r.std(axis=1)]) for r in rows])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=600, alpha=10, class_weight="balanced"))
    model.fit(summary(train), train[2])
    return float(f1_score(test[2], model.predict(summary(test)), average="macro"))


def fit(train, validation_cuts, validation_labels, epochs, batch_size, seed, device, checkpoint, run):
    torch.manual_seed(seed)
    model = GenreNet().to(device)
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998),
                                                  use_buffers=True)
    mels, lengths, train_targets = train
    weights = sampling_weights(train_targets)
    steps = max(len(mels) // batch_size, 1)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, total_steps=epochs * steps, pct_start=0.15)
    scaler, criterion = torch.amp.GradScaler(device, enabled=device == "cuda"), nn.CrossEntropyLoss(label_smoothing=0.05)
    parts = {"model": model, "average": average, "optimiser": optimiser, "schedule": schedule, "scaler": scaler}
    best, best_state, first = -1.0, None, 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        if saved["run"] == run:
            for name, part in parts.items():
                part.load_state_dict(saved[name])
            best, best_state, first = saved["best"], saved["best_state"], saved["epoch"]
            print(f"resuming after epoch {first}", flush=True)
    for epoch in range(first, epochs):
        # Seeding per epoch makes a resumed run draw the same batches as an uninterrupted one.
        torch.manual_seed(seed * 1000 + epoch)
        rng = np.random.default_rng([seed, epoch])
        model.train()
        started, total = time.time(), 0.0
        for _ in range(steps):
            batch, targets = training_batch(mels, lengths, train_targets, rng.choice(len(mels), batch_size, p=weights), rng, device)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = criterion(model(batch), targets)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            average.update_parameters(model)
            total += loss.item()
        result = scores(predict_logits(average.module, validation_cuts, device), validation_labels)
        print(f"epoch {epoch + 1}/{epochs} loss {total / steps:.3f} validation macro-F1 {result['macro_f1']:.3f} "
              f"top-3 {result['top3_accuracy']:.3f} ({time.time() - started:.0f}s)", flush=True)
        if result["macro_f1"] > best:
            best = result["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in average.module.state_dict().items()}
        temporary = checkpoint.with_suffix(".tmp")
        torch.save({**{name: part.state_dict() for name, part in parts.items()}, "run": run, "best": best,
                    "best_state": best_state, "epoch": epoch + 1}, temporary)
        os.replace(temporary, checkpoint)
    return best_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tracks = read_manifest()
    split = make_split(tracks, SPLIT_SEED)
    extra = read_manifest(EXTRA) if EXTRA.exists() else []
    split["train"] += [t["track_id"] for t in extra]
    tracks += extra
    check_split(split, tracks)
    genre_of = {t["track_id"]: t["genre"] for t in tracks}
    train, validation, test = (load_part(split[p], genre_of) for p in ("train", "validation", "test"))
    by_id = {t["track_id"]: t for t in tracks}
    targets = genre_targets([by_id[i] for i in split["train"]])
    print(f"{device}: {len(train[2])} train, {len(validation[2])} validation, {len(test[2])} test tracks", flush=True)
    validation_cuts = evaluation_windows(validation)
    REPORTS.mkdir(parents=True, exist_ok=True)
    manifest_hash = hashlib.sha256(b"".join(p.read_bytes() for p in (MANIFEST, EXTRA) if p.exists())).hexdigest()
    checkpoint, run = REPORTS / f"seed{args.seed}.checkpoint", [manifest_hash, args.epochs, args.batch_size, args.seed]
    state = fit((*train[:2], targets), validation_cuts, validation[2], args.epochs, args.batch_size, args.seed, device,
                checkpoint, run)
    torch.save(state, REPORTS / f"seed{args.seed}.pt")

    model = GenreNet().to(device)
    model.load_state_dict(state)
    validation_logits = predict_logits(model, validation_cuts, device)
    temperature, threshold = calibrate(validation_logits, validation[2])
    on_validation = scores(validation_logits, validation[2])
    print("validation", json.dumps(on_validation), flush=True)
    if on_validation["macro_f1"] < MACRO_F1_BAR or on_validation["top3_accuracy"] < TOP3_BAR:
        # The test artists stay unseen until a model is good enough, so repeated attempts cannot tune to them.
        raise SystemExit("Below the bar on validation. The test set was not used.")
    logits = predict_logits(model, evaluation_windows(test), device)
    predicted, confidence = logits.argmax(axis=1), softmax(logits, temperature).max(axis=1)
    accepted = confidence >= threshold
    per_genre = f1_score(test[2], predicted, average=None, labels=range(len(GENRE_IDS)))
    report = {
        "validation": on_validation,
        "metrics": {**scores(logits, test[2]), "baseline_macro_f1": baseline_score(train, test)},
        "per_genre_f1": dict(zip(GENRE_IDS, map(float, per_genre))),
        "confusion_matrix": confusion_matrix(test[2], predicted, labels=range(len(GENRE_IDS))).tolist(),
        "confident": {"share": float(accepted.mean()),
                      "accuracy": float((predicted == test[2])[accepted].mean()) if accepted.any() else None},
        "temperature": temperature, "threshold": threshold,
        "data": {"manifest_sha256": manifest_hash, "split_seed": SPLIT_SEED,
                 "tracks": {part: len(ids) for part, ids in split.items()}},
        "training": {"seed": args.seed, "epochs": args.epochs, "initialisation": "random"},
    }
    (REPORTS / f"seed{args.seed}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("metrics", "per_genre_f1", "confident", "threshold")}, indent=1))
    try:
        release(state, report, MODELS)
        print(f"Released to {MODELS}")
    except ReleaseRefused as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
