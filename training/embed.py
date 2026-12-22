"""Run every corpus excerpt through MAEST once and keep the features. Re-running resumes."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from engine.audio import AudioError, load_audio
from engine.maest import Maest, crops
from training.corpus import EXTRA, ROOT, read_manifest
from training.split import SPLIT_SEED, make_split

CACHE = ROOT / "corpus" / "cache" / "maest"
BATCH = 8


def prepare(job):
    track, level = job
    try:
        audio, rate = load_audio(ROOT / track["path"])
    except AudioError as error:
        return track["track_id"], str(error)
    return track["track_id"], crops(audio, rate, **level).astype(np.float16)


def embed(tracks, folder, level, model, pool):
    """Save one feature file per track. `level` is {} for the serving level or {"level": None} for the song's own."""
    folder.mkdir(parents=True, exist_ok=True)
    missing = [(t, level) for t in tracks if not (folder / f"{t['track_id']}.npy").exists()]
    for start in range(0, len(missing), 240):  # in groups, to keep memory flat
        ready = []
        for track_id, result in pool.map(prepare, missing[start:start + 240], chunksize=4):
            if isinstance(result, str):
                print(f"skipped {track_id}: {result}", flush=True)
            else:
                ready.append((track_id, result.astype(np.float32)))
        for first in range(0, len(ready), BATCH):
            group = ready[first:first + BATCH]
            for (track_id, _), row in zip(group, model.features([song for _, song in group])):
                if not np.isfinite(row).all():
                    raise SystemExit(f"MAEST returned invalid numbers for {track_id}")
                np.save(folder / f"{track_id}.npy", row.astype(np.float16))
        print(f"{folder.name}: {min(start + 240, len(missing))}/{len(missing)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    tracks = read_manifest()
    split, by_id = make_split(tracks, SPLIT_SEED), {t["track_id"]: t for t in tracks}
    model = Maest(device="cuda" if torch.cuda.is_available() else "cpu")
    extra = read_manifest(EXTRA) if EXTRA.exists() else []
    with ProcessPoolExecutor(args.workers) as pool:
        # Training keeps each song's own level as natural variety; held-out songs go through the serving path.
        embed([by_id[i] for i in split["train"]] + extra, CACHE, {"level": None}, model, pool)
        embed([by_id[i] for part in ("validation", "test") for i in split[part]], CACHE / "served", {}, model, pool)


if __name__ == "__main__":
    main()
