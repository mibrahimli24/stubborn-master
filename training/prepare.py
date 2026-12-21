"""Decode every corpus excerpt once: cache its spectrogram and its mastering measurements."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from training.corpus import ROOT, read_manifest

FEATURES = ROOT / "corpus" / "cache" / "features"
FRAMES = 1900  # about 44 seconds


def pack(mel):
    """dB in [-100, 0] to one byte per value."""
    return np.clip((mel + 100) * 2.55, 0, 255).round().astype(np.uint8)


def unpack(stored):
    return stored.astype(np.float32) / 2.55 - 100


def prepare(track):
    import torch

    from engine.audio import AudioError, load_audio
    from engine.features import log_mel
    from engine.measure import measure

    torch.set_num_threads(1)
    output = FEATURES / f"{track['track_id']}.npz"
    if output.exists():
        return track["track_id"], None
    try:
        audio, rate = load_audio(ROOT / track["path"])
        measurement = measure(audio, rate)
        mel = log_mel(audio, rate)[:, :FRAMES]
    except (AudioError, ValueError) as error:
        return track["track_id"], str(error)
    temporary = output.with_suffix(".tmp")
    with open(temporary, "wb") as handle:
        np.savez(handle, mel=pack(mel), measurement=json.dumps(measurement))
    os.replace(temporary, output)
    return track["track_id"], None


def load_measurement(track_id):
    with np.load(FEATURES / f"{track_id}.npz") as data:
        return json.loads(str(data["measurement"]))


def load_mel(track_id):
    with np.load(FEATURES / f"{track_id}.npz") as data:
        return data["mel"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    args = parser.parse_args()
    FEATURES.mkdir(parents=True, exist_ok=True)
    tracks, failures = read_manifest(), 0
    with ProcessPoolExecutor(args.workers) as pool:
        for count, (track_id, error) in enumerate(pool.map(prepare, tracks, chunksize=8), 1):
            if error:
                failures += 1
                print(f"skipped {track_id}: {error}", flush=True)
            if count % 1000 == 0:
                print(f"prepared {count}/{len(tracks)}", flush=True)
    print(f"prepared {len(tracks) - failures}, skipped {failures}")


if __name__ == "__main__":
    main()
