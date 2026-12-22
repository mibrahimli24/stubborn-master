"""Decode every corpus excerpt once and cache its spectrogram. Unusable excerpts leave the manifest."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from engine.audio import AudioError, load_audio
from engine.features import log_mel
from training.corpus import EXTRA, MANIFEST, ROOT, read_manifest, write_manifest

FEATURES = ROOT / "corpus" / "cache" / "features"
FRAMES = 1900  # about 44 seconds


def pack(mel):
    """dB in [-100, 0] to one byte per value."""
    return np.clip((mel + 100) * 2.55, 0, 255).round().astype(np.uint8)


def unpack(stored):
    return stored.astype(np.float32) / 2.55 - 100


def prepare(track):
    output = FEATURES / f"{track['track_id']}.npy"
    if output.exists():
        return None
    try:
        mel = log_mel(*load_audio(ROOT / track["path"]))[:, :FRAMES]
    except AudioError as error:
        return str(error)
    temporary = output.with_suffix(".tmp")
    with open(temporary, "wb") as handle:
        np.save(handle, pack(mel))
    os.replace(temporary, output)
    return None


def load_mel(track_id):
    return np.load(FEATURES / f"{track_id}.npy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    args = parser.parse_args()
    FEATURES.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for manifest in (MANIFEST, EXTRA):
            if manifest.exists():
                prepare_all(manifest, pool)


def prepare_all(manifest, pool):
    tracks, usable = read_manifest(manifest), []
    for count, (track, error) in enumerate(zip(tracks, pool.map(prepare, tracks, chunksize=8)), 1):
        if error:
            print(f"skipped {track['track_id']}: {error}", flush=True)
        else:
            usable.append(track)
        if count % 1000 == 0:
            print(f"prepared {count}/{len(tracks)}", flush=True)
    write_manifest(usable, manifest)
    print(f"prepared {len(usable)}, removed {len(tracks) - len(usable)} from the manifest")


if __name__ == "__main__":
    main()
