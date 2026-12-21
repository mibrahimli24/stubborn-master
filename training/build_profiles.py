"""Build genre standards from the training split, or from releases placed in references/<genre>/."""
import os
from concurrent.futures import ProcessPoolExecutor

from engine.audio import AudioError, load_audio
from engine.genres import GENRE_IDS
from engine.measure import measure
from engine.predict import MODELS
from engine.profiles import MIN_TRACKS, ProfileShortfall, build_profile, save_profiles
from training.corpus import ROOT, read_manifest
from training.split import SPLIT_SEED, make_split

REFERENCES = ROOT / "references"
MOST_TRACKS = 200  # per genre from the open corpus; enough for stable medians
SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".aiff"}


def measure_file(path):
    try:
        return measure(*load_audio(path))
    except AudioError as error:
        print(f"skipped {path}: {error}", flush=True)
        return None


def reference_measurements(genre, training_paths, run):
    """Operator-supplied releases replace the open corpus once there are enough of them."""
    files = [p for p in sorted((REFERENCES / genre).glob("*")) if p.suffix.lower() in SUFFIXES]
    supplied = [m for m in run(measure_file, files) if m]
    if len(supplied) >= MIN_TRACKS:
        return supplied, "operator-supplied releases"
    if supplied:
        print(f"{genre}: {len(supplied)} of {MIN_TRACKS} supplied releases; using the open corpus for now")
    return [m for m in run(measure_file, training_paths[:MOST_TRACKS]) if m], "MTG-Jamendo training split (Creative Commons)"


def main():
    tracks, profiles = read_manifest(), {}
    training = set(make_split(tracks, SPLIT_SEED)["train"])
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 3)) as pool:
        for genre in GENRE_IDS:
            # Manifest order is already a seeded shuffle, so the first tracks are a fair sample.
            paths = [ROOT / t["path"] for t in tracks if t["genre"] == genre and t["track_id"] in training]
            try:
                p = profiles[genre] = build_profile(*reference_measurements(genre, paths, pool.map))
            except ProfileShortfall as error:
                print(f"{genre}: no profile, {error}", flush=True)
                continue
            print(f"{genre:20s}{p['tracks']:5d} tracks  {p['loudness']['median']:6.1f} LUFS  "
                  f"PLR {p['peak_to_loudness']['median']:5.1f}", flush=True)
    save_profiles(profiles, MODELS / "genre_profiles.json")


if __name__ == "__main__":
    main()
