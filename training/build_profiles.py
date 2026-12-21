"""Build genre standards from the training split, or from releases placed in references/<genre>/."""
import os
from concurrent.futures import ProcessPoolExecutor

from engine.audio import AudioError, load_audio
from engine.genres import GENRE_IDS
from engine.measure import measure
from engine.predict import MODELS
from engine.profiles import MIN_TRACKS, ProfileShortfall, build_profile, save_profiles
from training.corpus import ROOT, read_manifest
from training.prepare import FEATURES, load_measurement
from training.split import make_split

REFERENCES = ROOT / "references"
SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".aiff"}


def measure_file(path):
    try:
        return measure(*load_audio(path))
    except AudioError as error:
        print(f"skipped {path}: {error}", flush=True)
        return None


def choose_measurements(genre, supplied, open_corpus):
    """Operator-supplied releases replace the open corpus once there are enough of them."""
    if len(supplied) >= MIN_TRACKS:
        return supplied, "operator-supplied releases"
    if supplied:
        print(f"{genre}: {len(supplied)} of {MIN_TRACKS} supplied releases; using the open corpus until there are enough")
    return open_corpus, "MTG-Jamendo training split (Creative Commons)"


def main():
    tracks = [t for t in read_manifest() if (FEATURES / f"{t['track_id']}.npz").exists()]
    training = set(make_split(tracks, seed=0)["train"])
    profiles = {}
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 3)) as pool:
        for genre in GENRE_IDS:
            files = [p for p in (REFERENCES / genre).glob("*") if p.suffix.lower() in SUFFIXES]
            supplied = [m for m in pool.map(measure_file, files) if m]
            open_corpus = [load_measurement(t["track_id"]) for t in tracks if t["genre"] == genre and t["track_id"] in training]
            measurements, source = choose_measurements(genre, supplied, open_corpus)
            try:
                profiles[genre] = build_profile(measurements, source)
            except ProfileShortfall as error:
                print(f"{genre}: no profile, {error}")
                continue
            p = profiles[genre]
            print(f"{genre:20s}{p['tracks']:5d} tracks  {p['loudness']['median']:6.1f} LUFS  "
                  f"PLR {p['peak_to_loudness']['median']:5.1f}")
    save_profiles(profiles, MODELS / "genre_profiles.json")


if __name__ == "__main__":
    main()
