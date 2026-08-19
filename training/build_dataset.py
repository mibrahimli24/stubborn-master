import argparse
import json
from pathlib import Path

import librosa
import numpy as np

try:
    from training.corpus_config import CORPUS_ROOT, MANIFEST_PATH, PROJECT_ROOT, STYLE_FAMILIES, normalize_family
except ModuleNotFoundError:
    from corpus_config import CORPUS_ROOT, MANIFEST_PATH, PROJECT_ROOT, STYLE_FAMILIES, normalize_family

LEGACY_CURVES = {
    "hiphop": [-14.0, -16.0, -19.0, -22.0, -26.0, -29.0, -31.0, -33.0, -34.0, -34.5, -35.0, -35.5, -36.0, -36.5, -37.0, -37.5, -38.0, -39.0, -41.0, -43.0],
    "edm": [-16.0, -17.0, -19.0, -21.5, -24.0, -27.0, -29.0, -31.0, -32.0, -32.5, -33.0, -33.5, -34.0, -34.5, -35.0, -36.0, -37.0, -38.5, -41.0, -44.0],
    "acoustic": [-23.0, -24.0, -24.5, -25.0, -25.5, -26.0, -26.5, -27.0, -27.5, -28.0, -29.0, -30.0, -31.0, -32.0, -33.0, -34.0, -35.5, -37.0, -38.5, -40.0],
    "metal": [-18.0, -19.0, -21.0, -23.0, -24.5, -25.5, -26.0, -26.5, -27.0, -27.5, -28.0, -29.0, -30.5, -32.0, -33.5, -35.0, -36.5, -38.0, -39.5, -41.0],
}


def extract_features(audio_path):
    audio, _ = librosa.load(audio_path, sr=22050, mono=True)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=audio, sr=22050, n_mels=20), ref=np.max)
    norm_mels = ((np.mean(mel, axis=1) + 80.0) / 80.0).tolist()
    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=22050, n_mfcc=4), axis=1)
    norm_mfcc = ((mfcc + 200.0) / 400.0).tolist()
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=audio, sr=22050, roll_percent=0.85))
    return norm_mels + norm_mfcc + [min(1.0, max(0.0, float(rolloff) / 11025.0))]


def style_curve(family):
    family = normalize_family(family)
    curve = np.array(LEGACY_CURVES.get(family, np.linspace(-18.0, -40.0, 20)), dtype=np.float32)
    profile = STYLE_FAMILIES[family]
    curve[:5] += profile["low"]
    curve[5:13] += profile["mid"]
    curve[13:] += profile["high"]
    curve -= curve.mean() - profile["target_lufs"]
    return ((curve + 80.0) / 80.0).clip(0.0, 1.0).tolist()


def iter_training_files(include_corpus):
    for family in ("hiphop", "edm", "acoustic", "metal"):
        for path in sorted((PROJECT_ROOT / "dataset" / family).glob("*.wav")):
            yield path, family, "local-dataset"
    if include_corpus and MANIFEST_PATH.exists():
        for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if item.get("path"):
                path = CORPUS_ROOT / item["path"]
                if path.exists():
                    yield path, normalize_family(item.get("genre", "indie")), "fma-cc"


def compile_production_matrix(include_corpus=False):
    features, targets, sources, families = [], [], [], []
    for path, family, source in iter_training_files(include_corpus):
        print(f"Profiling [{family.upper()}] {path.name}")
        features.append(extract_features(path))
        targets.append(style_curve(family))
        sources.append(source)
        families.append(normalize_family(family))
    if not features:
        raise RuntimeError("No training audio found")
    np.save(PROJECT_ROOT / "X_dataset.npy", np.asarray(features, dtype=np.float32))
    np.save(PROJECT_ROOT / "Y_dataset.npy", np.asarray(targets, dtype=np.float32))
    (PROJECT_ROOT / "training_sources.json").write_text(json.dumps({"sources": sources}, indent=2), encoding="utf-8")
    (PROJECT_ROOT / "training_families.json").write_text(json.dumps({"families": families}, indent=2), encoding="utf-8")
    print(f"Matrices built: X={np.asarray(features).shape}, Y={np.asarray(targets).shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-corpus", action="store_true")
    compile_production_matrix(parser.parse_args().include_corpus)
