"""US-2 and US-4: splits, release gate and prediction."""
import json

import numpy as np
import pytest
import torch

from engine.genres import GENRE_IDS
from engine.model import GenreNet
from engine.predict import ModelUnavailable, load_predictor
from training.release import MACRO_F1_BAR, ReleaseRefused, failed_conditions, release
from training.split import SharedArtist, check_split, make_split
from tests.signals import song

GOOD = {"macro_f1": 0.60, "top3_accuracy": 0.90, "baseline_macro_f1": 0.40}


def corpus(artists=20, per_artist=2):
    return [{"track_id": f"{g}-{a}-{t}", "artist_id": f"{g}-{a}", "genre": g}
            for g in GENRE_IDS for a in range(artists) for t in range(per_artist)]


def test_split_is_artist_disjoint_complete_and_repeatable():
    tracks = corpus() + [{"track_id": "x", "artist_id": "pop-0", "genre": "rock"}]  # artist in two genres
    split = make_split(tracks, seed=1)
    check_split(split, tracks)
    assert sorted(sum((split[p] for p in ("train", "validation", "test")), [])) == sorted(t["track_id"] for t in tracks)
    genre = {t["track_id"]: t["genre"] for t in tracks}
    for part in ("train", "validation", "test"):
        assert {genre[i] for i in split[part]} == set(GENRE_IDS)
    assert len(split["train"]) / len(tracks) == pytest.approx(0.70, abs=0.05)
    assert make_split(list(reversed(tracks)), seed=1) == split
    assert make_split(tracks, seed=2) != split


def test_shared_artist_refuses_training():
    tracks = corpus()
    split = make_split(tracks, seed=1)
    moved = split["test"][0]
    other = next(t["track_id"] for t in tracks if t["artist_id"] == moved.rsplit("-", 1)[0] and t["track_id"] != moved)
    split["test"].remove(other)
    split["train"].append(other)
    with pytest.raises(SharedArtist, match=moved.rsplit("-", 1)[0]):
        check_split(split, tracks)


def test_empty_corpus_is_refused():
    with pytest.raises(ValueError, match="empty"):
        make_split([], seed=1)


@pytest.mark.parametrize("change,failed", [
    ({}, []),
    ({"macro_f1": 0.50}, []), ({"macro_f1": 0.4999}, ["macro_f1"]),
    ({"top3_accuracy": 0.80}, []), ({"top3_accuracy": 0.7999}, ["top3_accuracy"]),
    ({"baseline_macro_f1": 0.60}, ["baseline"]), ({"baseline_macro_f1": 0.5999}, []),
    ({"macro_f1": 0.0, "top3_accuracy": 0.0}, ["macro_f1", "top3_accuracy", "baseline"]),
    ({"macro_f1": float("nan")}, ["macro_f1", "baseline"]),
])
def test_release_bar(change, failed):
    result = failed_conditions({**GOOD, **change})
    assert len(result) == len(failed) and all(name in text for name, text in zip(failed, result))


def make_release(folder, threshold=0.0, seed=0):
    torch.manual_seed(seed)
    release(GenreNet().state_dict(), {"metrics": GOOD, "temperature": 1.0, "threshold": threshold}, folder)


def test_refused_release_keeps_the_previous_one(tmp_path):
    make_release(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    bad = {"metrics": {**GOOD, "macro_f1": MACRO_F1_BAR - 0.01}, "temperature": 1.0, "threshold": 0.0}
    with pytest.raises(ReleaseRefused, match="macro_f1"):
        release(GenreNet().state_dict(), bad, tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_prediction_contract(tmp_path):
    make_release(tmp_path)
    result = load_predictor(tmp_path).predict(song(seconds=12), 48000)
    assert set(result["probabilities"]) == set(GENRE_IDS)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    ranked = sorted(result["probabilities"].items(), key=lambda kv: -kv[1])
    assert [(t["genre"], t["confidence"]) for t in result["top"]] == ranked[:3]
    assert result["genre"] == ranked[0][0]


def test_prediction_ignores_playback_level(tmp_path):
    make_release(tmp_path)
    predictor, audio = load_predictor(tmp_path), song(seconds=12)
    a, b = predictor.predict(audio, 48000), predictor.predict(audio * 0.1, 48000)
    for genre in GENRE_IDS:
        assert a["probabilities"][genre] == pytest.approx(b["probabilities"][genre], abs=0.01)


def test_confidence_threshold_is_inclusive(tmp_path):
    make_release(tmp_path)
    confidence = load_predictor(tmp_path).predict(song(seconds=12), 48000)["top"][0]["confidence"]
    for threshold, confident in ((confidence, True), (confidence - 1e-6, True), (confidence + 1e-6, False)):
        make_release(tmp_path, threshold)
        assert load_predictor(tmp_path).predict(song(seconds=12), 48000)["confident"] is confident


def test_missing_or_altered_release_is_unavailable(tmp_path):
    with pytest.raises(ModelUnavailable):
        load_predictor(tmp_path)
    make_release(tmp_path)
    description = json.loads((tmp_path / "release.json").read_text())
    model = tmp_path / description["model_file"]
    data = bytearray(model.read_bytes())
    data[len(data) // 2] ^= 1
    model.write_bytes(data)
    with pytest.raises(ModelUnavailable, match="checksum"):
        load_predictor(tmp_path)
