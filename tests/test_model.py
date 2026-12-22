"""US-2 and US-4: splits, release gate and prediction."""
import json

import numpy as np
import pytest
import torch

from engine.genres import GENRE_IDS
from engine import maest
from engine.maest import FEATURES, FRAMES, crops
from engine.predict import Heads, ModelUnavailable, load_suggester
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
    ({"macro_f1": 0.45}, []), ({"macro_f1": 0.4499}, ["macro_f1"]),
    ({"top3_accuracy": 0.75}, []), ({"top3_accuracy": 0.7499}, ["top3_accuracy"]),
    ({"baseline_macro_f1": 0.60}, ["baseline"]), ({"baseline_macro_f1": 0.5999}, []),
    ({"macro_f1": 0.0, "top3_accuracy": 0.0}, ["macro_f1", "top3_accuracy", "baseline"]),
    ({"macro_f1": float("nan")}, ["macro_f1", "baseline"]),
])
def test_release_bar(change, failed):
    result = failed_conditions({**GOOD, **change})
    assert len(result) == len(failed) and all(name in text for name, text in zip(failed, result))


class FakeMaest:
    """Stands in for the 350 MB network: features depend on the spectrogram it is given."""

    def features(self, songs):
        rows = [np.resize(crops.mean(axis=(0, 1)), FEATURES) for crops in songs]
        return np.stack(rows).astype(np.float32)


def make_release(folder, seed=0):
    torch.manual_seed(seed)
    release(Heads().state_dict(), {"metrics": GOOD, "temperature": 1.0}, folder)


def suggester(folder):
    return load_suggester(folder, FakeMaest())


def test_refused_release_keeps_the_previous_one(tmp_path):
    make_release(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    bad = {"metrics": {**GOOD, "macro_f1": MACRO_F1_BAR - 0.01}, "temperature": 1.0}
    with pytest.raises(ReleaseRefused, match="macro_f1"):
        release(Heads().state_dict(), bad, tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_suggestions_cover_every_genre_in_order(tmp_path):
    make_release(tmp_path)
    result = suggester(tmp_path).suggest(song(seconds=12), 48000)
    assert {r["genre"] for r in result} == set(GENRE_IDS) and len(result) == 20
    confidences = [r["confidence"] for r in result]
    assert confidences == sorted(confidences, reverse=True) and sum(confidences) == pytest.approx(1.0, abs=1e-6)


def test_quiet_and_loud_copies_look_the_same_to_the_model():
    audio = song(seconds=12)
    np.testing.assert_allclose(crops(audio * 0.05, 48000), crops(audio, 48000), atol=1e-3)
    assert np.abs(crops(audio * 0.05, 48000, None) - crops(audio, 48000, None)).max() > 0.3


@pytest.mark.parametrize("seconds", [10, 30, 44, 60])
def test_model_input_has_a_fixed_shape(seconds):
    result = crops(song(seconds=seconds), 44100)
    assert result.shape == (2, FRAMES, 96) and np.isfinite(result).all()


def test_only_the_middle_of_a_song_is_heard():
    rate, rng = 16000, np.random.default_rng(0)
    audio = rng.normal(0, 0.1, (90 * rate, 2))
    changed = audio.copy()
    changed[:20 * rate] = changed[-20 * rate:] = 0
    np.testing.assert_array_equal(crops(audio, rate), crops(changed, rate))


def test_opposite_polarity_stereo_is_still_heard():
    left = song(seconds=12)[:, 0]
    np.testing.assert_allclose(crops(np.stack([left, -left], axis=1), 48000), crops(left[:, None], 48000), atol=1e-5)


def test_missing_or_altered_release_is_unavailable(tmp_path):
    with pytest.raises(ModelUnavailable):
        suggester(tmp_path)
    make_release(tmp_path)
    description = json.loads((tmp_path / "release.json").read_text())
    model = tmp_path / description["model_file"]
    data = bytearray(model.read_bytes())
    data[len(data) // 2] ^= 1
    model.write_bytes(data)
    with pytest.raises(ModelUnavailable, match="checksum"):
        suggester(tmp_path)


def test_missing_pretrained_weights_are_explained(tmp_path, monkeypatch):
    from engine import predict
    make_release(tmp_path)
    monkeypatch.setattr(predict, "Maest", lambda: maest.Maest(tmp_path / "nowhere"))
    with pytest.raises(ModelUnavailable, match="engine.maest"):
        load_suggester(tmp_path)


def test_damaged_download_is_discarded(tmp_path, monkeypatch):
    import io
    monkeypatch.setattr(maest, "urlopen", lambda url, timeout: io.BytesIO(b"not the model"))
    with pytest.raises(SystemExit, match="checksum"):
        maest.download(tmp_path)
    assert list(tmp_path.iterdir()) == []
