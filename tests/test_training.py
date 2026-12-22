"""US-4 and US-6: evaluation arithmetic and where profile measurements come from."""
import numpy as np
import pytest

from engine.genres import GENRE_IDS
from engine.maest import FEATURES

from training import build_profiles, train
from training.train import calibrate, fit, genre_targets, predict_logits, scores, softmax


TRACKS = [{"genres": ["pop"]}, {"genres": ["pop", "rock", "metal"]}, {"genres": ["pop", "rock"]}]
POP, ROCK, METAL = (GENRE_IDS.index(g) for g in ("pop", "rock", "metal"))


def test_shared_targets_favour_the_primary_genre():
    rows = genre_targets(TRACKS, shared=True)
    assert rows[1, [METAL, POP, ROCK]] == pytest.approx([0.6, 0.2, 0.2])
    assert rows.sum(axis=1) == pytest.approx([1, 1, 1])


def test_single_targets_use_only_the_primary_unless_none_is_clear():
    rows = genre_targets(TRACKS, shared=False)
    assert rows[0, POP] == rows[1, METAL] == 1
    assert rows[2, [POP, ROCK]] == pytest.approx([0.5, 0.5])  # same tier: no primary
    assert rows.sum(axis=1) == pytest.approx([1, 1, 1])


def test_classifiers_learn_separable_genres_repeatably(monkeypatch):
    monkeypatch.setattr(train, "STEPS", 50)
    monkeypatch.setattr(train, "BATCH", 64)
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 1, (20, FEATURES)).astype(np.float32)
    labels = np.repeat(np.arange(20), 6)
    features = centres[labels] + rng.normal(0, 0.5, (120, FEATURES)).astype(np.float32)
    tracks = [{"genre": GENRE_IDS[i], "genres": [GENRE_IDS[i]]} for i in labels]
    first, second = (predict_logits(fit(features, tracks, 0, "cpu"), centres) for _ in range(2))
    assert first.argmax(axis=1).tolist() == list(range(20))
    np.testing.assert_allclose(first, second, atol=1e-4)


def test_calibration_cools_overconfident_scores():
    # Always 99.9% sure, right 6 times in 10.
    raw = np.zeros((100, 20))
    raw[:, 0] = 10
    labels = np.array([0] * 60 + [1] * 40)
    assert softmax(raw, calibrate(raw, labels))[0, 0] == pytest.approx(0.6, abs=0.05)


def logits(rows, size=20):
    """Each row lists class indices from most to least likely."""
    result = np.full((len(rows), size), -10.0)
    for i, row in enumerate(rows):
        for rank, index in enumerate(row):
            result[i, index] = 5 - rank
    return result


def test_scores_match_hand_calculation():
    # Truth 0,0,1,1. Top-1 right for rows 0 and 2; top-3 right for all but row 3 (its truth is ranked fourth).
    values = scores(logits([[0, 1, 2], [1, 0, 2], [1, 0, 2], [0, 2, 3, 1]]), np.array([0, 0, 1, 1]))
    assert values["top1_accuracy"] == 0.5 and values["top3_accuracy"] == 0.75
    assert values["macro_f1"] == pytest.approx(0.5)  # both classes: precision 1/2, recall 1/2


@pytest.mark.parametrize("count,supplied", [(0, False), (49, False), (50, True)])
def test_supplied_releases_replace_the_open_corpus_at_fifty(tmp_path, monkeypatch, count, supplied):
    monkeypatch.setattr(build_profiles, "REFERENCES", tmp_path)
    monkeypatch.setattr(build_profiles, "measure_file", str)
    folder = tmp_path / "metal"
    folder.mkdir()
    for i in range(count):
        (folder / f"{i}.WAV").touch()
    (folder / "cover.jpg").touch()
    corpus = [f"corpus-{i}" for i in range(500)]
    measured, source = build_profiles.reference_measurements("metal", corpus, map)
    if supplied:
        assert len(measured) == 50 and all("metal" in m for m in measured) and source.startswith("operator")
    else:
        assert measured == corpus[:200] and "Jamendo" in source
