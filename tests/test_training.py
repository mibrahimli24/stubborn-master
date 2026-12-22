"""US-4 and US-6: evaluation arithmetic and where profile measurements come from."""
import numpy as np
import pytest

from engine.genres import GENRE_IDS

from training import build_profiles
from training.prepare import pack, unpack
from training.train import calibrate, genre_targets, sampling_weights, scores, softmax


def test_targets_share_multi_genre_songs_and_favour_the_primary():
    rows = genre_targets([{"genres": ["pop"]}, {"genres": ["pop", "rock", "metal"]}, {"genres": ["pop", "rock"]}])
    pop, rock, metal = (GENRE_IDS.index(g) for g in ("pop", "rock", "metal"))
    assert rows[0, pop] == 1
    assert rows[1, [metal, pop, rock]] == pytest.approx([0.6, 0.2, 0.2])
    assert rows[2, [pop, rock]] == pytest.approx([0.5, 0.5])  # same tier: no primary
    assert rows.sum(axis=1) == pytest.approx([1, 1, 1])


def test_scarce_genres_are_sampled_more_often_than_their_share():
    weights = sampling_weights(np.repeat(np.eye(20, dtype=np.float32)[:2], [90, 10], axis=0))
    assert weights.sum() == pytest.approx(1) and 0.10 < weights[90:].sum() < 0.50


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


def test_threshold_accepts_only_what_is_right_often_enough():
    # 60 sure answers that are right; 40 unsure answers that are right a quarter of the time.
    strong, weak = np.zeros((60, 20)), np.zeros((40, 20))
    strong[:, 0], weak[:, 0] = 8, 1
    labels = np.array([0] * 60 + [0] * 10 + [1] * 30)
    temperature, threshold = calibrate(np.vstack([strong, weak]), labels)
    confidence = softmax(np.vstack([strong, weak]), temperature).max(axis=1)
    assert confidence[0] >= threshold > confidence[-1]


def test_hopeless_model_is_never_confident():
    values = np.zeros((50, 20))
    values[:, 0] = 3
    assert calibrate(values, np.ones(50, int))[1] == 1.0


def test_packed_spectrogram_survives_within_a_quarter_decibel():
    mel = np.linspace(-100, 0, 1001, dtype=np.float32)
    assert np.abs(unpack(pack(mel)) - mel).max() < 0.25
    assert pack(np.array([-150.0, 20.0])).tolist() == [0, 255]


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


@pytest.mark.parametrize("frames", [430, 1200, 1900])
def test_evaluation_sees_exactly_what_serving_sees(frames):
    from engine.features import windows
    from engine.model import GenreNet
    from training.prepare import FRAMES
    from training.train import EVAL_WINDOWS, evaluation_windows, predict_logits
    import torch
    torch.manual_seed(0)
    model = GenreNet().eval()
    mel = np.random.default_rng(frames).integers(0, 255, (96, frames), dtype=np.uint8)
    stored = np.pad(mel, ((0, 0), (0, FRAMES - frames)), mode="wrap")[None]
    evaluated = predict_logits(model, evaluation_windows((stored, np.array([frames]), None)), "cpu")[0]
    serving = windows(unpack(mel), EVAL_WINDOWS)
    with torch.inference_mode():
        served = model(torch.from_numpy(serving)).mean(dim=0).numpy()
    np.testing.assert_allclose(evaluated, served, atol=1e-3)


def test_interrupted_training_resumes_to_the_same_model(tmp_path, monkeypatch, capsys):
    import torch
    from training import train
    rng = np.random.default_rng(0)
    part = (rng.integers(0, 255, (4, 96, 1900), dtype=np.uint8), np.full(4, 1900), np.eye(20, dtype=np.float32)[:4])
    cuts = train.evaluation_windows(part)[:2, :1].expand(-1, train.EVAL_WINDOWS, -1, -1)

    def run(checkpoint):
        return train.fit(part, cuts, np.arange(2), 2, 4, 0, "cpu", checkpoint, ["same run"])
    whole = run(tmp_path / "whole")

    predict, calls = train.predict_logits, []

    def power_cut(*args):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return predict(*args)
    monkeypatch.setattr(train, "predict_logits", power_cut)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "cut")
    monkeypatch.setattr(train, "predict_logits", predict)
    resumed = run(tmp_path / "cut")
    assert "resuming after epoch 1" in capsys.readouterr().out
    for name, value in whole.items():
        torch.testing.assert_close(resumed[name], value, rtol=1e-3, atol=1e-4)
