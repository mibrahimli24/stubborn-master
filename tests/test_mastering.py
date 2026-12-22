"""US-6 and US-7: measurement, genre profiles and mastering."""
import numpy as np
import pyloudnorm
import pytest
from scipy.signal import resample_poly

from engine.audio import AudioError, check_audio, load_audio
from engine.mastering import AlreadyMastered, ceiling_for, limit, master
from engine.measure import (BANDS, loudness_from_energy, measure, tonal_distance, true_peak_db,
                            weighted_energy)
from engine.profiles import ProfileShortfall, build_profile, profile_from_reference
from tests.signals import song, tone

RATE = 48000


def lufs(audio):
    return pyloudnorm.Meter(RATE).integrated_loudness(audio)


def independent_true_peak(audio):
    return 20 * np.log10(np.abs(resample_poly(audio, 8, 1, axis=0)).max())


@pytest.fixture(scope="module")
def profile():
    reference = [measure(song(lufs=-13.0, seed=s, tilt=1.4, drive=1.5), RATE) for s in range(3)]
    return build_profile(reference * 17, "test")


# --- measurement -----------------------------------------------------------

def test_known_tone_measures_correctly():
    result = measure(tone(-20.0), RATE)
    # BS.1770: a 1 kHz stereo sine at -20 dBFS peak reads -20 LUFS (within meter tolerance)
    assert result["loudness"] == pytest.approx(-20.0, abs=0.1)
    assert result["true_peak"] == pytest.approx(-20.0, abs=0.1)
    assert int(np.argmax(result["tonal"])) == BANDS.index(1000)


def test_true_peak_sees_between_samples():
    # A quarter-rate sine sampled 45 degrees off its peaks: samples read 3.01 dB low.
    n = np.arange(RATE)
    audio = np.sin(np.pi / 2 * n + np.pi / 4)[:, None]
    assert 20 * np.log10(np.abs(audio).max()) == pytest.approx(-3.01, abs=0.01)
    assert true_peak_db(audio[2000:-2000]) == pytest.approx(0.0, abs=0.35)


def test_mono_and_dual_mono_have_no_width():
    assert measure(song(channels=1), RATE)["width"] is None
    assert measure(tone(), RATE)["width"] is None


# --- input limits ----------------------------------------------------------

def test_ten_seconds_of_audible_audio_is_the_minimum():
    check_audio(tone(seconds=10.0), RATE)
    with pytest.raises(AudioError, match="10 seconds"):
        check_audio(tone(seconds=9.6), RATE)
    padded = np.concatenate([tone(seconds=9.6), np.zeros((RATE * 5, 2))])
    with pytest.raises(AudioError, match="10 seconds"):
        check_audio(padded, RATE)


def test_silence_and_non_audio_are_rejected(tmp_path):
    with pytest.raises(AudioError, match="silent"):
        check_audio(np.zeros((RATE * 20, 2)), RATE)
    with pytest.raises(AudioError, match="silent"):
        check_audio(np.zeros((0, 2)), RATE)
    fake = tmp_path / "song.wav"
    fake.write_bytes(b"this is not audio" * 100)
    with pytest.raises(AudioError, match="decode"):
        load_audio(fake)


def test_non_finite_samples_are_rejected():
    audio = tone()
    audio[100, 0] = np.nan
    with pytest.raises(AudioError, match="invalid samples"):
        check_audio(audio, RATE)


# --- profiles --------------------------------------------------------------

def fake_measurement(value, width=-10.0):
    return {"loudness": value, "peak_to_loudness": 12.0, "true_peak": -1.0, "tonal": [0.0] * 10, "width": width}


def test_profile_statistics_and_origin():
    result = build_profile([fake_measurement(-float(v)) for v in range(1, 102)], "open corpus")
    assert result["loudness"] == {"median": -51.0, "p25": -76.0, "p75": -26.0}
    assert result["tracks"] == 101 and result["source"] == "open corpus"


@pytest.mark.parametrize("count,ok", [(0, False), (49, False), (50, True), (51, True)])
def test_profile_needs_fifty_tracks(count, ok):
    tracks = [fake_measurement(-12.0)] * count
    if ok:
        assert build_profile(tracks, "x")["tracks"] == count
    else:
        with pytest.raises(ProfileShortfall, match=f"{count} of 50"):
            build_profile(tracks, "x")


def test_mono_tracks_only_leave_the_width_statistic():
    tracks = [fake_measurement(-12.0, width=None)] * 30 + [fake_measurement(-12.0, width=-8.0)] * 20
    result = build_profile(tracks, "x")
    assert result["tracks"] == 50 and result["width"]["median"] == -8.0
    assert build_profile([fake_measurement(-12.0, width=None)] * 50, "x")["width"] is None


# --- mastering -------------------------------------------------------------

@pytest.mark.parametrize("target,ceiling", [(-14.0, -1.0), (-14.01, -1.0), (-13.99, -2.0), (-9.0, -2.0)])
def test_ceiling_rule(target, ceiling):
    assert ceiling_for(target) == ceiling


@pytest.mark.parametrize("channels", [1, 2])
def test_master_reaches_genre_standard(profile, channels):
    source = song(lufs=-24.0, tilt=0.6, seed=9, channels=channels, drive=1.0)
    before = source.copy()
    output, report = master(source, RATE, profile)
    assert lufs(output) == pytest.approx(profile["loudness"]["median"], abs=0.5)
    assert report["target_met"] is True
    assert independent_true_peak(output) <= report["ceiling"] + 0.1
    assert max(abs(g) for g in report["eq_gains"]) <= 6.0
    target = [band["median"] for band in profile["tonal"]]
    assert tonal_distance(measure(output, RATE)["tonal"], target) < tonal_distance(measure(source, RATE)["tonal"], target)
    assert output.shape == source.shape
    assert np.array_equal(source, before)  # caller's audio is untouched


def test_eq_is_capped_for_an_extreme_song(profile):
    _, report = master(song(lufs=-24.0, tilt=-1.0, seed=3), RATE, profile)
    assert max(abs(g) for g in report["eq_gains"]) <= 6.0


def test_streaming_target(profile):
    output, report = master(song(lufs=-26.0, seed=4), RATE, profile, loudness="streaming")
    assert lufs(output) == pytest.approx(-14.0, abs=0.5)
    assert report["ceiling"] == -1.0 and independent_true_peak(output) <= -0.9


def test_excessive_limiting_stops_and_is_reported(profile):
    loud = {**profile, "loudness": {"median": -2.0, "p25": -2.0, "p75": -2.0}}
    output, report = master(song(lufs=-24.0, seed=5), RATE, loud)
    assert report["target_met"] is False
    assert report["peak_reduction"] <= 8.01
    assert report["loudness_reached"] == pytest.approx(lufs(output), abs=0.1)
    assert report["loudness_reached"] < -2.5


def test_already_mastered_needs_confirmation(profile):
    target = profile["loudness"]["median"]
    with pytest.raises(AlreadyMastered):
        master(song(lufs=target + 0.01, seed=6), RATE, profile)
    with pytest.raises(AlreadyMastered):
        master(song(lufs=target, seed=6) * 1.0000001, RATE, profile)
    output, _ = master(song(lufs=target + 2, seed=6, drive=1.0), RATE, profile, allow_mastered=True)
    assert lufs(output) == pytest.approx(target, abs=0.5)
    master(song(lufs=target - 0.05, seed=6), RATE, profile)


def test_limiter_leaves_quiet_audio_alone_and_catches_a_spike():
    quiet = tone(-20.0)
    np.testing.assert_allclose(limit(quiet, 0.0, -1.0)[0], quiet, atol=1e-9)
    spiked = quiet.copy()
    spiked[RATE * 5] = 1.5
    limited, reduction = limit(spiked, 0.0, -1.0)
    assert independent_true_peak(limited) <= -0.9 and reduction > 3
    np.testing.assert_allclose(limited[:RATE * 4], quiet[:RATE * 4], atol=1e-9)


def test_fast_loudness_agrees_with_the_standard_meter():
    for audio in (song(seed=1), song(seed=2, channels=1), np.concatenate([song(seed=3), song(lufs=-60.0, seed=3)])):
        assert loudness_from_energy(weighted_energy(audio, RATE), RATE) == pytest.approx(lufs(audio), abs=0.1)


def test_reference_track_becomes_the_target():
    reference = measure(song(lufs=-11.0, tilt=1.2, seed=7, drive=2.0), RATE)
    output, _ = master(song(lufs=-22.0, tilt=0.8, seed=8, drive=1.5), RATE, profile_from_reference(reference))
    assert lufs(output) == pytest.approx(-11.0, abs=0.5)
