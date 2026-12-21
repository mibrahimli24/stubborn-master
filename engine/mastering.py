"""Fit a song to a measured profile without exceeding fixed safety limits."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pedalboard import Compressor
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import firwin2, oaconvolve

from engine.measure import (BANDS, PEAK_BLOCK, db, loudness as measure_loudness, loudness_from_energy, measure,
                            peak_blocks, tonal_balance, tonal_distance, tonal_gap, true_peak_db, weighted_energy)

STREAMING_LUFS = -14.0
MAX_EQ_DB = 6.0
MAX_PEAK_REDUCTION_DB = 8.0
TOLERANCE_LU = 0.5
MAX_WIDTH_DB = 3.0
LIMITER_SHARE_DB = 4.0
ABSENT_BAND_DB = 18.0     # a band this far below target holds no music worth boosting
EQ_STRENGTHS = (0.6, 0.3, 0.0)
DISTANCE_TOLERANCE_DB = 0.05


class AlreadyMastered(ValueError):
    pass


def ceiling_for(target):
    return -2.0 if target > STREAMING_LUFS else -1.0


def _reduction_curve(peaks_db, gain_db, ceiling_db):
    """Per-block gain change in dB that keeps every peak under the ceiling."""
    needed = np.minimum(0.0, ceiling_db - gain_db - peaks_db)
    if needed.min() == 0:
        return needed
    reach = 4  # blocks of look-ahead, about 3 ms at 48 kHz
    held = minimum_filter1d(needed, 2 * (reach + 1) + 1).tolist()
    release, state = np.exp(-1 / 90), 0.0
    for index, value in enumerate(held):
        state = min(value, state * release)
        held[index] = state
    curve = uniform_filter1d(np.asarray(held), 2 * reach + 1)
    curve[curve > -1e-9] = 0.0
    return curve


def _apply_curve(audio, gain_db, curve):
    centres = (np.arange(len(curve)) + 0.5) * PEAK_BLOCK
    return audio * 10 ** ((gain_db + np.interp(np.arange(len(audio)), centres, curve)) / 20)[:, None]


def limit(audio, gain_db, ceiling_db):
    """Apply gain, then hold true peaks under the ceiling. Returns (audio, peak reduction in dB)."""
    peaks = 2 * db(peak_blocks(audio))
    curve = _reduction_curve(peaks, gain_db, ceiling_db)
    return _apply_curve(audio, gain_db, curve), max(0.0, float(peaks.max() + gain_db - ceiling_db))


def _equalise(audio, rate, gains):
    if not np.any(gains):
        return audio
    taps = 2 * int(rate * 0.043) + 1
    edges = [f for f in BANDS if f < rate / 2]
    grid = np.concatenate([[0], np.geomspace(20, rate / 2, 256)])
    grid[-1] = rate / 2
    curve = np.interp(np.log2(np.maximum(grid, 1)), np.log2(edges), gains[:len(edges)])
    return oaconvolve(audio, firwin2(taps, grid, 10 ** (curve / 20), fs=rate)[:, None], mode="same", axes=0)


def _set_width(audio, change_db):
    middle, side = (audio[:, 0] + audio[:, 1]) / 2, (audio[:, 0] - audio[:, 1]) / 2 * 10 ** (change_db / 20)
    return np.column_stack([middle + side, middle - side])


def _shape(audio, rate, before, profile, target_tonal, strength, target, ceiling):
    gap = tonal_gap(before["tonal"], target_tonal)
    gains = np.where(gap > ABSENT_BAND_DB, 0.0, np.clip(gap * strength, -MAX_EQ_DB, MAX_EQ_DB))
    shaped, width_change, compressed = _equalise(audio, rate, gains), 0.0, False
    if strength:
        if before["width"] is not None and profile["width"]:
            width_change = float(np.clip((profile["width"]["median"] - before["width"]) / 2, -MAX_WIDTH_DB, MAX_WIDTH_DB))
            shaped = _set_width(shaped, width_change)
        # How far peaks must fall relative to loudness; the limiter alone handles the first few dB.
        squeeze = before["peak_to_loudness"] - (ceiling - target)
        if squeeze > LIMITER_SHARE_DB:
            compressed = True
            compressor = Compressor(threshold_db=measure_loudness(shaped, rate) + 5, attack_ms=3, release_ms=120,
                                    ratio=float(np.clip(1.5 + (squeeze - LIMITER_SHARE_DB) / 3, 1.5, 4)))
            shaped = compressor(shaped.T.astype(np.float32), rate).T.astype(np.float64)
    return shaped, gains, width_change, compressed


def _reach_loudness(audio, rate, target, ceiling):
    with ThreadPoolExecutor(2) as pool:
        found, energy = pool.submit(peak_blocks, audio), weighted_energy(audio, rate)
        peaks = 2 * db(found.result())
    inner = ceiling - 0.1  # gain movement can add a little between samples
    most = inner + MAX_PEAK_REDUCTION_DB - float(peaks.max())

    def reached(gain):
        curve = _reduction_curve(peaks, gain, inner)
        return loudness_from_energy(energy * 10 ** ((gain + curve[:len(energy)]) / 10), rate)

    gain = min(target - loudness_from_energy(energy, rate), most)
    for _ in range(12):
        missing = target - reached(gain)
        if abs(missing) < 0.05 or (gain >= most and missing > 0):
            break
        gain = min(gain + missing, most)
    output = _apply_curve(audio, gain, _reduction_curve(peaks, gain, inner))
    excess = true_peak_db(output) - ceiling
    if excess > 0:
        output = output * 10 ** (-excess / 20)
    return output, max(0.0, float(peaks.max() + gain - inner))


def master(audio, rate, profile, loudness="genre", allow_mastered=False):
    """Return (mastered audio, report). `loudness` is "genre" or "streaming"."""
    if loudness not in ("genre", "streaming"):
        raise ValueError("Loudness must be 'genre' or 'streaming'")
    target = STREAMING_LUFS if loudness == "streaming" else profile["loudness"]["median"]
    before = measure(audio, rate)
    if before["loudness"] >= target and not allow_mastered:
        raise AlreadyMastered(f"This song measures {before['loudness']:.1f} LUFS, at or above the {target:.1f} LUFS "
                              "target. It may already be mastered.")
    ceiling = ceiling_for(target)
    target_tonal = [band["median"] if band else None for band in profile["tonal"]]
    distance = tonal_distance(before["tonal"], target_tonal)
    for strength in EQ_STRENGTHS:
        shaped, gains, width_change, compressed = _shape(audio, rate, before, profile, target_tonal, strength, target, ceiling)
        output, reduction = _reach_loudness(shaped, rate, target, ceiling)
        if tonal_distance(tonal_balance(output, rate), target_tonal) <= distance + DISTANCE_TOLERANCE_DB:
            break
    after = measure(output, rate)
    return output, {
        "target_loudness": target, "ceiling": ceiling, "loudness_reached": after["loudness"],
        "target_met": bool(abs(after["loudness"] - target) <= TOLERANCE_LU),
        "eq_gains": [float(g) for g in gains], "width_change": width_change, "compressed": compressed,
        "peak_reduction": reduction, "before": before, "after": after,
        "tonal_distance": {"before": distance, "after": tonal_distance(after["tonal"], target_tonal)},
    }
