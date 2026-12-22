"""Loudness, peak, tonal balance and stereo width of a song."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyloudnorm
from scipy.signal import firwin, lfilter, upfirdn, welch

BANDS = (31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)  # octave centres, Hz
PEAK_BLOCK = 32       # samples per peak reading
_CHUNK = PEAK_BLOCK * 8192
_PAD = PEAK_BLOCK * 4
_UPSAMPLER = (4 * firwin(4 * 24 + 1, 0.25, window=("kaiser", 6.0))).astype(np.float32)
_DELAY = 4 * 24 // 2


def db(power):
    return 10 * np.log10(np.maximum(power, 1e-20))


def loudness(audio, rate):
    return float(pyloudnorm.Meter(rate).integrated_loudness(audio))


def weighted_energy(audio, rate):
    """K-weighted energy of each PEAK_BLOCK, summed over channels: loudness at gain-curve resolution."""
    total = 0.0
    for channel in audio.T:
        for stage in pyloudnorm.Meter(rate)._filters.values():
            channel = lfilter(stage.b, stage.a, channel) * stage.passband_gain
        total = total + np.square(channel)
    usable = len(total) // PEAK_BLOCK * PEAK_BLOCK
    return total[:usable].reshape(-1, PEAK_BLOCK).sum(axis=1)


def loudness_from_energy(energy, rate):
    """BS.1770 gated loudness from `weighted_energy` output."""
    window, hop = round(0.4 * rate / PEAK_BLOCK), round(0.1 * rate / PEAK_BLOCK)
    total = np.concatenate([[0], np.cumsum(energy)])
    starts = np.arange(0, len(energy) - window + 1, hop)
    power = (total[starts + window] - total[starts]) / (window * PEAK_BLOCK)
    kept = power[-0.691 + db(power) > -70]
    if not len(kept):
        return -np.inf
    kept = kept[db(kept) > db(kept.mean()) - 10]
    return float(-0.691 + db(kept.mean()))


def peak_blocks(audio):
    """Highest 4x-oversampled level in each block of PEAK_BLOCK frames, across channels."""
    audio = audio.astype(np.float32)
    count = -(-len(audio) // PEAK_BLOCK)
    padded = np.pad(audio, ((_PAD, _PAD + count * PEAK_BLOCK - len(audio)), (0, 0)))

    def channel_peaks(channel):
        peaks = np.zeros(count, np.float32)
        for start in range(0, count * PEAK_BLOCK, _CHUNK):
            stop = min(start + _CHUNK, count * PEAK_BLOCK)
            first, frames = _DELAY + 4 * _PAD, 4 * (stop - start)
            dense = np.abs(upfirdn(_UPSAMPLER, channel[start:stop + 2 * _PAD], 4)[first:first + frames])
            peaks[start // PEAK_BLOCK:stop // PEAK_BLOCK] = dense.reshape(-1, 4 * PEAK_BLOCK).max(axis=1)
        return np.maximum(peaks, np.abs(channel[_PAD:-_PAD]).reshape(count, PEAK_BLOCK).max(axis=1))

    with ThreadPoolExecutor(2) as pool:
        return np.max(list(pool.map(channel_peaks, np.ascontiguousarray(padded.T))), axis=0).astype(np.float64)


def true_peak_db(audio):
    return float(2 * db(peak_blocks(audio).max()))


def tonal_balance(audio, rate):
    """Octave-band levels in dB relative to their mean; None where the sample rate has no such band."""
    size = min(len(audio), 2 ** int(np.ceil(np.log2(rate / 5))))
    frequency, density = welch(audio.T.astype(np.float32), rate, nperseg=size, noverlap=0)
    density = density.mean(axis=0)
    levels = np.full(len(BANDS), np.nan)
    for index, centre in enumerate(BANDS):
        inside = (frequency >= centre / 2 ** 0.5) & (frequency < centre * 2 ** 0.5)
        if centre < rate / 2 and inside.any():
            levels[index] = db(density[inside].sum() * (frequency[1] - frequency[0]))
    levels = np.maximum(levels, np.nanmax(levels) - 90)
    levels -= np.nanmean(levels)
    return [None if np.isnan(level) else float(level) for level in levels]


def tonal_gap(tonal, target):
    """Per-band dB needed to move `tonal` to `target`, ignoring overall level."""
    gap = np.array([np.nan if a is None or b is None else b - a for a, b in zip(tonal, target)], dtype=float)
    return np.nan_to_num(gap - np.nanmean(gap))


def tonal_distance(tonal, target):
    return float(np.sqrt(np.mean(np.square(tonal_gap(tonal, target)))))


def width(audio):
    """Side-to-mid energy in dB, or None for mono content."""
    if audio.shape[1] < 2:
        return None
    side = np.square(audio[:, 0] - audio[:, 1]).mean()
    middle = np.square(audio[:, 0] + audio[:, 1]).mean()
    return None if side <= middle * 1e-8 else float(np.clip(db(side) - db(middle), -60, 60))


def measure(audio, rate):
    with ThreadPoolExecutor(3) as pool:  # NumPy and SciPy release the interpreter lock here
        level, peak, tonal = (job.result() for job in (
            pool.submit(loudness, audio, rate), pool.submit(true_peak_db, audio), pool.submit(tonal_balance, audio, rate)))
    return {"loudness": level, "true_peak": peak, "peak_to_loudness": peak - level, "tonal": tonal, "width": width(audio)}
