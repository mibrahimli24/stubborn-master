"""Log-mel spectrograms, computed identically for training and serving."""
import numpy as np
from scipy.fft import rfft
from scipy.signal import resample_poly

SAMPLE_RATE = 22050
FFT = 2048
HOP = 512
MELS = 96
WINDOW_FRAMES = 430   # about 10 seconds
FLOOR_DB = -100.0


def _mel_filters():
    to_mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    edges = 700 * (10 ** (np.linspace(to_mel(30), to_mel(11000), MELS + 2) / 2595) - 1)
    bins = np.fft.rfftfreq(FFT, 1 / SAMPLE_RATE)
    rising = (bins - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    falling = (edges[2:, None] - bins) / (edges[2:] - edges[1:-1])[:, None]
    filters = np.maximum(0, np.minimum(rising, falling))
    empty = filters.sum(axis=1) == 0
    filters[empty, np.abs(bins - edges[1:-1][empty, None]).argmin(axis=1)] = 1
    return (filters / filters.sum(axis=1, keepdims=True)).astype(np.float32)


_FILTERS = _mel_filters()
_WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FFT) / FFT)).astype(np.float32)


def log_mel(audio, rate):
    """(frames, channels) audio to a (MELS, time) array in dB, peak-normalised first."""
    mono = audio[:, 0] if audio.shape[1] == 1 else (audio[:, 0] + audio[:, 1]) / 2
    if np.abs(mono).max() < 1e-4 * np.abs(audio).max():  # opposite-polarity stereo cancels in mono
        mono = audio[:, 0]
    mono = (mono / max(np.abs(mono).max(), 1e-9)).astype(np.float32)
    if rate != SAMPLE_RATE:
        divisor = np.gcd(rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, rate // divisor)
    padded = np.pad(mono.astype(np.float32), FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT)[::HOP]
    mel = np.empty((MELS, len(frames)), np.float32)
    for start in range(0, len(frames), 512):  # in slices, to keep memory low on long songs
        spectrum = rfft(frames[start:start + 512] * _WINDOW, axis=1)
        mel[:, start:start + 512] = _FILTERS @ (spectrum.real ** 2 + spectrum.imag ** 2).T
    return 10 * np.log10(np.maximum(mel / (FFT / 4) ** 2, 10 ** (FLOOR_DB / 10)))


def windows(mel, count):
    """`count` evenly spaced, level-independent windows shaped (count, MELS, WINDOW_FRAMES)."""
    if mel.shape[1] < WINDOW_FRAMES:
        mel = np.pad(mel, ((0, 0), (0, WINDOW_FRAMES - mel.shape[1])), mode="wrap")
    last = mel.shape[1] - WINDOW_FRAMES
    starts = np.unique(np.linspace(0, last, count).round().astype(int))
    return normalise(np.stack([mel[:, s:s + WINDOW_FRAMES] for s in starts]).astype(np.float32))


def normalise(batch):
    """Remove overall level so loud masters and quiet mixes look alike. Accepts NumPy arrays and tensors."""
    return (batch - batch.mean((-2, -1), keepdims=True)) / 20
