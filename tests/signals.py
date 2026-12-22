"""Synthetic songs with known properties, so expectations are not copied from the code."""
import numpy as np
import pyloudnorm


def tone(level_dbfs=-20.0, seconds=12.0, rate=48000, hz=1000.0):
    t = np.arange(int(round(seconds * rate))) / rate
    return np.column_stack([10 ** (level_dbfs / 20) * np.sin(2 * np.pi * hz * t)] * 2)


def song(lufs=-24.0, seconds=14.0, rate=48000, seed=0, tilt=1.0, channels=2, drive=0.0):
    """Coloured noise with a beat: broadband, dynamic and slightly wide. `drive` saturates it like a dense mix."""
    rng = np.random.default_rng(seed)
    n = int(round(seconds * rate))
    f = np.fft.rfftfreq(n, 1 / rate)
    shape = np.where(f > 25, (np.maximum(f, 25) / 1000) ** (-tilt / 2), 0)
    noise = lambda: np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * shape, n)
    middle, side = noise(), 0.3 * noise()
    phase = (np.arange(n) / rate * 2) % 1
    middle = middle * (0.35 + 1.6 * np.exp(-9 * phase))
    audio = np.column_stack([middle + side, middle - side]) if channels == 2 else middle[:, None]
    if drive:
        audio = np.tanh(audio / audio.std() * drive)
    gain = lufs - pyloudnorm.Meter(rate).integrated_loudness(audio)
    return audio * 10 ** (gain / 20)
