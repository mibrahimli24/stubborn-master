import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import stft
from scipy.signal import resample_poly


MAX_ANALYSIS_SECONDS = 90
ANALYSIS_SAMPLE_RATE = 22050


def _mono(audio):
    return np.mean(audio, axis=1) if audio.ndim > 1 else audio


def _analysis_audio(audio, sample_rate):
    mono = _mono(audio)
    max_samples = int(MAX_ANALYSIS_SECONDS * sample_rate)
    if mono.size > max_samples:
        mono = mono[:max_samples]
    if sample_rate != ANALYSIS_SAMPLE_RATE and mono.size:
        mono = resample_poly(mono, ANALYSIS_SAMPLE_RATE, sample_rate)
        sample_rate = ANALYSIS_SAMPLE_RATE
    return mono, sample_rate


def _db(value):
    return float(20.0 * np.log10(max(float(value), 1e-12)))


def audio_metrics(audio, sample_rate):
    mono = _mono(audio)
    rms = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    meter = pyln.Meter(sample_rate)
    try:
        loudness = float(meter.integrated_loudness(audio))
        loudness_range = float(meter.loudness_range(audio))
    except (ValueError, RuntimeError):
        loudness = -70.0
        loudness_range = 0.0

    return {
        "loudness_lufs": loudness,
        "loudness_range_lu": loudness_range,
        "rms_db": _db(rms),
        "peak_db": _db(peak),
        "crest_factor": peak / rms if rms > 0 else 0.0,
        "headroom_db": max(0.0, -_db(peak)),
    }


def frequency_balance(audio, sample_rate):
    mono, sample_rate = _analysis_audio(audio, sample_rate)
    spectrum = np.abs(np.fft.rfft(mono))
    frequencies = np.fft.rfftfreq(mono.size, 1.0 / sample_rate)
    bands = {"low": (20.0, 250.0), "mid": (250.0, 2000.0), "high": (2000.0, 20000.0)}
    balance = {}
    for name, (low, high) in bands.items():
        values = spectrum[(frequencies >= low) & (frequencies < high)]
        balance[name] = _db(np.mean(values)) if values.size else -120.0
    return balance


def compression_per_band(before, after, sample_rate):
    before_mono, sample_rate = _analysis_audio(before, sample_rate)
    after_mono, _ = _analysis_audio(after, sample_rate)
    frame_length = min(2048, before_mono.size, after_mono.size)
    if frame_length < 32:
        return {"low_db": 0.0, "mid_db": 0.0, "high_db": 0.0}

    frequencies, _, before_spec = stft(before_mono, fs=sample_rate, nperseg=frame_length)
    _, _, after_spec = stft(after_mono, fs=sample_rate, nperseg=frame_length)
    reduction = np.maximum(0.0, 20.0 * np.log10(np.maximum(np.abs(before_spec), 1e-12)) -
                           20.0 * np.log10(np.maximum(np.abs(after_spec), 1e-12)))
    bands = {"low_db": (20.0, 250.0), "mid_db": (250.0, 2000.0), "high_db": (2000.0, 20000.0)}
    return {
        name: float(np.mean(reduction[mask, :])) if np.any(mask) else 0.0
        for name, (low, high) in bands.items()
        for mask in [(frequencies >= low) & (frequencies < high)]
    }


def analyze_files(before_path, after_path):
    before, sample_rate = sf.read(before_path)
    after, after_rate = sf.read(after_path)
    if sample_rate != after_rate:
        raise ValueError("Before and after files must use the same sample rate")
    before_window, analysis_rate = _analysis_audio(before, sample_rate)
    after_window, _ = _analysis_audio(after, sample_rate)
    before_metrics = audio_metrics(before_window, analysis_rate)
    after_metrics = audio_metrics(after_window, analysis_rate)
    before_metrics["frequency_balance"] = frequency_balance(before_window, analysis_rate)
    after_metrics["frequency_balance"] = frequency_balance(after_window, analysis_rate)
    return {
        "before": before_metrics,
        "after": after_metrics,
        "compression": compression_per_band(before_window, after_window, analysis_rate),
    }