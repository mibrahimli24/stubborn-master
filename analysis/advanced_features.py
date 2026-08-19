import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from pedalboard import Gain, HighShelfFilter, Limiter, PeakFilter, Pedalboard


STYLE_SIGNATURES = {
    "bright-pop": {"loudness": -11.0, "low": 1.5, "mid": 2.0, "high": 3.0, "description": "Bright, clear, and forward"},
    "heavy-electronic": {"loudness": -9.0, "low": 5.0, "mid": 0.0, "high": 2.0, "description": "Heavy low end with controlled brightness"},
    "warm-hiphop": {"loudness": -10.0, "low": 3.5, "mid": 1.5, "high": -1.0, "description": "Punchy, warm, and intimate"},
    "intimate": {"loudness": -12.0, "low": 1.0, "mid": 2.5, "high": -2.0, "description": "Close, soft, and dynamically restrained"},
    "lofi": {"loudness": -13.0, "low": 2.0, "mid": -1.0, "high": -3.0, "description": "Soft edges, warm mids, and relaxed top end"},
    "indie-rock": {"loudness": -11.0, "low": 1.0, "mid": 2.5, "high": 1.0, "description": "Forward guitars with energetic presence"},
    "cinematic": {"loudness": -16.0, "low": 2.5, "mid": 0.0, "high": 1.5, "description": "Wide, spacious, and dynamic"},
    "neo-soul": {"loudness": -12.0, "low": 2.5, "mid": 2.0, "high": 0.5, "description": "Silky mids with a rounded low end"},
    "drum-and-bass": {"loudness": -10.0, "low": 4.5, "mid": 0.5, "high": 2.5, "description": "Fast, controlled low end with crisp transients"},
    "ambient": {"loudness": -16.0, "low": 1.0, "mid": -1.0, "high": 2.0, "description": "Airy, restrained, and spacious"},
}


def apply_style(audio, sample_rate, style):
    signature = STYLE_SIGNATURES.get(style)
    if not signature:
        raise ValueError(f"Unknown style: {style}")
    board = Pedalboard([
        PeakFilter(cutoff_frequency_hz=100, gain_db=signature["low"], q=0.7),
        PeakFilter(cutoff_frequency_hz=2500, gain_db=signature["mid"], q=1.0),
        HighShelfFilter(cutoff_frequency_hz=9000, gain_db=signature["high"]),
    ])
    shaped = board(audio, sample_rate)
    current = pyln.Meter(sample_rate).integrated_loudness(shaped)
    return Pedalboard([Gain(gain_db=signature["loudness"] - current), Limiter(threshold_db=-0.5)])(shaped, sample_rate), signature


def enhance_vocals(audio, sample_rate):
    mono = np.mean(audio, axis=1) if audio.ndim > 1 else audio
    spectrum = np.abs(np.fft.rfft(mono))
    frequencies = np.fft.rfftfreq(mono.size, 1 / sample_rate)
    presence = float(np.mean(spectrum[(frequencies >= 2500) & (frequencies < 5000)]))
    body = float(np.mean(spectrum[(frequencies >= 150) & (frequencies < 350)]))
    vocal_confidence = float(np.clip(presence / max(body + presence, 1e-12) * 2.0, 0.0, 1.0))
    board = Pedalboard([
        PeakFilter(cutoff_frequency_hz=220, gain_db=1.5 * vocal_confidence, q=0.8),
        PeakFilter(cutoff_frequency_hz=3500, gain_db=2.5 * vocal_confidence, q=1.0),
        PeakFilter(cutoff_frequency_hz=8000, gain_db=-2.0 * vocal_confidence, q=1.2),
        HighShelfFilter(cutoff_frequency_hz=12000, gain_db=1.0 * vocal_confidence),
        Limiter(threshold_db=-1.0),
    ])
    return board(audio, sample_rate), {"vocal_confidence": vocal_confidence, "presence_gain_db": 2.5 * vocal_confidence}


def loudness_wars(audio, sample_rate):
    mono = np.mean(audio, axis=1) if audio.ndim > 1 else audio
    meter = pyln.Meter(sample_rate)
    loudness = float(meter.integrated_loudness(audio))
    rms = float(np.sqrt(np.mean(np.square(mono))))
    peak = float(np.max(np.abs(mono)))
    crest = peak / rms if rms else 0.0
    warnings = []
    if loudness > -8:
        warnings.append({"level": "RED", "message": f"{loudness:.1f} LUFS is likely over-limited", "recommendation": "Reduce toward -10 to -14 LUFS"})
    elif loudness > -11:
        warnings.append({"level": "YELLOW", "message": f"{loudness:.1f} LUFS is loud", "recommendation": "Check against a -14 LUFS streaming reference"})
    if crest < 3:
        warnings.append({"level": "YELLOW", "message": f"Crest factor is only {crest:.1f}", "recommendation": "Preserve more transient headroom"})
    return {"loudness_lufs": loudness, "crest_factor": crest, "safe": not warnings, "warnings": warnings}


def mixing_advice(stems):
    templates = {"vocals": (-2, "center", "presence EQ, short plate reverb"), "drums": (-6, "center", "parallel compression"), "bass": (-5, "mono below 120Hz", "sidechain from kick"), "guitars": (-8, "wide", "high-pass around 100Hz")}
    advice = []
    for stem in stems:
        label = stem["label"].lower()
        target, pan, effects = templates.get(label, (-10, "center", "high-pass and check phase"))
        advice.append({"stem": stem["label"], "suggested_level_db": target, "pan": pan, "effects": effects})
    return advice