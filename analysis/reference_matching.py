import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from pedalboard import Gain, HighShelfFilter, Limiter, PeakFilter, Pedalboard


def _to_mono(audio):
    return librosa.to_mono(audio.T) if audio.ndim > 1 else audio


def extract_reference_profile(audio_path, analysis_sr=22050):
    audio, sample_rate = sf.read(audio_path)
    mono = _to_mono(audio)
    if sample_rate != analysis_sr:
        mono = librosa.resample(mono, orig_sr=sample_rate, target_sr=analysis_sr)

    mel_spec = librosa.feature.melspectrogram(y=mono, sr=analysis_sr, n_mels=20)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    rms = float(np.sqrt(np.mean(np.square(mono))))
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0

    return {
        "loudness_lufs": float(pyln.Meter(sample_rate).integrated_loudness(audio)),
        "spectrum": np.mean(mel_db, axis=1).tolist(),
        "crest_factor": peak / rms if rms > 0 else 0.0,
    }


def apply_reference_profile(audio, sample_rate, profile):
    mono = _to_mono(audio)
    analysis_audio = mono
    analysis_sr = sample_rate
    if sample_rate != 22050:
        analysis_audio = librosa.resample(mono, orig_sr=sample_rate, target_sr=22050)
        analysis_sr = 22050

    mel_spec = librosa.feature.melspectrogram(y=analysis_audio, sr=analysis_sr, n_mels=20)
    user_spectrum = np.mean(librosa.power_to_db(mel_spec, ref=np.max), axis=1)
    spectrum_diff = np.asarray(profile["spectrum"]) - user_spectrum

    low_gain = float(np.clip(np.mean(spectrum_diff[0:4]), -6.0, 6.0))
    mid_gain = float(np.clip(np.mean(spectrum_diff[4:12]), -6.0, 6.0))
    high_gain = float(np.clip(np.mean(spectrum_diff[12:]), -6.0, 6.0))

    eq_board = Pedalboard([
        PeakFilter(cutoff_frequency_hz=100.0, gain_db=low_gain, q=0.7),
        PeakFilter(cutoff_frequency_hz=2500.0, gain_db=mid_gain, q=1.0),
        HighShelfFilter(cutoff_frequency_hz=9000.0, gain_db=high_gain),
    ])
    matched = eq_board(audio, sample_rate)

    current_lufs = pyln.Meter(sample_rate).integrated_loudness(matched)
    gain_needed = float(np.clip(profile["loudness_lufs"] - current_lufs, -6.0, 6.0))
    final_board = Pedalboard([
        Gain(gain_db=gain_needed),
        Limiter(threshold_db=-0.5, release_ms=100.0),
    ])

    return final_board(matched, sample_rate), {
        "low_gain_db": low_gain,
        "mid_gain_db": mid_gain,
        "high_gain_db": high_gain,
        "loudness_gain_db": gain_needed,
    }