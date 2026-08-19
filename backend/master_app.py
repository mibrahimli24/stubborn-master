import os
import torch
import soundfile as sf
import librosa
import numpy as np
from pedalboard import Pedalboard, Compressor, Gain, Limiter, PeakFilter, HighShelfFilter
import pyloudnorm as pyln
from backend.model import MasteringBrain
import joblib
from pathlib import Path
from functools import lru_cache

PROJECT_ROOT = Path(__file__).resolve().parent.parent

GENRES = ["hiphop", "edm", "acoustic", "metal"]


@lru_cache(maxsize=1)
def get_inference_engine():
    brain = MasteringBrain()
    brain.load_state_dict(torch.load(PROJECT_ROOT / "mastering_brain.pth", map_location=torch.device("cpu")))
    brain.eval()
    scaler = joblib.load(PROJECT_ROOT / "feature_scaler.pkl")
    return brain, scaler


def run_production_master(input_path, output_path, genre="auto", blend=None, eq_override=None):
    brain, scaler = get_inference_engine()
    
    y, sr = sf.read(input_path)
    y_mono = librosa.to_mono(y.T) if len(y.shape) > 1 else y
    
    # Resample to 22050Hz for consistent feature extraction
    y_resampled = librosa.resample(y_mono, orig_sr=sr, target_sr=22050)
    
    # 1. Extract 20 Mel-Spectrogram Bins (same as training)
    mel_spec = librosa.feature.melspectrogram(y=y_resampled, sr=22050, n_mels=20)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    average_spectrum = np.mean(mel_db, axis=1)
    norm_mels = [(x - (-80.0)) / (0.0 - (-80.0)) for x in average_spectrum]
    
    # 2. Extract 4 MFCC Coefficients (same as training)
    mfcc = librosa.feature.mfcc(y=y_resampled, sr=22050, n_mfcc=4)
    mean_mfcc = np.mean(mfcc, axis=1)
    norm_mfcc = list((mean_mfcc - (-200.0)) / (200.0 - (-200.0)))
    
    # 3. Extract 1 Spectral Rolloff (same as training)
    rolloff = librosa.feature.spectral_rolloff(y=y_resampled, sr=22050, roll_percent=0.85)
    mean_rolloff = np.mean(rolloff)
    norm_rolloff = [min(1.0, max(0.0, mean_rolloff / 11025.0))]
    
    # 4. Combine into exact 25-element feature vector (matches training)
    features = np.array(norm_mels + norm_mfcc + norm_rolloff)
    
    # 5. Run through model
    X_in = torch.tensor(scaler.transform(features.reshape(1, -1)), dtype=torch.float32)
    
    with torch.no_grad():
        auto_ratios = brain.gating_network(X_in).squeeze()
        if blend is not None:
            ratios_tensor = torch.tensor(blend, dtype=torch.float32)
            ratios = (ratios_tensor / ratios_tensor.sum()).numpy()
            expert_outputs = torch.stack([expert(X_in) for expert in brain.experts], dim=1)
            bp = torch.tanh(torch.sum(expert_outputs * ratios_tensor.view(1, 4, 1), dim=1)).squeeze().numpy()
        elif genre in GENRES:
            genre_index = GENRES.index(genre)
            ratios = np.zeros(4, dtype=np.float32)
            ratios[genre_index] = 1.0
            bp = torch.tanh(brain.experts[genre_index](X_in)).squeeze().numpy()
        else:
            ratios = auto_ratios.numpy()
            bp = torch.tanh(brain(X_in)).squeeze().numpy()
    
    # Map model outputs to DSP parameters (using training multipliers)
    # Output 0: Low-End Gain (100Hz) - trained with 6.0x
    # Output 1: Mid-Range Gain (2.5kHz) - trained with 8.0x  
    # Output 2: High-End Gain (9kHz) - trained with 8.0x
    low_gain_db = bp[0] * 6.0
    mid_gain_db = bp[1] * 8.0
    high_gain_db = bp[2] * 8.0
    if eq_override:
        low_gain_db = float(eq_override.get("low", low_gain_db))
        mid_gain_db = float(eq_override.get("mid", mid_gain_db))
        high_gain_db = float(eq_override.get("high", high_gain_db))
    
    # 6. Process Audio with trained EQ parameters only
    board = Pedalboard([
        PeakFilter(cutoff_frequency_hz=100.0, gain_db=low_gain_db, q=0.7),
        PeakFilter(cutoff_frequency_hz=2500.0, gain_db=mid_gain_db, q=1.0),
        HighShelfFilter(cutoff_frequency_hz=9000.0, gain_db=high_gain_db),
        Limiter(threshold_db=-2.0, release_ms=100.0)
    ])
    
    # Apply DSP to original audio at original sample rate
    processed = board(y, sr)
    
    # 7. Normalize to -14 LUFS (standard mastering loudness)
    meter = pyln.Meter(sr)
    current_lufs = meter.integrated_loudness(processed)
    gain_needed = -14.0 - current_lufs
    
    final_board = Pedalboard([
        Gain(gain_db=gain_needed),
        Limiter(threshold_db=-0.5, release_ms=100.0)
    ])
    
    final_audio = final_board(processed, sr)
    sf.write(output_path, final_audio, sr)
    
    return {"ratios": ratios.tolist()}


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3:
        input_file = sys.argv[1]
        output_file = sys.argv[2]
        run_production_master(input_file, output_file)
    else:
        print("Usage: python master_app.py <input_audio.wav> <output_audio.wav>")