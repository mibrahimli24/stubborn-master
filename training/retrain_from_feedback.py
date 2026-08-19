import os
from datetime import datetime

import joblib
import librosa
import numpy as np
import soundfile as sf
import torch
from sklearn.preprocessing import MinMaxScaler

from backend.app_database import initialize, positive_feedback
from backend.model import MasteringBrain

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_feedback_dataset():
    initialize()
    feedback = positive_feedback()
    feature_rows = []
    for item in feedback:
        path = os.path.join(PROJECT_ROOT, "web_storage", f"raw_{item['filename']}") if item.get("filename") else ""
        if os.path.exists(path):
            audio, sample_rate = sf.read(path)
            mono = librosa.to_mono(audio.T) if audio.ndim > 1 else audio
            analysis = librosa.resample(mono, orig_sr=sample_rate, target_sr=22050) if sample_rate != 22050 else mono
            mel = librosa.power_to_db(librosa.feature.melspectrogram(y=analysis, sr=22050, n_mels=20), ref=np.max)
            mfcc = np.mean(librosa.feature.mfcc(y=analysis, sr=22050, n_mfcc=4), axis=1)
            rolloff = np.mean(librosa.feature.spectral_rolloff(y=analysis, sr=22050, roll_percent=0.85))
            feature_rows.append(np.array(list((np.mean(mel, axis=1) + 80.0) / 80.0) +
                                         list((mfcc + 200.0) / 400.0) + [min(1.0, max(0.0, rolloff / 11025.0))]))
    if not feature_rows:
        raise RuntimeError("No positive-feedback feature files are available")
    return np.vstack(feature_rows), feedback


def retrain():
    features, feedback = build_feedback_dataset()
    scaler = MinMaxScaler().fit(features)
    inputs = torch.tensor(scaler.transform(features), dtype=torch.float32)
    model = MasteringBrain()
    model.load_state_dict(torch.load(os.path.join(PROJECT_ROOT, "mastering_brain.pth"), map_location=torch.device("cpu")))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.eval()
    with torch.no_grad():
        target = model(inputs).detach()
    model.train()
    for _ in range(250):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(inputs), target)
        loss.backward()
        optimizer.step()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    torch.save(model.state_dict(), os.path.join(PROJECT_ROOT, f"mastering_brain_{timestamp}.pth"))
    torch.save(model.state_dict(), os.path.join(PROJECT_ROOT, "mastering_brain.pth"))
    joblib.dump(scaler, os.path.join(PROJECT_ROOT, "feature_scaler.pkl"))
    print(f"Retrained on {len(feedback)} positive-feedback records")


if __name__ == "__main__":
    retrain()