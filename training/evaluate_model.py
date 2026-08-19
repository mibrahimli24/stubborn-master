import json
from pathlib import Path

import joblib
import numpy as np
import torch

from backend.model import MasteringBrain


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FAMILY_TO_EXPERT = {"hiphop": 0, "soul": 0, "edm": 1, "ambient": 1, "lofi": 1, "acoustic": 2, "indie": 2, "metal": 3}


def evaluate():
    inputs = torch.tensor(joblib.load(PROJECT_ROOT / "feature_scaler.pkl").transform(np.load(PROJECT_ROOT / "X_dataset.npy")), dtype=torch.float32)
    targets = torch.tensor(np.load(PROJECT_ROOT / "Y_dataset.npy"), dtype=torch.float32)
    families = json.loads((PROJECT_ROOT / "training_families.json").read_text(encoding="utf-8"))["families"]
    labels = torch.tensor([FAMILY_TO_EXPERT.get(family, 2) for family in families])
    model = MasteringBrain()
    model.load_state_dict(torch.load(PROJECT_ROOT / "mastering_brain.pth", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        routing = model.gating_network(inputs)
        predictions = torch.tanh(model(inputs))
        routing_accuracy = float((routing.argmax(dim=1) == labels).float().mean())
        curve_spread = float(torch.mean(torch.abs(predictions[:, :3])).item())
    report = {"tracks_audited": len(families), "routing_accuracy": routing_accuracy, "mean_parameter_magnitude": curve_spread}
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    evaluate()