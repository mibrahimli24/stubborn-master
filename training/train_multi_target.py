import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from backend.model import MasteringBrain
import joblib
import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

X_raw = np.load(PROJECT_ROOT / "X_dataset.npy")
Y_raw = np.load(PROJECT_ROOT / "Y_dataset.npy")

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X_raw)
joblib.dump(scaler, PROJECT_ROOT / "feature_scaler.pkl")

X_in = torch.tensor(X_scaled, dtype=torch.float32)
Y_target = torch.tensor(Y_raw, dtype=torch.float32)
families_path = PROJECT_ROOT / "training_families.json"
if not families_path.exists():
    raise RuntimeError("training_families.json is missing; run python -m training.build_dataset --include-corpus first")
families = json.loads(families_path.read_text(encoding="utf-8"))["families"]
family_to_expert = {"hiphop": 0, "soul": 0, "edm": 1, "ambient": 1, "lofi": 1, "acoustic": 2, "indie": 2, "metal": 3}
genre_target = torch.tensor([family_to_expert.get(family, 2) for family in families], dtype=torch.long)

model = MasteringBrain()
optimizer = optim.Adam(model.parameters(), lr=0.003)
criterion = nn.MSELoss()

print(f"Training Mixture-of-Experts (MoE) Architecture on {X_in.shape[0]} tracks...")

for epoch in range(2500):
    model.train()
    optimizer.zero_grad()
    
    raw_predictions = model(X_in)
    gate_predictions = model.gating_network(X_in)
    bounded_preds = torch.tanh(raw_predictions)
    
    # Unified scaling mappings across the continuous blended space
    eq_low   = bounded_preds[:, 0].unsqueeze(1) * 6.0
    eq_mid   = bounded_preds[:, 1].unsqueeze(1) * 8.0   
    eq_high  = bounded_preds[:, 2].unsqueeze(1) * 8.0   

    simulated_output = X_in.clone()
    simulated_output[:, 0:4] += eq_low / 80.0
    simulated_output[:, 4:12] += eq_mid / 80.0
    simulated_output[:, 12:20] += eq_high / 80.0
    
    freq_simulated = simulated_output[:, 0:20]
    sim_mean = torch.mean(freq_simulated, dim=1, keepdim=True)
    tar_mean = torch.mean(Y_target, dim=1, keepdim=True)
    
    curve_loss = criterion(freq_simulated - sim_mean, Y_target - tar_mean)
    routing_loss = nn.functional.nll_loss(torch.log(gate_predictions.clamp_min(1e-8)), genre_target)
    loss = curve_loss + 0.15 * routing_loss
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 500 == 0:
        print(f"  Epoch [{epoch+1}/2500] -> MoE Alignment Loss: {loss.item():.6f}")

torch.save(model.state_dict(), PROJECT_ROOT / "mastering_brain.pth")
backup_name = f"mastering_brain_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.pth"
torch.save(model.state_dict(), PROJECT_ROOT / backup_name)
report = {
    "tracks": int(X_in.shape[0]),
    "epochs": 2500,
    "final_loss": float(loss.item()),
    "family_labels": sorted(set(families)),
    "checkpoint": backup_name,
}
(PROJECT_ROOT / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("✔ Mixture-of-Experts engine deployed successfully!")