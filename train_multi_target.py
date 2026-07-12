import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from model import MasteringBrain
import joblib

X_raw = np.load("X_dataset.npy")
Y_raw = np.load("Y_dataset.npy")

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X_raw)
joblib.dump(scaler, "feature_scaler.pkl")

X_in = torch.tensor(X_scaled, dtype=torch.float32)
Y_target = torch.tensor(Y_raw, dtype=torch.float32)

model = MasteringBrain()
optimizer = optim.Adam(model.parameters(), lr=0.003)
criterion = nn.MSELoss()

print(f"Training Mixture-of-Experts (MoE) Architecture on {X_in.shape[0]} tracks...")

for epoch in range(2500):
    model.train()
    optimizer.zero_grad()
    
    raw_predictions = model(X_in)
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
    
    loss = criterion(freq_simulated - sim_mean, Y_target - tar_mean)
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 500 == 0:
        print(f"  Epoch [{epoch+1}/2500] -> MoE Alignment Loss: {loss.item():.6f}")

torch.save(model.state_dict(), "mastering_brain.pth")
print("✔ Mixture-of-Experts engine deployed successfully!")