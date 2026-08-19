import torch
import torch.nn as nn

class GenreExpert(nn.Module):
    def __init__(self):
        super(GenreExpert, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(25, 32),
            nn.ReLU(),
            nn.Linear(32, 6) # Outputs the 6 DSP parameters
        )
    def forward(self, x):
        return self.net(x)

class MasteringBrain(nn.Module):
    def __init__(self):
        super(MasteringBrain, self).__init__()
        # 1. The 4 specialized expert networks
        self.experts = nn.ModuleList([GenreExpert() for _ in range(4)])
        
        # 2. The Gating/Routing network that decides the mix percentage
        self.gating_network = nn.Sequential(
            nn.Linear(25, 16),
            nn.ReLU(),
            nn.Linear(16, 4),
            nn.Softmax(dim=-1) # Outputs 4 weights that add up to 1.0 (100%)
        )

    def forward(self, x):
        # Calculate routing weights for the experts
        gate_weights = self.gating_network(x) # Shape: [batch, 4]
        
        # Gather predictions from all 4 experts
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1) # Shape: [batch, 4, 6]
        
        # Perform a weighted sum (blend) of the expert opinions
        gate_weights = gate_weights.unsqueeze(-1) # Shape: [batch, 4, 1]
        blended_output = torch.sum(expert_outputs * gate_weights, dim=1) # Shape: [batch, 6]
        
        return blended_output