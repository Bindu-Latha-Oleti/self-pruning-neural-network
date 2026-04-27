"""
model.py
--------
Implements exactly what the question specifies:
  - gate_scores init = 0.0  → sigmoid(0) = 0.5
  - sparsity_loss = SUM of all gate values (L1 norm, as stated in question)
  - pruning threshold = 1e-2 (as stated in question)
  - lambda controls trade-off

The question says:
  "SparsityLoss is the L1 norm of all gate values...
   simply the sum of all gate values across all PrunableLinear layers"
"""

import torch
import torch.nn as nn
import numpy as np

PRUNE_THRESHOLD = 1e-2


class PrunableLinear(nn.Module):
    """
    Custom linear layer with a learnable gate per weight.
    Exactly as specified in Part 1 of the question.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard weight + bias
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # gate_scores: same shape as weight, registered as parameter
        # Init to 0 → sigmoid(0) = 0.5, gates start half-open
        self.gate_scores = nn.Parameter(
            torch.zeros(out_features, in_features)
        )

        nn.init.kaiming_uniform_(self.weight, a=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: sigmoid transforms gate_scores → gates ∈ (0,1)
        gates = torch.sigmoid(self.gate_scores)

        # Step 2: element-wise multiply weight by gates
        pruned_weights = self.weight * gates

        # Step 3: standard linear operation with pruned weights
        return nn.functional.linear(x, pruned_weights, self.bias)

    def gate_sum(self) -> torch.Tensor:
        """L1 norm of gates for this layer = sum of all gate values."""
        return torch.sigmoid(self.gate_scores).sum()

    def get_sparsity_percent(self, threshold: float = PRUNE_THRESHOLD) -> float:
        gates = torch.sigmoid(self.gate_scores).detach().cpu()
        return (gates < threshold).float().mean().item() * 100.0

    def get_gate_values(self) -> np.ndarray:
        return torch.sigmoid(self.gate_scores).detach().cpu().numpy().ravel()


class SelfPruningNet(nn.Module):
    """
    3-layer feedforward network using PrunableLinear layers.
    Input: 32×32×3 = 3072 → 512 → 256 → 10
    """

    def __init__(self):
        super().__init__()
        self.fc1  = PrunableLinear(3072, 512)
        self.fc2  = PrunableLinear(512,  256)
        self.fc3  = PrunableLinear(256,   10)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)

    def compute_sparsity_loss(self) -> torch.Tensor:
        """
        SparsityLoss = sum of ALL gate values across ALL layers.
        Exactly as defined in Part 2 of the question:
        'simply the sum of all gate values across all PrunableLinear layers'
        """
        return self.fc1.gate_sum() + self.fc2.gate_sum() + self.fc3.gate_sum()

    def total_sparsity_loss(self) -> torch.Tensor:
        return self.compute_sparsity_loss()

    def overall_sparsity(self, threshold: float = PRUNE_THRESHOLD) -> float:
        s1 = self.fc1.get_sparsity_percent(threshold)
        s2 = self.fc2.get_sparsity_percent(threshold)
        s3 = self.fc3.get_sparsity_percent(threshold)
        return (s1 + s2 + s3) / 3.0

    def get_all_gates(self) -> torch.Tensor:
        return torch.cat([
            torch.tensor(self.fc1.gate_values()),
            torch.tensor(self.fc2.gate_values()),
            torch.tensor(self.fc3.gate_values()),
        ])

    def all_gate_values(self) -> np.ndarray:
        return np.concatenate([
            self.fc1.get_gate_values(),
            self.fc2.get_gate_values(),
            self.fc3.get_gate_values(),
        ])

    def prunable_layers(self):
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                yield m