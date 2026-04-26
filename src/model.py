"""
model.py
--------
Defines PrunableLinear and SelfPruningNet.

Gate design (final working version):
  - gate_scores init = 0.0  →  sigmoid(0) = 0.5  (half-open start)
  - Pruning threshold = 0.5 (natural decision boundary: gate_score < 0
    means the network actively chose to suppress this weight)
  - sparsity_loss = true mean across all gates (weighted by layer size)
"""

import torch
import torch.nn as nn
import numpy as np

PRUNE_THRESHOLD = 0.5   # gate < 0.5  ↔  gate_score < 0  ↔  "pruned"


class PrunableLinear(nn.Module):
    """
    nn.Linear with a learnable per-weight gate.

    Forward:
        gate        = sigmoid(gate_scores)    ∈ (0,1)
        eff_weight  = weight × gate
        output      = input @ eff_weight.T + bias

    gate < 0.5  means gate_score went negative — the network decided
    this connection hurts more than it helps and suppressed it.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Init to 0 → sigmoid(0) = 0.5 → all gates half-open at start.
        # L1 sparsity loss pushes unimportant gate_scores negative
        # → sigmoid → 0 → weight effectively removed.
        self.gate_scores = nn.Parameter(
            torch.zeros(out_features, in_features)
        )

        nn.init.kaiming_uniform_(self.weight, a=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates         = torch.sigmoid(self.gate_scores)
        pruned_weight = self.weight * gates
        return nn.functional.linear(x, pruned_weight, self.bias)

    def sparsity_loss(self) -> torch.Tensor:
        """Mean gate value for this layer ∈ (0,1)."""
        return torch.sigmoid(self.gate_scores).mean()

    def get_sparsity_percent(self, threshold: float = PRUNE_THRESHOLD) -> float:
        """% of gates below threshold."""
        gates = torch.sigmoid(self.gate_scores).detach().cpu()
        return (gates < threshold).float().mean().item() * 100.0

    def get_gate_values(self) -> np.ndarray:
        """Flat numpy array of gate values for plotting."""
        return torch.sigmoid(self.gate_scores).detach().cpu().numpy().ravel()


class SelfPruningNet(nn.Module):
    """
    3-layer feedforward network for CIFAR-10.
    Input 3072 → 512 → 256 → 10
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
        True mean gate value across ALL gates in the network,
        weighted by layer size (not a simple average of layer means).
        fc1 has 600× more gates than fc3 — it should dominate.
        """
        all_gates = torch.cat([
            torch.sigmoid(self.fc1.gate_scores).flatten(),
            torch.sigmoid(self.fc2.gate_scores).flatten(),
            torch.sigmoid(self.fc3.gate_scores).flatten(),
        ])
        return all_gates.mean()

    def total_sparsity_loss(self) -> torch.Tensor:
        return self.compute_sparsity_loss()

    def overall_sparsity(self, threshold: float = PRUNE_THRESHOLD) -> float:
        """Mean sparsity % across all layers using threshold=0.5."""
        return (
            self.fc1.get_sparsity_percent(threshold) +
            self.fc2.get_sparsity_percent(threshold) +
            self.fc3.get_sparsity_percent(threshold)
        ) / 3.0

    def get_all_gates(self) -> torch.Tensor:
        return torch.cat([
            torch.tensor(self.fc1.get_gate_values()),
            torch.tensor(self.fc2.get_gate_values()),
            torch.tensor(self.fc3.get_gate_values()),
        ])

    def all_gate_values(self) -> np.ndarray:
        return self.get_all_gates().numpy()

    def prunable_layers(self):
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                yield m