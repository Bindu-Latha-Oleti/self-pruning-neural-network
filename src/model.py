"""
model.py
--------
Defines the PrunableLinear layer and the SelfPruningNet architecture.

Core Idea:
  Each weight in the network is paired with a learnable "gate_score".
  During the forward pass, gate_score is passed through a Sigmoid to produce
  a gate value in (0, 1).  The effective weight = weight * gate.
  An L1 penalty on all gates drives them toward 0, pruning weak connections.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that adds a learnable gate to every weight.

    Parameters
    ----------
    in_features  : int  – number of input features
    out_features : int  – number of output features

    Learnable tensors
    -----------------
    weight      : (out_features, in_features)  – same as nn.Linear
    bias        : (out_features,)              – same as nn.Linear
    gate_scores : (out_features, in_features)  – one scalar per weight;
                  Sigmoid(gate_scores) gives the actual gate in (0, 1).
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features

        # ── Standard weight & bias (same init as nn.Linear) ──────────────────
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        self.bias = nn.Parameter(torch.zeros(out_features))

        # ── Gate scores – initialised near 0 so sigmoid(0) ≈ 0.5 ─────────────
        # Starting at 0 means every gate begins at ~0.5 (half-open).
        # The sparsity loss will push most of them toward −∞ → sigmoid ≈ 0.
        self.gate_scores = nn.Parameter(
            torch.zeros(out_features, in_features)
        )

        # Kaiming uniform init for weights (same as PyTorch default)
        nn.init.kaiming_uniform_(self.weight, a=0.01)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass:
          1. gates = sigmoid(gate_scores)          → values in (0, 1)
          2. pruned_weights = weight * gates        → element-wise
          3. output = x @ pruned_weights.T + bias   → standard linear op
        """
        # Step 1 – convert raw scores to probabilities in (0, 1)
        gates = torch.sigmoid(self.gate_scores)           # (out, in)

        # Step 2 – mask the weights; gate≈0 ⟹ weight effectively removed
        pruned_weights = self.weight * gates              # (out, in)

        # Step 3 – standard affine transform; gradients flow through both
        #          `pruned_weights` branches (weight AND gate_scores)
        return F.linear(x, pruned_weights, self.bias)

    # ------------------------------------------------------------------
    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (detached from graph)."""
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores)

    # ------------------------------------------------------------------
    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of all gate values for this layer (used in total loss)."""
        gates = torch.sigmoid(self.gate_scores)
        return gates.sum()                               # L1 on positives = sum

    # ------------------------------------------------------------------
    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}"


# ══════════════════════════════════════════════════════════════════════════════
class SelfPruningNet(nn.Module):
    """
    Simple feed-forward network for CIFAR-10 using PrunableLinear layers.

    Architecture
    ------------
    Input  : 32 × 32 × 3 = 3072 features (flattened)
    Layer 1: PrunableLinear(3072 → 512) + ReLU
    Layer 2: PrunableLinear(512  → 256) + ReLU
    Layer 3: PrunableLinear(256  → 10)  (logits, no activation)

    Total weights subject to pruning: 3072×512 + 512×256 + 256×10 = 1,704,960
    """

    def __init__(self):
        super().__init__()

        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512,  256)
        self.fc3 = PrunableLinear(256,  10)

        self.relu = nn.ReLU()

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)      # flatten (B, 3, 32, 32) → (B, 3072)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)                # raw logits
        return x

    # ------------------------------------------------------------------
    def compute_sparsity_loss(self) -> torch.Tensor:
        """
        Aggregate L1 gate penalty across ALL prunable layers.
        This is the term multiplied by λ in the total loss.
        """
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                total = total + module.sparsity_loss()
        return total

    # ------------------------------------------------------------------
    def get_all_gates(self) -> torch.Tensor:
        """Return a flat tensor of all gate values (for analysis/plotting)."""
        gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates.append(module.get_gates().flatten())
        return torch.cat(gates)

    # ------------------------------------------------------------------
    def prunable_layers(self):
        """Iterate over PrunableLinear layers only."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module
