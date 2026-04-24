"""
test_model.py
-------------
Unit tests for the PrunableLinear layer and SelfPruningNet.

Run with:  pytest tests/test_model.py -v
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch
import torch.nn as nn

from src.model import PrunableLinear, SelfPruningNet


# ══════════════════════════════════════════════════════════════════════════════
class TestPrunableLinear:

    def setup_method(self):
        """Fresh layer before every test."""
        self.layer = PrunableLinear(in_features=8, out_features=4)

    # ── Shape checks ──────────────────────────────────────────────────────────
    def test_weight_shape(self):
        assert self.layer.weight.shape == (4, 8)

    def test_bias_shape(self):
        assert self.layer.bias.shape == (4,)

    def test_gate_scores_shape(self):
        """gate_scores must have the same shape as weight."""
        assert self.layer.gate_scores.shape == self.layer.weight.shape

    # ── Parameter registration ────────────────────────────────────────────────
    def test_gate_scores_is_parameter(self):
        """gate_scores must be a learnable nn.Parameter."""
        param_names = [n for n, _ in self.layer.named_parameters()]
        assert "gate_scores" in param_names

    def test_three_parameters_registered(self):
        params = list(self.layer.parameters())
        assert len(params) == 3, "Expected weight, bias, and gate_scores"

    # ── Forward pass output ───────────────────────────────────────────────────
    def test_forward_output_shape(self):
        x   = torch.randn(16, 8)
        out = self.layer(x)
        assert out.shape == (16, 4)

    def test_forward_batch_size_1(self):
        x   = torch.randn(1, 8)
        out = self.layer(x)
        assert out.shape == (1, 4)

    # ── Gate value range ──────────────────────────────────────────────────────
    def test_gates_in_zero_one(self):
        """After sigmoid, gates must be strictly in (0, 1)."""
        gates = self.layer.get_gates()
        assert gates.min().item() > 0.0
        assert gates.max().item() < 1.0

    # ── Gradient flow ─────────────────────────────────────────────────────────
    def test_gradients_flow_through_weight(self):
        x   = torch.randn(4, 8)
        out = self.layer(x).sum()
        out.backward()
        assert self.layer.weight.grad is not None
        assert self.layer.weight.grad.abs().sum().item() > 0

    def test_gradients_flow_through_gate_scores(self):
        """This is the critical test: gate_scores must receive gradients."""
        x   = torch.randn(4, 8)
        out = self.layer(x).sum()
        out.backward()
        assert self.layer.gate_scores.grad is not None
        assert self.layer.gate_scores.grad.abs().sum().item() > 0

    def test_gradients_flow_through_bias(self):
        x   = torch.randn(4, 8)
        out = self.layer(x).sum()
        out.backward()
        assert self.layer.bias.grad is not None

    # ── Zero-gate behaviour ───────────────────────────────────────────────────
    def test_zero_gate_scores_gives_half_gates(self):
        """
        Initialised gate_scores=0  ⟹  sigmoid(0)=0.5
        So all gates should start at 0.5.
        """
        layer = PrunableLinear(4, 4)
        # gate_scores are zero-initialised
        gates = layer.get_gates()
        assert torch.allclose(gates, torch.full_like(gates, 0.5), atol=1e-6)

    def test_very_negative_gate_scores_prune_weights(self):
        """Very negative gate_scores should make gates ≈ 0 (pruned)."""
        self.layer.gate_scores.data.fill_(-100.0)
        x   = torch.randn(4, 8)
        out = self.layer(x)
        # With gates ≈ 0, output ≈ bias only
        expected = self.layer.bias.unsqueeze(0).expand(4, -1)
        assert torch.allclose(out, expected, atol=1e-4)

    # ── Sparsity loss ─────────────────────────────────────────────────────────
    def test_sparsity_loss_is_positive(self):
        loss = self.layer.sparsity_loss()
        assert loss.item() > 0

    def test_sparsity_loss_differentiable(self):
        loss = self.layer.sparsity_loss()
        loss.backward()
        assert self.layer.gate_scores.grad is not None


# ══════════════════════════════════════════════════════════════════════════════
class TestSelfPruningNet:

    def setup_method(self):
        self.model = SelfPruningNet()

    def test_forward_output_shape(self):
        x   = torch.randn(8, 3, 32, 32)
        out = self.model(x)
        assert out.shape == (8, 10), "Expected 10-class logits"

    def test_compute_sparsity_loss_scalar(self):
        loss = self.model.compute_sparsity_loss()
        assert loss.ndim == 0, "Sparsity loss should be a scalar"
        assert loss.item() > 0

    def test_get_all_gates_length(self):
        gates = self.model.get_all_gates()
        # 3072*512 + 512*256 + 256*10 = 1,704,960
        expected_size = 3072 * 512 + 512 * 256 + 256 * 10
        assert gates.numel() == expected_size

    def test_three_prunable_layers(self):
        layers = list(self.model.prunable_layers())
        assert len(layers) == 3

    def test_full_backward_pass(self):
        """End-to-end gradient flow through classification + sparsity loss."""
        x      = torch.randn(4, 3, 32, 32)
        labels = torch.randint(0, 10, (4,))
        ce     = nn.CrossEntropyLoss()(self.model(x), labels)
        sp     = self.model.compute_sparsity_loss()
        loss   = ce + 0.001 * sp
        loss.backward()

        for name, param in self.model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
