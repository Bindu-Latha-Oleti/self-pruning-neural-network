"""
train.py
--------
Training loop exactly matching the question specification.

Total Loss = CrossEntropyLoss + λ * SparsityLoss

Where SparsityLoss = SUM of all sigmoid(gate_scores) across all layers.

The key insight the question is testing:
  - Large λ → large sparsity penalty → optimizer drives more gates to 0
  - Small λ → small sparsity penalty → gates stay open → higher accuracy

With SUM-based sparsity loss, λ values must be very small (1e-5 to 1e-6)
to balance against the CE loss of ~2.3 over 1.7M gates.

Gate LR is set much higher than weight LR so gate_scores move fast
enough to cross the 0.01 threshold within 15 epochs.
"""

import time
from typing import Dict, List

import torch
import torch.nn as nn

from src.model import SelfPruningNet
from src.utils import compute_accuracy, compute_sparsity


def train_one_epoch(model, train_loader, optimizer, criterion, lam, device):
    model.train()
    total_cls = total_sparse = total_loss_sum = 0.0
    n_batches = len(train_loader)

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        logits      = model(images)
        cls_loss    = criterion(logits, labels)

        # SparsityLoss = SUM of all gate values (L1 norm as per question)
        sparse_loss = model.compute_sparsity_loss()

        # Total Loss = CE + λ * SparsityLoss
        loss = cls_loss + lam * sparse_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_cls      += cls_loss.item()
        total_sparse   += sparse_loss.item()
        total_loss_sum += loss.item()

    return {
        "cls_loss":    total_cls      / n_batches,
        "sparse_loss": total_sparse   / n_batches,
        "total_loss":  total_loss_sum / n_batches,
    }


def train_model(
    lam: float,
    train_loader,
    test_loader,
    epochs: int = 15,
    lr: float = 1e-3,
    device: torch.device = None,
    verbose: bool = True,
) -> Dict:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SelfPruningNet().to(device)

    # Two param groups:
    #   weights     → normal lr=1e-3
    #   gate_scores → lr=1.0 (much higher so gates actually move to 0)
    #
    # With SUM-based loss: gradient per gate = λ × sigmoid_derivative ≈ λ × 0.25
    # For λ=1e-5: gradient ≈ 2.5e-6, needs lr=1.0 to move meaningfully per step
    gate_params   = [p for n, p in model.named_parameters() if 'gate' in n]
    weight_params = [p for n, p in model.named_parameters() if 'gate' not in n]

    optimizer = torch.optim.Adam([
        {'params': weight_params, 'lr': lr,  'weight_decay': 1e-4},
        {'params': gate_params,   'lr': 1.0, 'weight_decay': 0.0},
    ])

    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[8, 12], gamma=0.5
    )
    criterion = nn.CrossEntropyLoss()
    history: List[Dict] = []

    if verbose:
        print(f"\n{'─'*60}")
        print(f"  Training  λ = {lam}")
        print(f"{'─'*60}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        metrics  = train_one_epoch(
            model, train_loader, optimizer, criterion, lam, device
        )
        test_acc = compute_accuracy(model, test_loader, device)
        sparsity = compute_sparsity(model)

        metrics.update({
            "epoch":     epoch,
            "test_acc":  test_acc,
            "sparsity":  sparsity,
            "elapsed_s": round(time.time() - t0, 1),
        })
        history.append(metrics)
        scheduler.step()

        if verbose:
            print(
                f"  Ep {epoch:>2}/{epochs} | "
                f"Total={metrics['total_loss']:.4f}  "
                f"CE={metrics['cls_loss']:.4f}  "
                f"Sparse={metrics['sparse_loss']:.1f} | "
                f"Acc={test_acc:.1f}%  Sparsity={sparsity:.1f}%  "
                f"({metrics['elapsed_s']}s)"
            )

    final_acc      = compute_accuracy(model, test_loader, device)
    final_sparsity = compute_sparsity(model)
    gate_values    = model.all_gate_values()

    if verbose:
        print(f"\n  ✓  Test Accuracy : {final_acc:.2f}%")
        print(f"  ✓  Sparsity      : {final_sparsity:.2f}%")

    return {
        "lam":           lam,
        "history":       history,
        "test_accuracy": round(final_acc, 2),
        "sparsity":      round(final_sparsity, 2),
        "gate_values":   gate_values,
        "model":         model,
    }