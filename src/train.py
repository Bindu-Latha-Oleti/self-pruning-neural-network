"""
train.py
--------
Training loop for the Self-Pruning Neural Network.

Total Loss = CrossEntropyLoss + λ * sparsity_loss
                                      ↑
                           MEAN gate value ∈ (0,1)  ← v2 fix
                           (was raw SUM → λ had no effect)

λ controls the sparsity-accuracy trade-off:
  λ = 0.0001 → mild pruning pressure
  λ = 0.001  → balanced compression / accuracy
  λ = 0.01   → aggressive pruning
"""

import time
from typing import Dict, List

import torch
import torch.nn as nn

from src.model import SelfPruningNet
from src.utils import compute_accuracy, compute_sparsity


# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(
    model: SelfPruningNet,
    train_loader,
    optimizer,
    criterion: nn.Module,
    lam: float,
    device: torch.device,
) -> Dict[str, float]:
    """One full pass over the training data. Returns average losses."""
    model.train()
    total_cls = total_sparse = total_loss_sum = 0.0
    n_batches = len(train_loader)

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        # ── Forward ──────────────────────────────────────────────────
        logits    = model(images)
        cls_loss  = criterion(logits, labels)

        # sparsity_loss() returns a MEAN in (0,1) — λ scales it directly
        sparse_loss = model.compute_sparsity_loss()
        loss        = cls_loss + lam * sparse_loss

        # ── Backward ─────────────────────────────────────────────────
        optimizer.zero_grad()
        loss.backward()        # grads flow into weight AND gate_scores
        optimizer.step()

        total_cls      += cls_loss.item()
        total_sparse   += sparse_loss.item()
        total_loss_sum += loss.item()

    return {
        "cls_loss":    total_cls    / n_batches,
        "sparse_loss": total_sparse / n_batches,
        "total_loss":  total_loss_sum / n_batches,
    }


# ─────────────────────────────────────────────────────────────────────────────
def train_model(
    lam: float,
    train_loader,
    test_loader,
    epochs: int = 15,
    lr: float = 1e-3,
    device: torch.device = None,
    verbose: bool = True,
) -> Dict:
    """
    Full training run for one λ value.

    Returns dict with:
        lam, history, test_accuracy, sparsity, gate_values, model
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SelfPruningNet().to(device)

    # Two-group optimiser:
    #   weights     → lr=1e-3, small L2 regularisation
    #   gate_scores → lr=0.1 (100× higher), NO weight decay
    #
    # WHY 100×?
    #   Gates start at sigmoid(2.0) ≈ 0.88 and must reach < 0.01.
    #   The sparsity gradient per gate ≈ λ × sigmoid_derivative ≈ tiny.
    #   A 100× gate LR means gate_scores drop ~0.1 per step instead of
    #   0.001, so they cross the threshold within 15 epochs.
    gate_params   = [p for n, p in model.named_parameters() if 'gate' in n]
    weight_params = [p for n, p in model.named_parameters() if 'gate' not in n]
    optimizer = torch.optim.Adam([
        {'params': weight_params, 'lr': lr,    'weight_decay': 1e-4},
        {'params': gate_params,   'lr': 0.1,   'weight_decay': 0.0},
    ])
    criterion = nn.CrossEntropyLoss()

    # LR schedule: halve at epochs 8 and 12
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[8, 12], gamma=0.5
    )

    history: List[Dict] = []

    if verbose:
        print(f"\n{'─'*60}")
        print(f"  Training  λ = {lam}  (gate init=2.0, mean-normalised loss)")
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
                f"  Ep {epoch:02d}/{epochs} | "
                f"Total={metrics['total_loss']:.4f}  "
                f"CE={metrics['cls_loss']:.4f}  "
                f"Sparse={metrics['sparse_loss']:.4f} | "
                f"Acc={test_acc:.1f}%  Sparsity={sparsity:.1f}%  "
                f"({metrics['elapsed_s']}s)"
            )

    # ── Final evaluation ──────────────────────────────────────────────
    final_acc      = compute_accuracy(model, test_loader, device)
    final_sparsity = compute_sparsity(model)
    gate_values    = model.get_all_gates().cpu().numpy()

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