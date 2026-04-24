"""
train.py
--------
Training loop for the Self-Pruning Neural Network.

Total Loss = CrossEntropyLoss + λ * SparsityLoss
                                 ↑
                      sum of all sigmoid(gate_scores)

The Adam optimiser simultaneously minimises classification error
AND the total number of active gates.
"""

import time
from typing import Dict, List

import torch
import torch.nn as nn

from src.model import SelfPruningNet
from src.utils import compute_accuracy, compute_sparsity


# ══════════════════════════════════════════════════════════════════════════════
def train_one_epoch(
    model: SelfPruningNet,
    train_loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    lam: float,
    device: torch.device,
) -> Dict[str, float]:
    """
    Run one epoch of training.

    Returns a dict with average 'cls_loss', 'sparse_loss', and 'total_loss'.
    """
    model.train()
    total_cls = total_sparse = total_loss_sum = 0.0
    n_batches = len(train_loader)

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        # ── Forward pass ─────────────────────────────────────────────────────
        logits = model(images)

        # Classification loss (standard cross-entropy over 10 CIFAR classes)
        cls_loss = criterion(logits, labels)

        # Sparsity loss: L1 norm of ALL gate values across ALL prunable layers
        # This penalises the network for keeping gates open (near 1).
        # The gradient pushes gate_scores toward −∞  ⟹  sigmoid → 0.
        sparse_loss = model.compute_sparsity_loss()

        # Combined objective
        loss = cls_loss + lam * sparse_loss

        # ── Backward pass & parameter update ─────────────────────────────────
        optimizer.zero_grad()
        loss.backward()          # gradients flow through BOTH weight & gate_scores
        optimizer.step()

        total_cls        += cls_loss.item()
        total_sparse     += sparse_loss.item()
        total_loss_sum   += loss.item()

    return {
        "cls_loss":    total_cls    / n_batches,
        "sparse_loss": total_sparse / n_batches,
        "total_loss":  total_loss_sum / n_batches,
    }


# ══════════════════════════════════════════════════════════════════════════════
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
    Full training run for a given λ value.

    Returns
    -------
    dict with keys:
        lam          – lambda used
        history      – list of per-epoch metric dicts
        test_accuracy – final test accuracy (%)
        sparsity      – final sparsity level (%)
        gate_values   – numpy array of all final gate values
        model         – trained SelfPruningNet instance
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Model, optimiser, loss ────────────────────────────────────────────────
    model     = SelfPruningNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # Learning rate scheduler: reduce LR by 0.5 at epochs 8 and 12
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[8, 12], gamma=0.5
    )

    history: List[Dict] = []

    if verbose:
        print(f"\n{'─'*60}")
        print(f"  Training with λ = {lam}")
        print(f"{'─'*60}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        epoch_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, lam, device
        )

        # Evaluate on test set every epoch (cheap for our small model)
        test_acc  = compute_accuracy(model, test_loader, device)
        sparsity  = compute_sparsity(model)

        epoch_metrics.update({
            "epoch":     epoch,
            "test_acc":  test_acc,
            "sparsity":  sparsity,
            "elapsed_s": round(time.time() - t0, 1),
        })
        history.append(epoch_metrics)

        scheduler.step()

        if verbose:
            print(
                f"  Epoch {epoch:02d}/{epochs} | "
                f"Total={epoch_metrics['total_loss']:.4f}  "
                f"CE={epoch_metrics['cls_loss']:.4f}  "
                f"Sparse={epoch_metrics['sparse_loss']:.1f}  | "
                f"Acc={test_acc:.2f}%  Sparse={sparsity:.1f}%  "
                f"({epoch_metrics['elapsed_s']}s)"
            )

    # ── Final evaluation ──────────────────────────────────────────────────────
    final_acc      = compute_accuracy(model, test_loader, device)
    final_sparsity = compute_sparsity(model)
    gate_values    = model.get_all_gates().cpu().numpy()

    if verbose:
        print(f"\n  ✓  Final Test Accuracy : {final_acc:.2f}%")
        print(f"  ✓  Sparsity Level      : {final_sparsity:.2f}%")

    return {
        "lam":           lam,
        "history":       history,
        "test_accuracy": round(final_acc, 2),
        "sparsity":      round(final_sparsity, 2),
        "gate_values":   gate_values,
        "model":         model,
    }
