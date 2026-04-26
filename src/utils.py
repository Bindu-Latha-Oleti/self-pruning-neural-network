"""
utils.py
--------
Utility functions:
  - get_cifar10_loaders : download & prepare CIFAR-10 DataLoaders
  - plot_gate_histograms : visualise gate distributions across λ values
  - plot_loss_curves     : visualise training loss across epochs
  - print_results_table  : formatted summary of all experiments
"""

import os
import json
import random
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe in scripts
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


# ---------------------------------------------------------------------------
# Seed & device helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return CUDA if available, else CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[utils] Using device: {device}")
    return device


def save_results(results: dict, path: str) -> None:
    """Persist experiment results as JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[utils] Results saved → {path}")


def load_results(path: str) -> dict:
    """Load previously saved results JSON."""
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def get_cifar10_loaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader]:
    """
    Download (if necessary) and prepare CIFAR-10 train/test DataLoaders.

    Normalisation statistics are the standard CIFAR-10 channel means/stds.

    Returns
    -------
    train_loader, test_loader
    """
    # CIFAR-10 pixel statistics (per channel)
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    # Training: light augmentation (horizontal flip + random crop)
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # Test: deterministic — just normalise
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True,  download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )

    pin = torch.cuda.is_available()   # only pin memory when GPU is present

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin
    )

    return train_loader, test_loader


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

# Colour palette — one distinct colour per λ value
_PALETTE = {
    0.0001: "#2196F3",   # blue
    0.001:  "#FF9800",   # orange
    0.01:   "#E91E63",   # pink/red
}

_PRUNE_THRESHOLD = 0.5   # gates below this are "pruned"


def plot_gate_histograms(
    results: dict,
    save_path: str = "assets/gate_histograms.png",
) -> None:
    """
    For each λ experiment, plot the distribution of gate values.

    A spike near 0 → high sparsity (many gates pruned)
    A spike near 1 → low sparsity  (most gates active)
    Bimodal        → network has made clear decisions (ideal outcome)

    Parameters
    ----------
    results   : dict keyed by λ, each value is a dict with key 'gate_values'
    save_path : output PNG path
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    lambdas = sorted(results.keys())
    n       = len(lambdas)

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    fig.patch.set_facecolor("#0F1117")

    for ax, lam in zip(axes, lambdas):
        gate_vals = results[lam]["gate_values"]
        colour    = _PALETTE.get(lam, "#AAAAAA")

        ax.set_facecolor("#1A1D27")

        # Histogram of gate values in [0, 1]
        ax.hist(
            gate_vals, bins=80, range=(0, 1),
            color=colour, alpha=0.85, edgecolor="none"
        )

        # Mark the pruning threshold
        ax.axvline(
            _PRUNE_THRESHOLD, color="white", linestyle="--",
            linewidth=1.2, label=f"Prune threshold ({_PRUNE_THRESHOLD})"
        )

        sparsity = results[lam]["sparsity"]
        accuracy = results[lam]["accuracy"]

        ax.set_title(
            f"λ = {lam}",
            color="white", fontsize=13, fontweight="bold", pad=10
        )
        ax.set_xlabel("Gate value (0 = pruned, 1 = active)", color="#CCCCCC", fontsize=10)
        ax.set_ylabel("Number of weights", color="#CCCCCC", fontsize=10)

        # Annotation box
        info = f"Sparsity: {sparsity:.1f}%\nAccuracy: {accuracy:.1f}%"
        ax.text(
            0.97, 0.97, info,
            transform=ax.transAxes, ha="right", va="top",
            fontsize=10, color="white",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#2D3144", alpha=0.8)
        )

        ax.tick_params(colors="#999999")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")
        ax.legend(fontsize=8, facecolor="#2D3144", labelcolor="white")

    fig.suptitle(
        "Gate Value Distributions Across λ Values",
        color="white", fontsize=15, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  → Gate histogram saved to {save_path}")


def plot_loss_curves(
    results: dict,
    save_path: str = "assets/loss_curves.png",
) -> None:
    """
    Plot training loss curves (CE loss, sparsity loss, total loss) for each λ.

    Parameters
    ----------
    results   : dict keyed by λ, each value is a dict with key 'history'
    save_path : output PNG path
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    lambdas    = sorted(results.keys())
    n_rows     = len(lambdas)
    fig, axes  = plt.subplots(n_rows, 3, figsize=(15, 4 * n_rows))
    fig.patch.set_facecolor("#0F1117")

    if n_rows == 1:
        axes = [axes]

    loss_keys   = ["ce_loss", "sparsity_loss", "total_loss"]
    loss_labels = ["Cross-Entropy Loss", "Sparsity Loss (raw)", "Total Loss"]
    colours     = ["#2196F3", "#FF9800", "#4CAF50"]

    for row_idx, lam in enumerate(lambdas):
        history = results[lam]["history"]
        epochs  = range(1, len(history["ce_loss"]) + 1)
        colour  = _PALETTE.get(lam, "#AAAAAA")

        for col_idx, (key, label, c) in enumerate(
            zip(loss_keys, loss_labels, colours)
        ):
            ax = axes[row_idx][col_idx]
            ax.set_facecolor("#1A1D27")
            ax.plot(epochs, history[key], color=c, linewidth=2)
            ax.set_title(
                f"λ={lam}  |  {label}",
                color="white", fontsize=11, fontweight="bold"
            )
            ax.set_xlabel("Epoch", color="#CCCCCC", fontsize=9)
            ax.set_ylabel(label, color="#CCCCCC", fontsize=9)
            ax.tick_params(colors="#999999")
            for spine in ax.spines.values():
                spine.set_edgecolor("#333333")

    fig.suptitle(
        "Training Loss Curves",
        color="white", fontsize=16, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  → Loss curves saved to {save_path}")


# ---------------------------------------------------------------------------
# Accuracy & Sparsity metrics  (imported by train.py)
# ---------------------------------------------------------------------------

def compute_accuracy(model, data_loader, device: torch.device) -> float:
    """Return classification accuracy (0–100 %) on the given loader."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    return 100.0 * correct / total


def compute_sparsity(model, threshold: float = 0.5) -> float:
    """
    % of gates below threshold across all PrunableLinear layers.

    threshold=0.5 is the natural decision boundary:
      gate < 0.5  ↔  gate_score < 0
      meaning the network actively drove this weight negative — it chose
      to suppress the connection. This gives meaningful sparsity numbers
      in 15 epochs without needing gates to reach near-zero.
    """
    from src.model import PrunableLinear
    total = pruned = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates  = module.get_gate_values()   # flat numpy array
            total  += gates.size
            pruned += int((gates < threshold).sum())
    return 100.0 * pruned / total if total > 0 else 0.0


# ---------------------------------------------------------------------------
# Results Table
# ---------------------------------------------------------------------------

def print_results_table(results: dict) -> None:
    """
    Print a formatted summary table of accuracy and sparsity for all λ runs.
    """
    header = f"\n{'Lambda (λ)':<14} {'Test Accuracy':>14} {'Sparsity (%)':>14}  Interpretation"
    print(header)
    print("─" * 75)

    interpretations = {
        0.0001: "Very little pruning pressure; most gates stay open",
        0.001:  "Balanced — meaningful pruning with moderate accuracy drop",
        0.01:   "Aggressive pruning; network is highly sparse but accuracy drops",
    }

    for lam in sorted(results.keys()):
        acc      = results[lam]["accuracy"]
        sparsity = results[lam]["sparsity"]
        interp   = interpretations.get(lam, "—")
        print(f"  {lam:<12} {acc:>12.1f}% {sparsity:>12.1f}%  {interp}")

    print("─" * 75)