"""
evaluate.py
-----------
Evaluation utilities and Matplotlib visualisation functions.

Generates:
  • outputs/plots/gate_histograms.png  – gate value distributions per λ
  • outputs/plots/loss_curves.png      – training loss curves per λ
"""

import os
from pathlib import Path
from typing import List, Dict

import matplotlib
matplotlib.use("Agg")          # headless rendering (no display needed)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


PLOT_DIR = Path("outputs/plots")


# ══════════════════════════════════════════════════════════════════════════════
def plot_gate_histograms(experiment_results: List[Dict], save_path: str = None) -> None:
    """
    Plot the distribution of final gate values for each λ experiment.

    A well-pruned model shows:
      • A tall spike near 0  (dead connections – pruned)
      • A smaller cluster near 0.5–1.0  (live connections – kept)

    Parameters
    ----------
    experiment_results : list of dicts returned by train_model()
    save_path          : file path to save the figure; auto-derived if None
    """
    n = len(experiment_results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), sharey=False)

    if n == 1:
        axes = [axes]   # make iterable

    colors = ["#4C72B0", "#DD8452", "#55A868"]   # blue, orange, green

    for ax, result, color in zip(axes, experiment_results, colors):
        gates = result["gate_values"]
        lam   = result["lam"]
        acc   = result["test_accuracy"]
        spar  = result["sparsity"]

        # ── Histogram ────────────────────────────────────────────────────────
        ax.hist(
            gates,
            bins=60,
            range=(0, 1),
            color=color,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.3,
        )

        # Vertical line at the pruning threshold
        ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.2,
                   label="Prune threshold (0.01)")

        ax.set_title(
            f"λ = {lam}\n"
            f"Accuracy: {acc:.1f}%   Sparsity: {spar:.1f}%",
            fontsize=12, fontweight="bold",
        )
        ax.set_xlabel("Gate Value", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

        # Annotate fraction pruned
        frac_dead = np.mean(gates < 0.01) * 100
        ax.text(
            0.65, 0.90,
            f"{frac_dead:.1f}% gates < 0.01",
            transform=ax.transAxes,
            fontsize=9, color="darkred",
            bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", alpha=0.8),
        )

    plt.suptitle(
        "Gate Value Distributions – Self-Pruning Neural Network",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    if save_path is None:
        PLOT_DIR.mkdir(parents=True, exist_ok=True)
        save_path = str(PLOT_DIR / "gate_histograms.png")

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] Gate histogram saved → {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
def plot_loss_curves(experiment_results: List[Dict], save_path: str = None) -> None:
    """
    Plot training loss curves (total loss and test accuracy over epochs).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    for result, color in zip(experiment_results, colors):
        lam     = result["lam"]
        history = result["history"]
        epochs  = [h["epoch"]      for h in history]
        total   = [h["total_loss"] for h in history]
        acc     = [h["test_acc"]   for h in history]

        ax1.plot(epochs, total, color=color, linewidth=2, label=f"λ={lam}")
        ax2.plot(epochs, acc,   color=color, linewidth=2, label=f"λ={lam}")

    ax1.set_title("Total Training Loss vs Epoch", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Total Loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.set_title("Test Accuracy vs Epoch", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()

    if save_path is None:
        PLOT_DIR.mkdir(parents=True, exist_ok=True)
        save_path = str(PLOT_DIR / "loss_curves.png")

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] Loss curves saved → {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
def print_results_table(experiment_results: List[Dict]) -> None:
    """Pretty-print a summary table to stdout."""
    header = f"{'Lambda':>10} | {'Test Accuracy':>14} | {'Sparsity (%)':>13}"
    sep    = "─" * len(header)
    print(f"\n{sep}")
    print(header)
    print(sep)
    for r in experiment_results:
        print(
            f"{r['lam']:>10} | "
            f"{r['test_accuracy']:>13.2f}% | "
            f"{r['sparsity']:>12.2f}%"
        )
    print(sep)
