"""
run_experiments.py
------------------
Entry point. Trains for three λ values and produces:
  1. assets/gate_histograms.png
  2. assets/loss_curves.png
  3. Printed results table

Usage:
    python scripts/run_experiments.py
"""

import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.train import train_model
from src.utils import (
    set_seed,
    get_device,
    get_cifar10_loaders,
    plot_gate_histograms,
    plot_loss_curves,
    print_results_table,
    save_results,
)

# ── Configuration ─────────────────────────────────────────────────────────────
# SparsityLoss = SUM of all gates ≈ 850,000 at start (1.7M gates × 0.5).
# λ must be scaled accordingly:
#   λ=1e-6 → sparsity contribution ≈ 0.85  → low pressure  → ~5–15% pruned
#   λ=1e-5 → sparsity contribution ≈ 8.5   → medium         → ~35–55% pruned
#   λ=1e-4 → sparsity contribution ≈ 85    → high pressure  → ~75–90% pruned
LAMBDA_VALUES = [1e-6, 1e-5, 1e-4]
EPOCHS        = 15
BATCH_SIZE    = 128
LR            = 1e-3
DATA_DIR      = os.path.join(ROOT, "data")
ASSETS_DIR    = os.path.join(ROOT, "assets")
RESULTS_DIR   = os.path.join(ROOT, ".dist")

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    set_seed(42)
    device = get_device()

    print("\n" + "═"*60)
    print("  SELF-PRUNING NEURAL NETWORK – EXPERIMENT RUNNER")
    print("═"*60)

    print("\n[main] Loading CIFAR-10 …")
    train_loader, test_loader = get_cifar10_loaders(
        data_dir=DATA_DIR, batch_size=BATCH_SIZE
    )
    print(f"[main] Train batches: {len(train_loader)} | Test batches: {len(test_loader)}")

    experiment_results = []

    for lam in LAMBDA_VALUES:
        print(f"\n{'─'*60}")
        print(f"  Training with λ = {lam}")
        print(f"{'─'*60}")

        set_seed(42)   # same seed per run for fair comparison

        result = train_model(
            lam=lam,
            train_loader=train_loader,
            test_loader=test_loader,
            epochs=EPOCHS,
            lr=LR,
            device=device,
            verbose=True,
        )
        experiment_results.append(result)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  RESULTS SUMMARY")
    print_results_table(experiment_results)

    # ── Plots ─────────────────────────────────────────────────────────────────
    os.makedirs(ASSETS_DIR,  exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n[main] Generating plots …")
    plot_gate_histograms(
        experiment_results,
        save_path=os.path.join(ASSETS_DIR, "gate_histograms.png"),
    )
    plot_loss_curves(
        experiment_results,
        save_path=os.path.join(ASSETS_DIR, "loss_curves.png"),
    )

    # ── Save JSON ─────────────────────────────────────────────────────────────
    summary = []
    for r in experiment_results:
        counts, edges = np.histogram(r["gate_values"], bins=60, range=(0, 1))
        summary.append({
            "lam":           r["lam"],
            "test_accuracy": r["test_accuracy"],
            "sparsity":      r["sparsity"],
            "history":       r["history"],
            "gate_histogram": {
                "counts":    counts.tolist(),
                "bin_edges": edges.tolist(),
            },
        })
    save_results(
        {"experiments": summary},
        os.path.join(RESULTS_DIR, "results_summary.json"),
    )

    print("\n[main] Done! ✓")
    print("  • assets/gate_histograms.png")
    print("  • assets/loss_curves.png")
    print("  • .dist/results_summary.json\n")


if __name__ == "__main__":
    main()