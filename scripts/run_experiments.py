
"""
run_experiments.py
------------------
Main entry point. Trains the self-pruning network for three λ values,
prints a results table, generates plots, and saves a JSON summary
that can be consumed by index.html.

Usage
-----
    python scripts/run_experiments.py

Outputs
-------
    assets/gate_histograms.png
    assets/loss_curves.png
    .dist/results_summary.json
"""

import sys
import os

# Allow imports from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.model import SelfPruningNet
from src.train import train_model
from src.evaluate import (
    plot_gate_histograms,
    plot_loss_curves,
    print_results_table,
)
from src.utils import (
    set_seed,
    get_cifar10_loaders,
    get_device,
    save_results,
)

# ── Configuration ─────────────────────────────────────────────────────────────
LAMBDA_VALUES = [0.0001, 0.001, 0.01]
EPOCHS        = 15
BATCH_SIZE    = 128
LEARNING_RATE = 1e-3
SEED          = 42
DATA_DIR      = "./data"

# ── Output Paths (UPDATED) ───────────────────────────────────────────────────
PLOTS_DIR   = "assets"   # for images used by index.html
RESULTS_DIR = ".dist"    # for JSON data used by frontend


# ═════════════════════════════════════════════════════════════════════════════
def main():
    # ── Setup ────────────────────────────────────────────────────────────────
    set_seed(SEED)
    device = get_device()

    print("\n" + "═"*60)
    print("  SELF-PRUNING NEURAL NETWORK – EXPERIMENT RUNNER")
    print("═"*60)

    # ── Load data ────────────────────────────────────────────────────────────
    print("\n[main] Loading CIFAR-10 …")
    train_loader, test_loader = get_cifar10_loaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
    )
    print(f"[main] Train batches: {len(train_loader)} | Test batches: {len(test_loader)}")

    # ── Run experiments ──────────────────────────────────────────────────────
    experiment_results = []

    for lam in LAMBDA_VALUES:
        print("\n" + "─"*60)
        print(f"  Training with λ = {lam}")
        print("─"*60)

        set_seed(SEED)  # ensure fair comparison

        result = train_model(
            lam=lam,
            train_loader=train_loader,
            test_loader=test_loader,
            epochs=EPOCHS,
            lr=LEARNING_RATE,
            device=device,
            verbose=True,
        )

        experiment_results.append(result)

    # ── Print summary table ──────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  RESULTS SUMMARY")
    print_results_table(experiment_results)

    # ── Create output directories ────────────────────────────────────────────
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Generate plots ───────────────────────────────────────────────────────
    print("\n[main] Generating plots …")

    plot_gate_histograms(
        experiment_results,
        save_path=os.path.join(PLOTS_DIR, "gate_histograms.png"),
    )

    plot_loss_curves(
        experiment_results,
        save_path=os.path.join(PLOTS_DIR, "loss_curves.png"),
    )

    # ── Prepare JSON summary ─────────────────────────────────────────────────
    summary = []

    for r in experiment_results:
        hist_counts, hist_bins = np.histogram(
            r["gate_values"], bins=60, range=(0, 1)
        )

        summary.append({
            "lam":           r["lam"],
            "test_accuracy": r["test_accuracy"],
            "sparsity":      r["sparsity"],
            "history":       r["history"],
            "gate_histogram": {
                "counts": hist_counts.tolist(),
                "bin_edges": hist_bins.tolist(),
            }
        })

    # ── Save JSON for frontend ───────────────────────────────────────────────
    save_results(
        {"experiments": summary},
        os.path.join(RESULTS_DIR, "results_summary.json")
    )

    # ── Done ────────────────────────────────────────────────────────────────
    print("\n[main] All done! ✓")
    print("  • assets/gate_histograms.png")
    print("  • assets/loss_curves.png")
    print("  • .dist/results_summary.json")
    print("  • Open index.html in browser (use local server)\n")


if __name__ == "__main__":
    main()

