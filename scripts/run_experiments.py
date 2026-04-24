"""
run_experiments.py
------------------
Main entry point.  Trains the self-pruning network for three λ values,
prints a results table, generates all plots, and saves a JSON summary.

Usage
-----
    python scripts/run_experiments.py

Outputs
-------
    outputs/plots/gate_histograms.png
    outputs/plots/loss_curves.png
    outputs/results/results_summary.json
"""

import sys
import os

# Allow imports from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.model  import SelfPruningNet
from src.train  import train_model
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
LAMBDA_VALUES = [0.0001, 0.001, 0.01]   # low / medium / high sparsity
EPOCHS        = 15
BATCH_SIZE    = 128
LEARNING_RATE = 1e-3
SEED          = 42
DATA_DIR      = "./data"


# ═════════════════════════════════════════════════════════════════════════════
def main():
    # ── Setup ─────────────────────────────────────────────────────────────────
    set_seed(SEED)
    device = get_device()

    print("\n" + "═"*60)
    print("  SELF-PRUNING NEURAL NETWORK – EXPERIMENT RUNNER")
    print("═"*60)

    # ── Load data once; reuse across all experiments ───────────────────────
    print("\n[main] Loading CIFAR-10 …")
    train_loader, test_loader = get_cifar10_loaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
    )
    print(f"[main] Train batches: {len(train_loader)}  |  Test batches: {len(test_loader)}")

    # ── Run experiments ────────────────────────────────────────────────────
    experiment_results = []

    for lam in LAMBDA_VALUES:
        set_seed(SEED)   # same init for fair comparison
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

    # ── Print summary table ────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  RESULTS SUMMARY")
    print_results_table(experiment_results)

    # ── Generate plots ─────────────────────────────────────────────────────
    print("\n[main] Generating plots …")
    os.makedirs("outputs/plots", exist_ok=True)
    os.makedirs("report/assets", exist_ok=True)

    plot_gate_histograms(
        experiment_results,
        save_path="outputs/plots/gate_histograms.png",
    )
    plot_loss_curves(
        experiment_results,
        save_path="outputs/plots/loss_curves.png",
    )

    # Copy plots to report assets folder as well
    import shutil
    for fname in ["gate_histograms.png", "loss_curves.png"]:
        shutil.copy(f"outputs/plots/{fname}", f"report/assets/{fname}")

    # ── Save JSON results (serialise numpy arrays) ─────────────────────────
    summary = []
    for r in experiment_results:
        summary.append({
            "lam":           r["lam"],
            "test_accuracy": r["test_accuracy"],
            "sparsity":      r["sparsity"],
            "history":       r["history"],
            # store gate histogram bins for potential later use
            "gate_histogram": {
                "counts":    np.histogram(r["gate_values"], bins=60, range=(0,1))[0].tolist(),
                "bin_edges": np.histogram(r["gate_values"], bins=60, range=(0,1))[1].tolist(),
            }
        })

    save_results({"experiments": summary}, "outputs/results/results_summary.json")

    print("\n[main] All done! ✓")
    print("  • outputs/plots/gate_histograms.png")
    print("  • outputs/plots/loss_curves.png")
    print("  • outputs/results/results_summary.json")
    print("  • Open report/index.html in a browser for the full report\n")


if __name__ == "__main__":
    main()
