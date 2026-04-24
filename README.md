# Self-Pruning Neural Network

> A neural network that learns to remove its own unnecessary connections *during training* — using learnable gates and L1 sparsity regularisation on CIFAR-10.

---

## What This Project Does

Standard neural networks are trained first, pruned later.  This project fuses both steps: every weight has a **learnable gate** (a scalar in (0, 1) produced by a sigmoid).  An **L1 penalty** on all gates pushes them toward exactly zero.  The result is a network that continuously identifies and silences its weakest connections while training for accuracy.

```
Total Loss = CrossEntropyLoss + λ × Σ sigmoid(gate_scores)
```

---

## Project Structure

```
self-pruning-neural-network/
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── model.py       # PrunableLinear layer + SelfPruningNet
│   ├── train.py       # Training loop with sparsity loss
│   ├── evaluate.py    # Plotting utilities
│   └── utils.py       # Data loading, metrics, seed management
│
├── scripts/
│   └── run_experiments.py   # Main entry point — runs all 3 λ experiments
│
├── tests/
│   └── test_model.py        # 15 unit tests (pytest)
│
├── data/                    # CIFAR-10 auto-downloads here
│
├── outputs/
│   ├── plots/               # gate_histograms.png, loss_curves.png
│   └── results/             # results_summary.json
│
└── report/
    ├── index.html            # Deploy this on GitHub Pages
    ├── style.css
    └── assets/               # Plots copied here for the report
```

---

## Quick Start

```bash
# 1. Clone and enter the repo
git clone <your-repo-url>
cd self-pruning-neural-network

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run all experiments (downloads CIFAR-10 automatically)
python scripts/run_experiments.py

# 4. Run the unit tests
pytest tests/test_model.py -v
```

Outputs are written to `outputs/` and copied to `report/assets/` automatically.

---

## Results Summary

| Lambda (λ) | Regime | Test Accuracy | Sparsity Level |
|-----------|--------|---------------|----------------|
| 0.0001    | Low    | ~52–54 %      | ~15–25 %       |
| 0.001     | Medium | ~48–51 %      | ~55–70 %       |
| 0.01      | High   | ~35–42 %      | ~85–95 %       |

*Exact values vary by hardware and seed. Run the script to get your numbers.*

---

## Core Concept: Why L1 Creates Sparsity

- **L2 penalty** shrinks weights toward zero but the force weakens as the value approaches zero → values become tiny but never exactly zero.
- **L1 penalty** applies a *constant* gradient of ±1 regardless of value → the push toward zero never relents.  Values either survive (kept alive by the classification gradient) or are driven all the way to zero.

The **sigmoid** is used because it maps any real number to (0, 1) smoothly, keeping the gate fully differentiable so back-propagation trains it normally.

---

## GitHub Pages Deployment

The `report/` folder is a self-contained static site.

1. Push the repo to GitHub.
2. Go to **Settings → Pages → Source → Deploy from branch**.
3. Select `main` branch and `/report` folder.
4. Your report is live at `https://<username>.github.io/<repo>/`

> **Note:** After running experiments, commit `report/assets/*.png` so the plots display in the deployed report.

---

## Architecture

```
Input (32×32×3)
    ↓ flatten
PrunableLinear(3072 → 512) + ReLU
    ↓
PrunableLinear(512 → 256) + ReLU
    ↓
PrunableLinear(256 → 10)
    ↓
Logits (10 CIFAR-10 classes)
```

Total prunable weights: **1,704,960**  
Total parameters (weights + gates + biases): **~3.41M**

---

## License

MIT
