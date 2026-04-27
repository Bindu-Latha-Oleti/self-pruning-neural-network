"""
utils.py
--------
Data loading, metrics, plots, results table.
Threshold = 1e-2 exactly as specified in the question.
"""

import json
import os
import random
from pathlib import Path
from typing import Tuple, List, Dict

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[utils] Using device: {device}")
    return device


def get_cifar10_loaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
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

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers, pin_memory=pin)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size,
                              shuffle=False, num_workers=num_workers, pin_memory=pin)
    return train_loader, test_loader


def compute_accuracy(model, data_loader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            preds   = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    return 100.0 * correct / total


def compute_sparsity(model, threshold: float = 1e-2) -> float:
    """
    % of gates below 1e-2 — exactly as specified in the question:
    'the percentage of weights whose corresponding gate value is
     below a small threshold (e.g., 1e-2)'
    """
    from src.model import PrunableLinear
    total = pruned = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates  = module.get_gate_values()
            total  += gates.size
            pruned += int((gates < threshold).sum())
    return 100.0 * pruned / total if total > 0 else 0.0


_PALETTE = {0.0001: "#2196F3", 0.001: "#FF9800", 0.01: "#E91E63"}


def plot_gate_histograms(
    experiment_results: List[Dict],
    save_path: str = "assets/gate_histograms.png",
) -> None:
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    n = len(experiment_results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    colors = ["#2196F3", "#FF9800", "#E91E63"]

    for ax, result, color in zip(axes, experiment_results, colors):
        gates = result["gate_values"]
        lam   = result["lam"]
        acc   = result["test_accuracy"]
        spar  = result["sparsity"]

        ax.hist(gates, bins=60, range=(0, 1),
                color=color, alpha=0.85, edgecolor="white", linewidth=0.3)
        ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.2,
                   label="Prune threshold (0.01)")

        ax.set_title(f"λ = {lam}\nAccuracy: {acc:.1f}%   Sparsity: {spar:.1f}%",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Gate Value", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

        frac = np.mean(gates < 0.01) * 100
        ax.text(0.65, 0.90, f"{frac:.1f}% gates < 0.01",
                transform=ax.transAxes, fontsize=9, color="darkred",
                bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", alpha=0.8))

    plt.suptitle("Gate Value Distributions – Self-Pruning Neural Network",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] Gate histogram saved → {save_path}")


def plot_loss_curves(
    experiment_results: List[Dict],
    save_path: str = "assets/loss_curves.png",
) -> None:
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["#2196F3", "#FF9800", "#E91E63"]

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
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] Loss curves saved → {save_path}")


def print_results_table(experiment_results: List[Dict]) -> None:
    header = f"{'Lambda':>10} | {'Test Accuracy':>14} | {'Sparsity (%)':>13}"
    sep    = "─" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for r in experiment_results:
        print(f"{r['lam']:>10} | {r['test_accuracy']:>13.2f}% | {r['sparsity']:>12.2f}%")
    print(sep)


def save_results(results: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[utils] Results saved → {path}")


def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)