"""
utils.py
--------
Dataset loading helpers, metric utilities, and seed management.
"""

import json
import os
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


# ── Reproducibility ───────────────────────────────────────────────────────────
def set_seed(seed: int = 42) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── CIFAR-10 data loaders ─────────────────────────────────────────────────────
def get_cifar10_loaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    """
    Download (if needed) and return CIFAR-10 train / test DataLoaders.

    Normalisation uses the CIFAR-10 channel means and std-devs so that
    pixel values are roughly zero-centred with unit variance.
    """
    # Standard CIFAR-10 normalisation constants
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    # Training: light augmentation to improve generalisation
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # Test: deterministic preprocessing only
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

    # pin_memory speeds up CPU→GPU transfers when a GPU is available
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, test_loader


# ── Evaluation helpers ────────────────────────────────────────────────────────
def compute_accuracy(model, data_loader, device: torch.device) -> float:
    """Return classification accuracy (0–100 %) on the given loader."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    return 100.0 * correct / total


def compute_sparsity(model, threshold: float = 1e-2) -> float:
    """
    Compute the fraction (%) of weights whose gate value is below `threshold`.

    A gate < threshold is considered 'pruned' — it contributes negligibly
    to the network's output.
    """
    from src.model import PrunableLinear  # local import to avoid circular

    total = pruned = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = module.get_gates()     # detached, in (0,1)
            total  += gates.numel()
            pruned += (gates < threshold).sum().item()

    return 100.0 * pruned / total if total > 0 else 0.0


# ── I/O helpers ───────────────────────────────────────────────────────────────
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


# ── Device helper ─────────────────────────────────────────────────────────────
def get_device() -> torch.device:
    """Return CUDA if available, else CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[utils] Using device: {device}")
    return device
