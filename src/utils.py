"""
Utility functions for VAE training

- Checkpoint saving/loading
- Image saving (samples, reconstructions)
- Loss plotting (with beta and LR tracking)
"""

import os
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torchvision.utils import make_grid


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    history: dict,
    filepath: str,
) -> None:
    """
    Save training checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state to save
        epoch: Current epoch number
        history: Training history dictionary
        filepath: Path to save checkpoint
    """
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
    }
    torch.save(checkpoint, filepath)


def load_checkpoint(
    filepath: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[nn.Module, Optional[torch.optim.Optimizer], int, dict]:
    """
    Load training checkpoint.
    
    Args:
        filepath: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optimizer to load state into (optional)
        
    Returns:
        model: Model with loaded weights
        optimizer: Optimizer with loaded state (or None)
        epoch: Epoch number from checkpoint
        history: Training history from checkpoint
    """
    checkpoint = torch.load(filepath, map_location="cpu", weights_only=False)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    epoch = checkpoint["epoch"]
    history = checkpoint["history"]
    
    return model, optimizer, epoch, history


def save_samples(
    samples: torch.Tensor,
    filepath: str,
    nrow: int = 8,
) -> None:
    """
    Save generated samples as an image grid.
    
    Args:
        samples: Generated images (B, C, H, W) in [0, 1]
        filepath: Path to save image
        nrow: Number of images per row in grid
    """
    # Move to CPU if needed
    samples = samples.cpu()
    
    # Create grid
    grid = make_grid(samples, nrow=nrow, padding=2, normalize=False)
    
    # Convert to numpy (H, W, C)
    grid_np = grid.permute(1, 2, 0).numpy()
    
    # Handle grayscale
    if grid_np.shape[2] == 1:
        grid_np = grid_np.squeeze(-1)
    
    # Save
    plt.figure(figsize=(10, 10))
    plt.imshow(grid_np, cmap="gray" if grid_np.ndim == 2 else None)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()


def save_reconstructions(
    originals: torch.Tensor,
    reconstructions: torch.Tensor,
    filepath: str,
    nrow: int = 8,
) -> None:
    """
    Save original vs reconstructed images comparison.
    
    Args:
        originals: Original images (B, C, H, W)
        reconstructions: Reconstructed images (B, C, H, W)
        filepath: Path to save image
        nrow: Number of images per row
    """
    # Move to CPU
    originals = originals.cpu()
    reconstructions = reconstructions.cpu()
    
    # Interleave originals and reconstructions for comparison
    # [orig1, recon1, orig2, recon2, ...]
    batch_size = originals.size(0)
    combined = torch.zeros(batch_size * 2, *originals.shape[1:])
    combined[0::2] = originals
    combined[1::2] = reconstructions
    
    # Create grid (2 rows per original image pair)
    grid = make_grid(combined, nrow=nrow, padding=2, normalize=False)
    
    # Convert to numpy
    grid_np = grid.permute(1, 2, 0).numpy()
    
    # Handle grayscale
    if grid_np.shape[2] == 1:
        grid_np = grid_np.squeeze(-1)
    
    # Save
    plt.figure(figsize=(12, 6))
    plt.imshow(grid_np, cmap="gray" if grid_np.ndim == 2 else None)
    plt.title("Top: Original, Bottom: Reconstruction")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()


def plot_losses(
    history: dict,
    filepath: str,
) -> None:
    """
    Plot training and validation losses with beta and LR tracking.
    
    Args:
        history: Dictionary with loss history
        filepath: Path to save plot
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    
    # Check if we have beta and lr history (new format)
    has_beta = "beta" in history and len(history["beta"]) > 0
    has_lr = "lr" in history and len(history["lr"]) > 0
    
    # Determine number of subplots
    n_plots = 3  # Loss, Recon, KL
    if has_beta or has_lr:
        n_plots = 5  # Add Beta and LR plots
    
    fig, axes = plt.subplots(1, n_plots, figsize=(4 * n_plots, 4))
    
    # Total loss
    axes[0].plot(epochs, history["train_loss"], label="Train", color="blue")
    axes[0].plot(epochs, history["val_loss"], label="Val", color="orange")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Total Loss (ELBO)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Reconstruction loss
    axes[1].plot(epochs, history["train_recon_loss"], label="Train", color="blue")
    axes[1].plot(epochs, history["val_recon_loss"], label="Val", color="orange")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Reconstruction Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # KL loss
    axes[2].plot(epochs, history["train_kl_loss"], label="Train", color="blue")
    axes[2].plot(epochs, history["val_kl_loss"], label="Val", color="orange")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Loss")
    axes[2].set_title("KL Divergence")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    # Beta (KL Annealing)
    if has_beta:
        axes[3].plot(epochs, history["beta"], color="green", linewidth=2)
        axes[3].set_xlabel("Epoch")
        axes[3].set_ylabel("Beta")
        axes[3].set_title("Beta (KL Weight)")
        axes[3].grid(True, alpha=0.3)
        axes[3].set_ylim(0, max(history["beta"]) * 1.1 + 0.01)
    
    # Learning Rate
    if has_lr:
        axes[4].plot(epochs, history["lr"], color="red", linewidth=2)
        axes[4].set_xlabel("Epoch")
        axes[4].set_ylabel("Learning Rate")
        axes[4].set_title("Learning Rate Schedule")
        axes[4].grid(True, alpha=0.3)
        axes[4].set_yscale("log")
    
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    
    # For deterministic behavior (may slow down training)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
