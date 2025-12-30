"""
Training script for β-VAE on Fashion-MNIST

Features:
- β-VAE with configurable beta
- KL Annealing for stable training
- Learning Rate Scheduling (Cosine, Step, or Plateau)
- Increased latent dimension (128)

Usage:
    python train.py
    python train.py --config configs/config.yaml
"""

import argparse
import os

import torch
import yaml

from src.model import VAE, count_parameters
from src.dataset import get_dataloaders
from src.trainer import Trainer
from src.utils import set_seed, plot_losses


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def main(config_path: str = "configs/config.yaml"):
    """Main training function."""
    
    # Load configuration
    print(f"Loading config from: {config_path}")
    config = load_config(config_path)
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directories
    os.makedirs(config["paths"]["checkpoint_dir"], exist_ok=True)
    os.makedirs(config["paths"]["images_dir"], exist_ok=True)
    os.makedirs(config["paths"]["logs_dir"], exist_ok=True)
    
    # Load data
    print("Loading Fashion-MNIST dataset...")
    train_loader, test_loader = get_dataloaders(
        data_dir=config["paths"]["data_dir"],
        batch_size=config["training"]["batch_size"],
        num_workers=config["training"]["num_workers"],
    )
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Create model
    print("Creating VAE model...")
    model = VAE(
        latent_dim=config["model"]["latent_dim"],
        input_channels=config["model"]["input_channels"],
    )
    print(f"Model parameters: {count_parameters(model):,}")
    print(f"Latent dimension: {config['model']['latent_dim']}")
    
    # Get training config
    training_config = config["training"]
    
    # Create trainer with new parameters
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        learning_rate=training_config["learning_rate"],
        device=device,
        checkpoint_dir=config["paths"]["checkpoint_dir"],
        images_dir=config["paths"]["images_dir"],
        save_every=config["logging"]["save_every"],
        sample_every=config["logging"]["sample_every"],
        num_samples=config["logging"]["num_samples"],
        # β-VAE
        beta=training_config.get("beta", 1.0),
        # KL Annealing
        kl_annealing_config=training_config.get("kl_annealing", None),
        # LR Scheduler
        lr_scheduler_config=training_config.get("lr_scheduler", None),
        # Reconstruction loss
        recon_loss_config=training_config.get("reconstruction_loss", None),
    )
    
    # Print configuration summary
    print("=" * 60)
    print("Configuration:")
    print(f"  - Epochs: {training_config['epochs']}")
    print(f"  - Batch size: {training_config['batch_size']}")
    print(f"  - Learning rate: {training_config['learning_rate']}")
    print(f"  - Beta (β-VAE): {training_config.get('beta', 1.0)}")
    
    kl_config = training_config.get("kl_annealing", {})
    if kl_config.get("enabled", False):
        print(f"  - KL Annealing: {kl_config['schedule']} (epochs {kl_config['start_epoch']}-{kl_config['end_epoch']})")
    else:
        print("  - KL Annealing: disabled")
    
    lr_config = training_config.get("lr_scheduler", {})
    if lr_config.get("enabled", False):
        print(f"  - LR Scheduler: {lr_config['type']}")
    else:
        print("  - LR Scheduler: disabled")
    
    recon_config = training_config.get("reconstruction_loss", {})
    recon_type = recon_config.get("type", "gaussian")
    print(f"  - Reconstruction loss: {recon_type}")
    if recon_type == "gaussian":
        print(f"    - Gaussian log_var: {recon_config.get('gaussian_log_var', -1.0)}")
    
    print("=" * 60)
    print("Starting training...")
    print("=" * 60)
    
    # Train
    history = trainer.train(epochs=training_config["epochs"])
    
    # Plot losses
    print("Saving loss plots...")
    plot_losses(
        history,
        os.path.join(config["paths"]["logs_dir"], "training_curves.png"),
    )
    
    print("=" * 60)
    print("Training complete!")
    print(f"Checkpoints saved to: {config['paths']['checkpoint_dir']}")
    print(f"Images saved to: {config['paths']['images_dir']}")
    print(f"Logs saved to: {config['paths']['logs_dir']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train β-VAE on Fashion-MNIST")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file",
    )
    args = parser.parse_args()
    
    main(config_path=args.config)
