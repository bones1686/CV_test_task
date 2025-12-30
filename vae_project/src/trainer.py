"""
Trainer class for VAE training loop with β-VAE, KL Annealing, and LR Scheduler
"""

import math
import os
from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from .losses import elbo_loss
from .utils import save_checkpoint, save_samples, save_reconstructions


class KLAnnealer:
    """
    KL Annealing scheduler for gradual increase of beta during training.
    
    Helps prevent posterior collapse by starting with low KL weight
    and gradually increasing it during training.
    """
    
    def __init__(
        self,
        start_beta: float = 0.0,
        end_beta: float = 1.0,
        start_epoch: int = 0,
        end_epoch: int = 20,
        schedule: str = "linear",
    ):
        """
        Initialize KL Annealer.
        
        Args:
            start_beta: Initial beta value
            end_beta: Final beta value
            start_epoch: Epoch to start annealing
            end_epoch: Epoch to reach end_beta
            schedule: "linear" or "cosine"
        """
        self.start_beta = start_beta
        self.end_beta = end_beta
        self.start_epoch = start_epoch
        self.end_epoch = end_epoch
        self.schedule = schedule
    
    def get_beta(self, epoch: int) -> float:
        """
        Get beta value for given epoch.
        
        Args:
            epoch: Current epoch (1-indexed)
            
        Returns:
            Beta value for this epoch
        """
        if epoch <= self.start_epoch:
            return self.start_beta
        elif epoch >= self.end_epoch:
            return self.end_beta
        else:
            # Progress from 0 to 1
            progress = (epoch - self.start_epoch) / (self.end_epoch - self.start_epoch)
            
            if self.schedule == "cosine":
                # Cosine annealing (slower start and end)
                progress = 0.5 * (1 - math.cos(math.pi * progress))
            
            # Linear interpolation
            return self.start_beta + progress * (self.end_beta - self.start_beta)


class Trainer:
    """
    Trainer class for VAE training with improvements:
    - β-VAE support
    - KL Annealing
    - Learning Rate Scheduling
    
    Handles:
    - Training loop
    - Validation
    - Logging (losses per epoch)
    - Checkpointing
    - Sample generation
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        test_loader: DataLoader,
        learning_rate: float = 1e-3,
        device: Optional[torch.device] = None,
        checkpoint_dir: str = "./outputs/checkpoints",
        images_dir: str = "./outputs/images",
        save_every: int = 5,
        sample_every: int = 1,
        num_samples: int = 64,
        # β-VAE parameters
        beta: float = 1.0,
        # KL Annealing parameters
        kl_annealing_config: Optional[Dict[str, Any]] = None,
        # LR Scheduler parameters
        lr_scheduler_config: Optional[Dict[str, Any]] = None,
        # Reconstruction loss parameters
        recon_loss_config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize trainer.
        
        Args:
            model: VAE model
            train_loader: Training data loader
            test_loader: Test data loader
            learning_rate: Learning rate for Adam optimizer
            device: Device to train on (auto-detected if None)
            checkpoint_dir: Directory to save checkpoints
            images_dir: Directory to save generated images
            save_every: Save checkpoint every N epochs
            sample_every: Generate samples every N epochs
            num_samples: Number of samples to generate
            beta: Final beta value for β-VAE
            kl_annealing_config: Configuration for KL annealing
            lr_scheduler_config: Configuration for LR scheduler
            recon_loss_config: Configuration for reconstruction loss
        """
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_dir = checkpoint_dir
        self.images_dir = images_dir
        self.save_every = save_every
        self.sample_every = sample_every
        self.num_samples = num_samples
        self.beta = beta
        
        # Reconstruction loss settings
        self.recon_loss_type = "gaussian"  # Default to gaussian for sharper images
        self.gaussian_log_var = -1.0
        if recon_loss_config:
            self.recon_loss_type = recon_loss_config.get("type", "gaussian")
            self.gaussian_log_var = recon_loss_config.get("gaussian_log_var", -1.0)
        
        # Move model to device
        self.model.to(self.device)
        
        # Optimizer
        self.optimizer = Adam(self.model.parameters(), lr=learning_rate)
        
        # KL Annealer
        self.kl_annealer = None
        if kl_annealing_config and kl_annealing_config.get("enabled", False):
            self.kl_annealer = KLAnnealer(
                start_beta=kl_annealing_config.get("start_beta", 0.0),
                end_beta=beta,
                start_epoch=kl_annealing_config.get("start_epoch", 0),
                end_epoch=kl_annealing_config.get("end_epoch", 20),
                schedule=kl_annealing_config.get("schedule", "linear"),
            )
        
        # LR Scheduler
        self.scheduler = None
        self.scheduler_type = None
        if lr_scheduler_config and lr_scheduler_config.get("enabled", False):
            self.scheduler_type = lr_scheduler_config.get("type", "cosine")
            
            if self.scheduler_type == "cosine":
                self.scheduler = CosineAnnealingLR(
                    self.optimizer,
                    T_max=lr_scheduler_config.get("T_max", 50),
                    eta_min=lr_scheduler_config.get("eta_min", 1e-5),
                )
            elif self.scheduler_type == "step":
                self.scheduler = StepLR(
                    self.optimizer,
                    step_size=lr_scheduler_config.get("step_size", 20),
                    gamma=lr_scheduler_config.get("gamma", 0.5),
                )
            elif self.scheduler_type == "plateau":
                self.scheduler = ReduceLROnPlateau(
                    self.optimizer,
                    mode="min",
                    patience=lr_scheduler_config.get("patience", 5),
                    factor=lr_scheduler_config.get("factor", 0.5),
                )
        
        # Training history
        self.history = {
            "train_loss": [],
            "train_recon_loss": [],
            "train_kl_loss": [],
            "val_loss": [],
            "val_recon_loss": [],
            "val_kl_loss": [],
            "beta": [],
            "lr": [],
        }
        
        # Create directories
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(images_dir, exist_ok=True)
    
    def get_current_beta(self, epoch: int) -> float:
        """Get current beta value based on KL annealing schedule."""
        if self.kl_annealer is not None:
            return self.kl_annealer.get_beta(epoch)
        return self.beta
    
    def get_current_lr(self) -> float:
        """Get current learning rate."""
        return self.optimizer.param_groups[0]["lr"]
    
    def train_epoch(self, beta: float) -> Tuple[float, float, float]:
        """
        Train for one epoch.
        
        Args:
            beta: Current beta value for KL weighting
        
        Returns:
            avg_loss: Average total loss
            avg_recon_loss: Average reconstruction loss
            avg_kl_loss: Average KL divergence
        """
        self.model.train()
        
        total_loss = 0.0
        total_recon_loss = 0.0
        total_kl_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        for images, _ in pbar:
            # Move to device
            images = images.to(self.device)
            
            # Forward pass
            x_recon, mu, log_var = self.model(images)
            
            # Compute loss with current beta and reconstruction loss type
            loss, recon_loss, kl_loss = elbo_loss(
                x_recon, images, mu, log_var, 
                beta=beta,
                recon_loss_type=self.recon_loss_type,
                gaussian_log_var=self.gaussian_log_var,
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Accumulate losses
            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
            total_kl_loss += kl_loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                "loss": f"{loss.item():.2f}",
                "recon": f"{recon_loss.item():.2f}",
                "kl": f"{kl_loss.item():.2f}",
                "beta": f"{beta:.3f}",
            })
        
        # Compute averages
        avg_loss = total_loss / num_batches
        avg_recon_loss = total_recon_loss / num_batches
        avg_kl_loss = total_kl_loss / num_batches
        
        return avg_loss, avg_recon_loss, avg_kl_loss
    
    @torch.no_grad()
    def validate(self, beta: float) -> Tuple[float, float, float]:
        """
        Validate on test set.
        
        Args:
            beta: Current beta value for KL weighting
        
        Returns:
            avg_loss: Average total loss
            avg_recon_loss: Average reconstruction loss
            avg_kl_loss: Average KL divergence
        """
        self.model.eval()
        
        total_loss = 0.0
        total_recon_loss = 0.0
        total_kl_loss = 0.0
        num_batches = 0
        
        for images, _ in self.test_loader:
            # Move to device
            images = images.to(self.device)
            
            # Forward pass
            x_recon, mu, log_var = self.model(images)
            
            # Compute loss with current beta and reconstruction loss type
            loss, recon_loss, kl_loss = elbo_loss(
                x_recon, images, mu, log_var, 
                beta=beta,
                recon_loss_type=self.recon_loss_type,
                gaussian_log_var=self.gaussian_log_var,
            )
            
            # Accumulate losses
            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
            total_kl_loss += kl_loss.item()
            num_batches += 1
        
        # Compute averages
        avg_loss = total_loss / num_batches
        avg_recon_loss = total_recon_loss / num_batches
        avg_kl_loss = total_kl_loss / num_batches
        
        return avg_loss, avg_recon_loss, avg_kl_loss
    
    def train(self, epochs: int) -> dict:
        """
        Full training loop.
        
        Args:
            epochs: Number of epochs to train
            
        Returns:
            Training history dictionary
        """
        print(f"Training on {self.device}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Test samples: {len(self.test_loader.dataset)}")
        print(f"Beta (final): {self.beta}")
        print(f"Reconstruction loss: {self.recon_loss_type}" + 
              (f" (log_var={self.gaussian_log_var})" if self.recon_loss_type == "gaussian" else ""))
        if self.kl_annealer:
            print(f"KL Annealing: {self.kl_annealer.schedule} from epoch {self.kl_annealer.start_epoch} to {self.kl_annealer.end_epoch}")
        if self.scheduler:
            print(f"LR Scheduler: {self.scheduler_type}")
        print("-" * 60)
        
        # Get a fixed batch for reconstruction visualization
        fixed_images, _ = next(iter(self.test_loader))
        fixed_images = fixed_images[:16].to(self.device)
        
        for epoch in range(1, epochs + 1):
            # Get current beta and lr
            current_beta = self.get_current_beta(epoch)
            current_lr = self.get_current_lr()
            
            # Train
            train_loss, train_recon, train_kl = self.train_epoch(beta=current_beta)
            
            # Validate
            val_loss, val_recon, val_kl = self.validate(beta=current_beta)
            
            # Update LR scheduler
            if self.scheduler is not None:
                if self.scheduler_type == "plateau":
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # Log
            self.history["train_loss"].append(train_loss)
            self.history["train_recon_loss"].append(train_recon)
            self.history["train_kl_loss"].append(train_kl)
            self.history["val_loss"].append(val_loss)
            self.history["val_recon_loss"].append(val_recon)
            self.history["val_kl_loss"].append(val_kl)
            self.history["beta"].append(current_beta)
            self.history["lr"].append(current_lr)
            
            # Print progress
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Loss: {train_loss:.2f}/{val_loss:.2f} | "
                f"Recon: {train_recon:.2f}/{val_recon:.2f} | "
                f"KL: {train_kl:.2f}/{val_kl:.2f} | "
                f"β: {current_beta:.3f} | "
                f"LR: {current_lr:.6f}"
            )
            
            # Generate and save samples
            if epoch % self.sample_every == 0:
                # Random samples from prior
                samples = self.model.sample(self.num_samples, self.device)
                save_samples(
                    samples,
                    os.path.join(self.images_dir, f"samples_epoch_{epoch:03d}.png"),
                )
                
                # Reconstructions
                recon = self.model.reconstruct(fixed_images)
                save_reconstructions(
                    fixed_images,
                    recon,
                    os.path.join(self.images_dir, f"recon_epoch_{epoch:03d}.png"),
                )
            
            # Save checkpoint
            if epoch % self.save_every == 0:
                save_checkpoint(
                    self.model,
                    self.optimizer,
                    epoch,
                    self.history,
                    os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{epoch:03d}.pt"),
                )
        
        # Save final checkpoint
        save_checkpoint(
            self.model,
            self.optimizer,
            epochs,
            self.history,
            os.path.join(self.checkpoint_dir, "checkpoint_final.pt"),
        )
        
        print("-" * 60)
        print("Training complete!")
        
        return self.history
