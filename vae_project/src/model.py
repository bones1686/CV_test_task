"""
Convolutional VAE Model for Fashion-MNIST

Architecture:
- Encoder: 3 Conv2d layers (1→32→64→128) with stride=2 for downsampling
- Latent: FC layers for mu and log_var
- Decoder: 3 ConvTranspose2d layers (128→64→32→1) with stride=2 for upsampling
"""

from typing import Tuple

import torch
import torch.nn as nn


class Encoder(nn.Module):
    """
    Encoder network that maps input images to latent distribution parameters (mu, log_var).
    
    Input: (B, 1, 28, 28)
    Output: mu (B, latent_dim), log_var (B, latent_dim)
    """
    
    def __init__(self, latent_dim: int = 64, input_channels: int = 1):
        super().__init__()
        
        # Convolutional layers
        # 28x28 -> 14x14 -> 7x7 -> 4x4 (with padding adjustments)
        self.conv_layers = nn.Sequential(
            # Layer 1: 28x28x1 -> 14x14x32
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Layer 2: 14x14x32 -> 7x7x64
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Layer 3: 7x7x64 -> 4x4x128 (7//2 + 1 = 4 with padding)
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        
        # Flatten size: 128 * 4 * 4 = 2048
        self.flatten_size = 128 * 4 * 4
        
        # FC layers for mu and log_var
        self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
        self.fc_log_var = nn.Linear(self.flatten_size, latent_dim)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through encoder.
        
        Args:
            x: Input images (B, 1, 28, 28)
            
        Returns:
            mu: Mean of latent distribution (B, latent_dim)
            log_var: Log variance of latent distribution (B, latent_dim)
        """
        # Convolutional feature extraction
        h = self.conv_layers(x)
        
        # Flatten
        h = h.view(h.size(0), -1)
        
        # Compute mu and log_var
        mu = self.fc_mu(h)
        log_var = self.fc_log_var(h)
        
        return mu, log_var


class Decoder(nn.Module):
    """
    Decoder network that maps latent vectors to reconstructed images.
    
    Input: z (B, latent_dim)
    Output: reconstructed image (B, 1, 28, 28)
    """
    
    def __init__(self, latent_dim: int = 64, output_channels: int = 1):
        super().__init__()
        
        self.latent_dim = latent_dim
        
        # FC layer to expand latent vector
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 128 * 4 * 4),
            nn.ReLU(inplace=True),
        )
        
        # Transposed convolutional layers
        # 4x4 -> 7x7 -> 14x14 -> 28x28
        self.deconv_layers = nn.Sequential(
            # Layer 1: 4x4x128 -> 7x7x64
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=0),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Layer 2: 7x7x64 -> 14x14x32
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Layer 3: 14x14x32 -> 28x28x1
            nn.ConvTranspose2d(32, output_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),  # Output in [0, 1] for BCE loss
        )
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through decoder.
        
        Args:
            z: Latent vector (B, latent_dim)
            
        Returns:
            Reconstructed image (B, 1, 28, 28)
        """
        # Expand latent vector
        h = self.fc(z)
        
        # Reshape to feature map
        h = h.view(h.size(0), 128, 4, 4)
        
        # Deconvolution
        x_recon = self.deconv_layers(h)
        
        return x_recon


class VAE(nn.Module):
    """
    Variational Autoencoder combining Encoder and Decoder with reparameterization trick.
    """
    
    def __init__(self, latent_dim: int = 64, input_channels: int = 1):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim=latent_dim, input_channels=input_channels)
        self.decoder = Decoder(latent_dim=latent_dim, output_channels=input_channels)
    
    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: z = mu + std * epsilon
        
        This allows gradients to flow through the sampling operation.
        
        Args:
            mu: Mean of latent distribution (B, latent_dim)
            log_var: Log variance of latent distribution (B, latent_dim)
            
        Returns:
            z: Sampled latent vector (B, latent_dim)
        """
        # Compute standard deviation from log variance
        std = torch.exp(0.5 * log_var)
        
        # Sample epsilon from standard normal
        eps = torch.randn_like(std)
        
        # Reparameterization: z = mu + std * eps
        z = mu + std * eps
        
        return z
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through VAE.
        
        Args:
            x: Input images (B, 1, 28, 28)
            
        Returns:
            x_recon: Reconstructed images (B, 1, 28, 28)
            mu: Mean of latent distribution (B, latent_dim)
            log_var: Log variance of latent distribution (B, latent_dim)
        """
        # Encode
        mu, log_var = self.encoder(x)
        
        # Reparameterize
        z = self.reparameterize(mu, log_var)
        
        # Decode
        x_recon = self.decoder(z)
        
        return x_recon, mu, log_var
    
    def sample(self, num_samples: int, device: torch.device) -> torch.Tensor:
        """
        Generate new samples by sampling from the prior p(z) = N(0, I).
        
        Args:
            num_samples: Number of samples to generate
            device: Device to generate samples on
            
        Returns:
            Generated images (num_samples, 1, 28, 28)
        """
        # Sample from prior
        z = torch.randn(num_samples, self.latent_dim, device=device)
        
        # Decode
        with torch.no_grad():
            samples = self.decoder(z)
        
        return samples
    
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct input images.
        
        Args:
            x: Input images (B, 1, 28, 28)
            
        Returns:
            Reconstructed images (B, 1, 28, 28)
        """
        with torch.no_grad():
            x_recon, _, _ = self.forward(x)
        return x_recon


def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model
    model = VAE(latent_dim=64, input_channels=1)
    print(f"Total parameters: {count_parameters(model):,}")
    
    # Test forward pass
    x = torch.randn(4, 1, 28, 28)
    x_recon, mu, log_var = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Reconstruction shape: {x_recon.shape}")
    print(f"Mu shape: {mu.shape}")
    print(f"Log_var shape: {log_var.shape}")
    
    # Test sampling
    samples = model.sample(16, torch.device("cpu"))
    print(f"Samples shape: {samples.shape}")

