"""
ELBO Loss for Variational Autoencoder with β-VAE support

ELBO = E[log p(x|z)] - β * KL(q(z|x) || p(z))

Where:
- E[log p(x|z)] is the reconstruction term (negative reconstruction loss)
- KL(q(z|x) || p(z)) is the KL divergence between the approximate posterior 
  and the prior (regularization term)
- β is the weight for KL term (β-VAE: β > 1 for disentanglement, β < 1 for better reconstruction)

For Gaussian q(z|x) = N(mu, sigma^2) and prior p(z) = N(0, I):
KL = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)

Reconstruction Loss Options:
- BCE (Binary Cross-Entropy): For images in [0, 1] with Sigmoid output
- Gaussian (MSE-based): For continuous pixel values, produces sharper images
"""

from typing import Tuple

import torch
import torch.nn.functional as F


def bce_reconstruction_loss(x_recon: torch.Tensor, x: torch.Tensor, reduction: str = "sum") -> torch.Tensor:
    """
    Compute reconstruction loss using Binary Cross-Entropy.
    
    BCE is appropriate for images normalized to [0, 1] with Sigmoid output.
    
    Args:
        x_recon: Reconstructed images (B, C, H, W) in [0, 1]
        x: Original images (B, C, H, W) in [0, 1]
        reduction: "sum" for per-sample sum, "mean" for per-pixel mean
        
    Returns:
        Reconstruction loss
    """
    # BCE loss - sum over all pixels, then mean over batch
    if reduction == "sum":
        # Sum over C, H, W dimensions, then mean over batch
        bce = F.binary_cross_entropy(x_recon, x, reduction="none")
        bce = bce.sum(dim=[1, 2, 3])  # Sum over C, H, W
        return bce.mean()  # Mean over batch
    else:
        return F.binary_cross_entropy(x_recon, x, reduction="mean")


def gaussian_reconstruction_loss(
    x_recon: torch.Tensor, 
    x: torch.Tensor, 
    log_var: float = -1.0,  # Fixed log variance (exp(-1) ≈ 0.37 std)
    reduction: str = "sum"
) -> torch.Tensor:
    """
    Compute reconstruction loss using Gaussian negative log-likelihood.
    
    Gaussian NLL is better for continuous pixel values and produces sharper images
    compared to BCE because it doesn't assume binary pixel values.
    
    NLL = 0.5 * (log(2*pi*var) + (x - x_recon)^2 / var)
    
    With fixed variance, this simplifies to scaled MSE (ignoring constants).
    
    Args:
        x_recon: Reconstructed images (B, C, H, W), unbounded (before sigmoid)
        x: Original images (B, C, H, W) in [0, 1]
        log_var: Log variance (fixed). Lower = sharper but less tolerant to errors
                 Recommended: -1.0 to -3.0
        reduction: "sum" for per-sample sum, "mean" for per-pixel mean
        
    Returns:
        Reconstruction loss (Gaussian NLL)
    """
    var = torch.exp(torch.tensor(log_var, device=x.device))
    
    # Clamp x_recon to [0, 1] for comparison (after sigmoid in model)
    x_recon_clamped = torch.clamp(x_recon, 0.0, 1.0)
    
    # Gaussian NLL: 0.5 * ((x - mu)^2 / var + log(var) + log(2*pi))
    # Ignoring constants (log(2*pi)), we get:
    # 0.5 * ((x - mu)^2 / var + log(var))
    # With fixed var, log(var) is constant per pixel, so we can simplify
    
    squared_error = (x - x_recon_clamped) ** 2
    nll = 0.5 * (squared_error / var + log_var)
    
    if reduction == "sum":
        # Sum over C, H, W dimensions, then mean over batch
        nll = nll.sum(dim=[1, 2, 3])
        return nll.mean()
    else:
        return nll.mean()


def reconstruction_loss(
    x_recon: torch.Tensor, 
    x: torch.Tensor, 
    reduction: str = "sum",
    loss_type: str = "gaussian",
    gaussian_log_var: float = -1.0,
) -> torch.Tensor:
    """
    Compute reconstruction loss with configurable loss type.
    
    Args:
        x_recon: Reconstructed images (B, C, H, W)
        x: Original images (B, C, H, W)
        reduction: "sum" for per-sample sum, "mean" for per-pixel mean
        loss_type: "bce" for Binary Cross-Entropy, "gaussian" for Gaussian NLL
        gaussian_log_var: Log variance for Gaussian loss (only used if loss_type="gaussian")
        
    Returns:
        Reconstruction loss
    """
    if loss_type == "bce":
        return bce_reconstruction_loss(x_recon, x, reduction)
    elif loss_type == "gaussian":
        return gaussian_reconstruction_loss(x_recon, x, gaussian_log_var, reduction)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}. Use 'bce' or 'gaussian'")


def kl_divergence(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """
    Compute KL divergence between q(z|x) = N(mu, sigma^2) and p(z) = N(0, I).
    
    KL(N(mu, sigma^2) || N(0, I)) = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    
    Args:
        mu: Mean of approximate posterior (B, latent_dim)
        log_var: Log variance of approximate posterior (B, latent_dim)
        
    Returns:
        KL divergence (scalar, averaged over batch)
    """
    # KL divergence formula
    # -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
    kl = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1)
    
    # Mean over batch
    return kl.mean()


def elbo_loss(
    x_recon: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    log_var: torch.Tensor,
    beta: float = 1.0,
    recon_loss_type: str = "gaussian",
    gaussian_log_var: float = -1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute the negative ELBO (loss to minimize) with β-VAE weighting.
    
    Loss = Reconstruction_Loss + β * KL_Divergence
    
    We minimize the negative ELBO, which is equivalent to maximizing the ELBO.
    
    Args:
        x_recon: Reconstructed images (B, C, H, W)
        x: Original images (B, C, H, W)
        mu: Mean of approximate posterior (B, latent_dim)
        log_var: Log variance of approximate posterior (B, latent_dim)
        beta: Weight for KL divergence term (β-VAE)
              - beta = 1.0: Standard VAE
              - beta > 1.0: More disentangled representations
              - beta < 1.0: Better reconstruction quality
        recon_loss_type: "bce" for Binary Cross-Entropy, "gaussian" for Gaussian NLL
        gaussian_log_var: Log variance for Gaussian loss
        
    Returns:
        total_loss: Combined loss (scalar)
        recon_loss: Reconstruction loss component (scalar)
        kl_loss: KL divergence component (scalar, unweighted)
    """
    # Reconstruction loss
    recon_loss = reconstruction_loss(
        x_recon, x, 
        reduction="sum",
        loss_type=recon_loss_type,
        gaussian_log_var=gaussian_log_var,
    )
    
    # KL divergence (unweighted for logging)
    kl_loss = kl_divergence(mu, log_var)
    
    # Total loss (negative ELBO with β weighting)
    total_loss = recon_loss + beta * kl_loss
    
    return total_loss, recon_loss, kl_loss


if __name__ == "__main__":
    # Test the loss functions
    batch_size = 4
    latent_dim = 128
    
    # Create dummy data
    x = torch.rand(batch_size, 1, 28, 28)
    x_recon = torch.rand(batch_size, 1, 28, 28)
    mu = torch.randn(batch_size, latent_dim)
    log_var = torch.randn(batch_size, latent_dim)
    
    print("Testing BCE loss:")
    for beta in [0.0, 0.5, 1.0, 2.0]:
        total, recon, kl = elbo_loss(x_recon, x, mu, log_var, beta=beta, recon_loss_type="bce")
        print(f"  Beta={beta:.1f}: Total={total.item():.4f}, Recon={recon.item():.4f}, KL={kl.item():.4f}")
    
    print("\nTesting Gaussian loss:")
    for beta in [0.0, 0.5, 1.0, 2.0]:
        total, recon, kl = elbo_loss(x_recon, x, mu, log_var, beta=beta, recon_loss_type="gaussian")
        print(f"  Beta={beta:.1f}: Total={total.item():.4f}, Recon={recon.item():.4f}, KL={kl.item():.4f}")
