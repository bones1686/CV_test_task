"""
Evaluation script for VAE on Fashion-MNIST

Produces:
- Quantitative metrics (MSE, SSIM, KL divergence)
- Image grids (samples, reconstructions)
- Failure gallery (worst reconstructions with hypotheses)
- Latent space interpolation
- Per-class analysis

Usage:
    python evaluate.py
    python evaluate.py --checkpoint outputs/checkpoints/checkpoint_final.pt
    python evaluate.py --config configs/config.yaml
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from src.model import VAE, count_parameters
from src.dataset import get_dataloaders, get_class_names
from src.utils import load_checkpoint


def compute_ssim(img1: np.ndarray, img2: np.ndarray, data_range: float = 1.0) -> float:
    """
    Compute Structural Similarity Index (SSIM) between two images.
    
    Simplified implementation without skimage dependency.
    
    Args:
        img1: First image (H, W) in range [0, 1]
        img2: Second image (H, W) in range [0, 1]
        data_range: Range of pixel values
        
    Returns:
        SSIM score (higher is better, max 1.0)
    """
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    
    mu1 = img1.mean()
    mu2 = img2.mean()
    
    sigma1_sq = img1.var()
    sigma2_sq = img2.var()
    sigma12 = ((img1 - mu1) * (img2 - mu2)).mean()
    
    ssim = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
           ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return float(ssim)


def compute_reconstruction_metrics(
    model: VAE,
    data_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """
    Compute reconstruction metrics: MSE, SSIM, and average KL divergence.
    
    Args:
        model: Trained VAE model
        data_loader: DataLoader for evaluation
        device: Device to use
        
    Returns:
        Dictionary with metrics
    """
    model.eval()
    
    mse_scores = []
    ssim_scores = []
    kl_scores = []
    
    with torch.no_grad():
        for images, _ in tqdm(data_loader, desc="Computing metrics"):
            images = images.to(device)
            recon, mu, log_var = model(images)
            
            # MSE per image
            mse = F.mse_loss(recon, images, reduction='none')
            mse = mse.mean(dim=[1, 2, 3])  # Average over C, H, W
            mse_scores.extend(mse.cpu().numpy())
            
            # KL divergence per image
            kl = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1)
            kl_scores.extend(kl.cpu().numpy())
            
            # SSIM per image
            for i in range(images.size(0)):
                orig = images[i, 0].cpu().numpy()
                rec = recon[i, 0].cpu().numpy()
                ssim_scores.append(compute_ssim(orig, rec))
    
    return {
        'mse_mean': float(np.mean(mse_scores)),
        'mse_std': float(np.std(mse_scores)),
        'ssim_mean': float(np.mean(ssim_scores)),
        'ssim_std': float(np.std(ssim_scores)),
        'kl_mean': float(np.mean(kl_scores)),
        'kl_std': float(np.std(kl_scores)),
        'num_samples': len(mse_scores),
    }


def compute_per_class_metrics(
    model: VAE,
    data_loader: DataLoader,
    device: torch.device,
) -> Dict[int, Dict[str, float]]:
    """
    Compute reconstruction metrics per class.
    
    Args:
        model: Trained VAE model
        data_loader: DataLoader for evaluation
        device: Device to use
        
    Returns:
        Dictionary mapping class index to metrics
    """
    model.eval()
    class_names = get_class_names()
    
    # Collect metrics per class
    class_mse = {i: [] for i in range(10)}
    class_ssim = {i: [] for i in range(10)}
    
    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc="Computing per-class metrics"):
            images = images.to(device)
            recon, _, _ = model(images)
            
            for i in range(images.size(0)):
                label = labels[i].item()
                
                # MSE
                mse = F.mse_loss(recon[i], images[i]).item()
                class_mse[label].append(mse)
                
                # SSIM
                orig = images[i, 0].cpu().numpy()
                rec = recon[i, 0].cpu().numpy()
                class_ssim[label].append(compute_ssim(orig, rec))
    
    # Aggregate
    results = {}
    for class_idx in range(10):
        results[class_idx] = {
            'class_name': class_names[class_idx],
            'mse_mean': float(np.mean(class_mse[class_idx])),
            'mse_std': float(np.std(class_mse[class_idx])),
            'ssim_mean': float(np.mean(class_ssim[class_idx])),
            'ssim_std': float(np.std(class_ssim[class_idx])),
            'num_samples': len(class_mse[class_idx]),
        }
    
    return results


def generate_failure_gallery(
    model: VAE,
    data_loader: DataLoader,
    device: torch.device,
    save_path: str,
    num_failures: int = 20,
) -> List[Dict]:
    """
    Find and save worst reconstructions as a failure gallery.
    
    Args:
        model: Trained VAE model
        data_loader: DataLoader for evaluation
        device: Device to use
        save_path: Path to save the failure gallery image
        num_failures: Number of failure cases to show
        
    Returns:
        List of worst reconstruction info
    """
    model.eval()
    class_names = get_class_names()
    
    all_errors = []
    
    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc="Finding failures"):
            images = images.to(device)
            recon, mu, log_var = model(images)
            
            # Compute reconstruction error
            errors = F.mse_loss(recon, images, reduction='none')
            errors = errors.mean(dim=[1, 2, 3])
            
            for i in range(images.size(0)):
                all_errors.append({
                    'original': images[i].cpu(),
                    'recon': recon[i].cpu(),
                    'error': errors[i].item(),
                    'label': labels[i].item(),
                    'mu_norm': mu[i].norm().item(),
                    'log_var_mean': log_var[i].mean().item(),
                })
    
    # Sort by error (worst first)
    all_errors.sort(key=lambda x: x['error'], reverse=True)
    worst = all_errors[:num_failures]
    
    # Create failure gallery figure
    fig, axes = plt.subplots(num_failures, 3, figsize=(10, num_failures * 1.2))
    
    for i, item in enumerate(worst):
        # Original
        axes[i, 0].imshow(item['original'].squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
        axes[i, 0].set_title(f"Original: {class_names[item['label']]}", fontsize=8)
        axes[i, 0].axis('off')
        
        # Reconstruction
        axes[i, 1].imshow(item['recon'].squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
        axes[i, 1].set_title(f"Recon (MSE: {item['error']:.4f})", fontsize=8)
        axes[i, 1].axis('off')
        
        # Difference
        diff = torch.abs(item['original'] - item['recon']).squeeze().numpy()
        axes[i, 2].imshow(diff, cmap='hot', vmin=0, vmax=0.5)
        axes[i, 2].set_title(f"|mu|={item['mu_norm']:.1f}", fontsize=8)
        axes[i, 2].axis('off')
    
    plt.suptitle("Failure Gallery: Worst Reconstructions\n(Left: Original, Middle: Reconstruction, Right: Error Map)", 
                 fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Failure gallery saved to: {save_path}")
    
    return worst


def analyze_failures(failures: List[Dict]) -> str:
    """
    Generate hypotheses about why certain samples failed.
    
    Args:
        failures: List of failure dictionaries
        
    Returns:
        Analysis text
    """
    class_names = get_class_names()
    
    # Count failures per class
    class_counts = {}
    for f in failures:
        label = f['label']
        class_counts[label] = class_counts.get(label, 0) + 1
    
    # Sort by count
    sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    
    # Compute average metrics
    avg_error = np.mean([f['error'] for f in failures])
    avg_mu_norm = np.mean([f['mu_norm'] for f in failures])
    
    analysis = []
    analysis.append("=" * 60)
    analysis.append("FAILURE ANALYSIS")
    analysis.append("=" * 60)
    analysis.append(f"\nTotal failures analyzed: {len(failures)}")
    analysis.append(f"Average MSE: {avg_error:.4f}")
    analysis.append(f"Average |mu| norm: {avg_mu_norm:.2f}")
    
    analysis.append("\n--- Failures by Class ---")
    for class_idx, count in sorted_classes:
        analysis.append(f"  {class_names[class_idx]}: {count} failures")
    
    analysis.append("\n--- Hypotheses ---")
    
    # Hypothesis based on class distribution
    if sorted_classes:
        worst_class = class_names[sorted_classes[0][0]]
        analysis.append(f"1. '{worst_class}' has most failures - likely due to:")
        analysis.append("   - High intra-class variability (patterns, textures)")
        analysis.append("   - Fine details (logos, prints) hard to reconstruct")
    
    analysis.append("\n2. General VAE limitations observed:")
    analysis.append("   - Blurriness from averaging in latent space")
    analysis.append("   - BCE loss encourages mean predictions")
    analysis.append("   - High-frequency details lost in bottleneck")
    
    # High mu norm cases
    high_mu_failures = [f for f in failures if f['mu_norm'] > avg_mu_norm * 1.5]
    if high_mu_failures:
        analysis.append(f"\n3. {len(high_mu_failures)} failures have unusually high |mu| (>{avg_mu_norm * 1.5:.1f}):")
        analysis.append("   - These samples are outliers in latent space")
        analysis.append("   - May indicate distribution mismatch or rare variations")
    
    analysis.append("\n" + "=" * 60)
    
    return "\n".join(analysis)


def generate_sample_grid(
    model: VAE,
    device: torch.device,
    save_path: str,
    num_samples: int = 64,
    nrow: int = 8,
) -> None:
    """
    Generate random samples from prior and save as grid.
    
    Args:
        model: Trained VAE model
        device: Device to use
        save_path: Path to save the sample grid
        num_samples: Number of samples to generate
        nrow: Number of images per row
    """
    model.eval()
    
    with torch.no_grad():
        samples = model.sample(num_samples, device)
    
    # Create grid
    grid = make_grid(samples, nrow=nrow, padding=2, normalize=False)
    
    # Save
    plt.figure(figsize=(12, 12))
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy().squeeze(), cmap='gray')
    plt.axis('off')
    plt.title(f"Random Samples from Prior (N={num_samples})", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Sample grid saved to: {save_path}")


def generate_reconstruction_grid(
    model: VAE,
    data_loader: DataLoader,
    device: torch.device,
    save_path: str,
    num_samples: int = 16,
) -> None:
    """
    Generate reconstruction comparison grid.
    
    Args:
        model: Trained VAE model
        data_loader: DataLoader to get samples from
        device: Device to use
        save_path: Path to save the reconstruction grid
        num_samples: Number of samples to show
    """
    model.eval()
    
    # Get a batch of images
    images, _ = next(iter(data_loader))
    images = images[:num_samples].to(device)
    
    with torch.no_grad():
        recon, _, _ = model(images)
    
    # Interleave originals and reconstructions
    combined = torch.zeros(num_samples * 2, *images.shape[1:])
    combined[0::2] = images.cpu()
    combined[1::2] = recon.cpu()
    
    # Create grid
    grid = make_grid(combined, nrow=8, padding=2, normalize=False)
    
    # Save
    plt.figure(figsize=(14, 6))
    plt.imshow(grid.permute(1, 2, 0).numpy().squeeze(), cmap='gray')
    plt.axis('off')
    plt.title("Reconstructions: Original (odd columns) vs Reconstructed (even columns)", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Reconstruction grid saved to: {save_path}")


def generate_latent_interpolation(
    model: VAE,
    data_loader: DataLoader,
    device: torch.device,
    save_path: str,
    num_interpolations: int = 5,
    num_steps: int = 10,
) -> None:
    """
    Generate latent space interpolations between pairs of images.
    
    Args:
        model: Trained VAE model
        data_loader: DataLoader to get samples from
        device: Device to use
        save_path: Path to save the interpolation grid
        num_interpolations: Number of interpolation pairs
        num_steps: Number of interpolation steps
    """
    model.eval()
    
    # Get images
    images, labels = next(iter(data_loader))
    images = images.to(device)
    
    # Encode all images
    with torch.no_grad():
        mu, log_var = model.encoder(images)
        z = model.reparameterize(mu, log_var)
    
    # Select pairs for interpolation
    interpolations = []
    
    for i in range(num_interpolations):
        # Select two different random images
        idx1, idx2 = np.random.choice(len(images), 2, replace=False)
        z1, z2 = z[idx1], z[idx2]
        
        # Linear interpolation
        alphas = torch.linspace(0, 1, num_steps, device=device)
        interp_z = torch.stack([
            (1 - alpha) * z1 + alpha * z2 for alpha in alphas
        ])
        
        # Decode
        with torch.no_grad():
            interp_images = model.decoder(interp_z)
        
        interpolations.append(interp_images)
    
    # Stack all interpolations
    all_interp = torch.cat(interpolations, dim=0)
    
    # Create grid
    grid = make_grid(all_interp, nrow=num_steps, padding=2, normalize=False)
    
    # Save
    plt.figure(figsize=(16, num_interpolations * 2))
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy().squeeze(), cmap='gray')
    plt.axis('off')
    plt.title(f"Latent Space Interpolation ({num_interpolations} pairs, {num_steps} steps each)", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Interpolation grid saved to: {save_path}")


def generate_latent_tsne(
    model: VAE,
    data_loader: DataLoader,
    device: torch.device,
    save_path: str,
    max_samples: int = 2000,
) -> None:
    """
    Generate t-SNE visualization of latent space.
    
    Args:
        model: Trained VAE model
        data_loader: DataLoader to get samples from
        device: Device to use
        save_path: Path to save the visualization
        max_samples: Maximum number of samples to visualize
    """
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print("sklearn not installed, skipping t-SNE visualization")
        return
    
    model.eval()
    class_names = get_class_names()
    
    all_mu = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc="Encoding for t-SNE"):
            if len(all_mu) * data_loader.batch_size >= max_samples:
                break
            
            images = images.to(device)
            mu, _ = model.encoder(images)
            all_mu.append(mu.cpu())
            all_labels.extend(labels.numpy())
    
    all_mu = torch.cat(all_mu, dim=0)[:max_samples].numpy()
    all_labels = np.array(all_labels)[:max_samples]
    
    # Compute t-SNE
    print("Computing t-SNE (this may take a minute)...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    mu_2d = tsne.fit_transform(all_mu)
    
    # Plot
    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(mu_2d[:, 0], mu_2d[:, 1], c=all_labels, 
                         cmap='tab10', alpha=0.6, s=10)
    
    # Legend
    handles = [plt.Line2D([0], [0], marker='o', color='w', 
                          markerfacecolor=plt.cm.tab10(i/10), markersize=10, label=class_names[i])
               for i in range(10)]
    plt.legend(handles=handles, loc='best', fontsize=9)
    
    plt.title("t-SNE of Latent Space (mu vectors)", fontsize=14)
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"t-SNE visualization saved to: {save_path}")


def print_metrics_table(metrics: Dict, per_class: Dict) -> str:
    """Format metrics as a printable table."""
    lines = []
    lines.append("\n" + "=" * 60)
    lines.append("EVALUATION METRICS")
    lines.append("=" * 60)
    
    lines.append("\n--- Overall Metrics ---")
    lines.append(f"  MSE:  {metrics['mse_mean']:.4f} ± {metrics['mse_std']:.4f}")
    lines.append(f"  SSIM: {metrics['ssim_mean']:.4f} ± {metrics['ssim_std']:.4f}")
    lines.append(f"  KL:   {metrics['kl_mean']:.2f} ± {metrics['kl_std']:.2f}")
    lines.append(f"  Samples evaluated: {metrics['num_samples']}")
    
    lines.append("\n--- Per-Class Metrics ---")
    lines.append(f"{'Class':<15} {'MSE':<12} {'SSIM':<12} {'N':>6}")
    lines.append("-" * 47)
    
    for class_idx in sorted(per_class.keys()):
        m = per_class[class_idx]
        lines.append(f"{m['class_name']:<15} {m['mse_mean']:.4f}±{m['mse_std']:.3f}  "
                    f"{m['ssim_mean']:.3f}±{m['ssim_std']:.3f}  {m['num_samples']:>6}")
    
    lines.append("=" * 60)
    
    return "\n".join(lines)


def save_metrics_json(
    metrics: Dict,
    per_class: Dict,
    model_info: Dict,
    save_path: str,
) -> None:
    """Save metrics to JSON file."""
    import json
    
    output = {
        'model': model_info,
        'overall_metrics': metrics,
        'per_class_metrics': per_class,
    }
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"Metrics saved to: {save_path}")


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def main(
    checkpoint_path: str = "outputs/checkpoints/checkpoint_final.pt",
    config_path: str = "configs/config.yaml",
    output_dir: str = "outputs/evaluation",
):
    """
    Main evaluation function.
    
    Args:
        checkpoint_path: Path to model checkpoint
        config_path: Path to config file
        output_dir: Directory to save evaluation outputs
    """
    print("=" * 60)
    print("VAE EVALUATION")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load config
    print(f"\nLoading config from: {config_path}")
    config = load_config(config_path)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    print("\nLoading Fashion-MNIST dataset...")
    _, test_loader = get_dataloaders(
        data_dir=config["paths"]["data_dir"],
        batch_size=config["training"]["batch_size"],
        num_workers=0,  # Use 0 for evaluation to avoid issues
    )
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Create model
    print("\nCreating VAE model...")
    model = VAE(
        latent_dim=config["model"]["latent_dim"],
        input_channels=config["model"]["input_channels"],
    )
    
    # Load checkpoint
    print(f"Loading checkpoint from: {checkpoint_path}")
    model, _, epoch, history = load_checkpoint(checkpoint_path, model)
    model.to(device)
    model.eval()
    
    # Model info
    model_info = {
        'latent_dim': config["model"]["latent_dim"],
        'parameters': count_parameters(model),
        'checkpoint_epoch': epoch,
        'final_train_loss': history['train_loss'][-1] if history['train_loss'] else None,
        'final_val_loss': history['val_loss'][-1] if history['val_loss'] else None,
    }
    
    print(f"Model parameters: {model_info['parameters']:,}")
    print(f"Checkpoint epoch: {epoch}")
    
    # 1. Compute overall metrics
    print("\n" + "-" * 60)
    print("Computing reconstruction metrics...")
    metrics = compute_reconstruction_metrics(model, test_loader, device)
    
    # 2. Compute per-class metrics
    print("\nComputing per-class metrics...")
    per_class = compute_per_class_metrics(model, test_loader, device)
    
    # Print metrics table
    metrics_table = print_metrics_table(metrics, per_class)
    print(metrics_table)
    
    # 3. Generate sample grid
    print("\n" + "-" * 60)
    print("Generating sample grid...")
    generate_sample_grid(
        model, device,
        os.path.join(output_dir, "sample_grid.png"),
        num_samples=64,
    )
    
    # 4. Generate reconstruction grid
    print("Generating reconstruction grid...")
    generate_reconstruction_grid(
        model, test_loader, device,
        os.path.join(output_dir, "reconstruction_grid.png"),
        num_samples=16,
    )
    
    # 5. Generate failure gallery
    print("\n" + "-" * 60)
    print("Generating failure gallery...")
    failures = generate_failure_gallery(
        model, test_loader, device,
        os.path.join(output_dir, "failure_gallery.png"),
        num_failures=20,
    )
    
    # Analyze failures
    failure_analysis = analyze_failures(failures)
    print(failure_analysis)
    
    # Save failure analysis
    with open(os.path.join(output_dir, "failure_analysis.txt"), 'w', encoding='utf-8') as f:
        f.write(failure_analysis)
    
    # 6. Generate latent interpolation
    print("\n" + "-" * 60)
    print("Generating latent interpolation...")
    generate_latent_interpolation(
        model, test_loader, device,
        os.path.join(output_dir, "latent_interpolation.png"),
        num_interpolations=5,
        num_steps=10,
    )
    
    # 7. Generate t-SNE visualization (if sklearn available)
    print("\nGenerating t-SNE visualization...")
    generate_latent_tsne(
        model, test_loader, device,
        os.path.join(output_dir, "latent_tsne.png"),
        max_samples=2000,
    )
    
    # 8. Save metrics to JSON
    save_metrics_json(
        metrics, per_class, model_info,
        os.path.join(output_dir, "metrics.json"),
    )
    
    # 9. Save metrics table to text file
    with open(os.path.join(output_dir, "metrics.txt"), 'w', encoding='utf-8') as f:
        f.write(metrics_table)
        f.write("\n\n")
        f.write(failure_analysis)
    
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE!")
    print("=" * 60)
    print(f"\nOutputs saved to: {output_dir}")
    print("Files generated:")
    print("  - sample_grid.png")
    print("  - reconstruction_grid.png")
    print("  - failure_gallery.png")
    print("  - latent_interpolation.png")
    print("  - latent_tsne.png")
    print("  - metrics.json")
    print("  - metrics.txt")
    print("  - failure_analysis.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate VAE on Fashion-MNIST")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/checkpoints/checkpoint_final.pt",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/evaluation",
        help="Directory to save evaluation outputs",
    )
    args = parser.parse_args()
    
    main(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        output_dir=args.output_dir,
    )

