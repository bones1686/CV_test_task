# Variational Autoencoder for Fashion-MNIST

## Project Structure

```
vae_project/
├── configs/
│   └── config.yaml          # Training configuration
├── data/                     # Dataset directory (auto-downloaded)
├── experiments/              # Saved experiments
├── outputs/
│   ├── checkpoints/          # Model checkpoints
│   ├── evaluation/           # Evaluation outputs
│   ├── images/               # Generated samples & reconstructions
│   └── logs/                 # Training curves
├── src/
│   ├── dataset.py            # Data loading utilities
│   ├── losses.py             # ELBO loss implementation
│   ├── model.py              # VAE architecture
│   ├── trainer.py            # Training loop with improvements
│   └── utils.py              # Utility functions
├── train.py                  # Training script
├── evaluate.py               # Evaluation script
├── requirements.txt          # Dependencies
└── README.md                 # This file
```

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Training

```bash
python train.py
# or with custom config:
python train.py --config configs/config.yaml
```

### Evaluation

```bash
python evaluate.py
# or with custom checkpoint:
python evaluate.py --checkpoint outputs/checkpoints/checkpoint_final.pt
```

---

# Technical Report

## 1. Dataset & Preprocessing

| Property         | Value                                                                                 |
| ---------------- | ------------------------------------------------------------------------------------- |
| Dataset          | Fashion-MNIST                                                                         |
| Image Size       | 28×28 grayscale                                                                      |
| Training Samples | 60,000                                                                                |
| Test Samples     | 10,000                                                                                |
| Classes          | 10 (T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot) |

Preprocessing:

- `ToTensor()`: Converts PIL images to tensors, scales pixel values to [0, 1]
- No normalization applied (BCE loss expects [0, 1] range)
- Batch size: 256
- Data augmentation: None (standard VAE training)

## 2. Architecture Summary

### Encoder

```
Input: (B, 1, 28, 28)
    ↓
Conv2d(1→32, k=3, s=2, p=1) + BatchNorm + ReLU    → (B, 32, 14, 14)
    ↓
Conv2d(32→64, k=3, s=2, p=1) + BatchNorm + ReLU   → (B, 64, 7, 7)
    ↓
Conv2d(64→128, k=3, s=2, p=1) + BatchNorm + ReLU  → (B, 128, 4, 4)
    ↓
Flatten → (B, 2048)
    ↓
FC(2048 → latent_dim) for μ
FC(2048 → latent_dim) for log σ²
```

### Reparameterization Trick

```
z = μ + σ · ε,  where ε ~ N(0, I)
```

### Decoder

```
Input: z (B, latent_dim)
    ↓
FC(latent_dim → 2048) + ReLU → Reshape(B, 128, 4, 4)
    ↓
ConvTranspose2d(128→64, k=3, s=2, p=1) + BatchNorm + ReLU  → (B, 64, 7, 7)
    ↓
ConvTranspose2d(64→32, k=3, s=2, p=1, op=1) + BatchNorm + ReLU → (B, 32, 14, 14)
    ↓
ConvTranspose2d(32→1, k=3, s=2, p=1, op=1) + Sigmoid → (B, 1, 28, 28)
```

### Parameter Count

| Component                 | Parameters        |
| ------------------------- | ----------------- |
| Encoder (conv layers)     | ~222K             |
| Encoder (fc for μ)       | 131K (2048 × 64) |
| Encoder (fc for log σ²) | 131K (2048 × 64) |
| Decoder (fc)              | 131K (64 × 2048) |
| Decoder (deconv layers)   | ~74K              |
| **Total**           | **581,249** |

## 3. Loss Design

### ELBO (Evidence Lower Bound)

The VAE is trained by maximizing the ELBO, which is equivalent to minimizing:

```
L = L_recon + β · L_KL
```

**L_recon** = BCE(x, x̂) = -Σ[x·log(x̂) + (1-x)·log(1-x̂)]

**L_KL** = -0.5 · Σ(1 + log(σ²) - μ² - σ²)

### Why BCE for Reconstruction?

Fashion-MNIST pixels are in [0, 1] range. BCE naturally models pixel intensities as probabilities. Provides stable gradients for sigmoid outputs

### Why This KL Form?

Closed-form solution for KL divergence between two Gaussians

q(z|x) = N(μ, σ²)

p(z) = N(0, I)

## 4. Training Stabilization Techniques

### 4.1 KL Annealing

Prevents posterior collapse where the encoder ignores input and outputs q(z|x) ≈ p(z).

β linearly increases from 0 to target β over epochs 0-20, allows the model to first learn good reconstructions, then gradually enforce latent structure

```python
β(epoch) = min(target_beta, epoch / 20 * target_beta)
```

### 4.2 β-VAE (β = 1.5)

Higher β encourages more disentangled latent representations at the cost of slightly worse reconstructions.

Target β: 1.5. This trades reconstruction quality for better latent space structure

### 4.3 Gradient Clipping

Prevents exploding gradients, especially during early training when KL term is volatile.

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

## 5. Training Results

### Loss Curves

![Training Curves](outputs/logs/training_curves.png)

### Training Metrics

| Metric              | Value  |
| ------------------- | ------ |
| Final Train Loss    | 244.20 |
| Final Val Loss      | 245.87 |
| Final KL Divergence | ~14    |
| Final Recon Loss    | ~230   |
| Epochs              | 50     |
| β (beta)           | 1.5    |

### Evaluation Metrics (Test Set)

| Metric        | Value            |
| ------------- | ---------------- |
| MSE           | 0.0152 ± 0.0091 |
| SSIM          | 0.8948 ± 0.0958 |
| KL per sample | 13.64 ± 3.43    |

### Per-Class Performance

| Class       | MSE    | SSIM  |
| ----------- | ------ | ----- |
| T-shirt/top | 0.0147 | 0.897 |
| Trouser     | 0.0089 | 0.948 |
| Pullover    | 0.0147 | 0.895 |
| Dress       | 0.0144 | 0.907 |
| Coat        | 0.0139 | 0.925 |
| Sandal      | 0.0213 | 0.781 |
| Shirt       | 0.0150 | 0.878 |
| Sneaker     | 0.0127 | 0.905 |
| Bag         | 0.0213 | 0.880 |
| Ankle boot  | 0.0152 | 0.932 |

Best reconstructed: Trouser (SSIM 0.948) — simple shape, low variability
Worst reconstructed: Sandal (SSIM 0.781) — complex shape with straps and holes

### Observations

1. Reconstruction loss drops rapidly in first 10 epochs, then stabilizes
2. KL divergence initially spikes as β increases, then stabilizes around 14
3. No significant overfitting observed (train/val curves close)
4. KL annealing effect visible: loss increases around epoch 10-20 as β ramps up
5. β=1.5 provides good balance between reconstruction and latent structure

## 6. Evaluation Results

### Generated Samples

![Samples](outputs/evaluation/sample_grid.png)

Summary:

Recognizable clothing items (shirts, pants, shoes, bags), pretty good diversity across all 10 classes, some bluriness, fine details such logos or textures not preserved.

### Reconstructions

![Reconstructions](outputs/evaluation/reconstruction_grid.png)

Summary:

Overall shape preserved well and major features captured but high frequenct details lost and textures smoothed out

### Latent Space Interpolation

![Interpolation](outputs/evaluation/latent_interpolation.png)

Observations:

- Smooth transitions between different classes
- No abrupt changes or artifacts
- Demonstrates well-structured latent space
- Interpolation passes through semantically meaningful intermediate states

## 7. Failure Gallery & Analysis

### Worst Reconstructions

![Failure Gallery](outputs/evaluation/failure_gallery.png)

Failure Distribution by Class:

- T-shirt/top: 7 failures (35%)
- Shirt: 3 failures (15%)
- Bag: 3 failures (15%)
- Pullover: 3 failures (15%)
- Trouser: 1 failure (5%)
- Sneaker: 1 failure (5%)
- Dress: 1 failure (5%)
- Sandal: 1 failure (5%)

Common Failure Patterns:

1. Shirts/T-shirts with prints - High intra-class variability (logos, patterns, stripes)
2. Detailed textures - VAE bottleneck loses high-frequency information
3. Items with unusual poses - Rare orientations underrepresented in training
4. Outliers in latent space - Some failures have unusually high |μ| norm (>5.8)

Hypotheses for Failures:

1. BCE loss encourages averaging— Uncertain pixels predicted as gray (0.5), causing blur
2. Latent bottleneck — 64 dimensions may not capture all high-frequency variations
3. Class imbalance in complexity— Simple shapes (Trouser) learned better than complex (T-shirt with prints)

## 8. Issues Encountered & Fixes

### Issue 1: Reconstruction/Sampling tradeoff

Poor sampling quality with relatively good reconstruction was corrected by raising the β coefficient.

### Issue 2: Blurry Reconstructions

All outputs look averaged/blurry, I think it's because of BCE loss + mean prediction, maybe can be fixed by changing BCE loss but not much because of inherent VAE limitation

## 9. Next Steps for Improvement

1. Larger latent dimension - Try 128 or 256 for more capacity
3. Deeper architecture - Add more conv layers
4. Further experiments with Reconstruction/Sampling tradeoff
5. Changing BCE loss

## 10. Reproducibility

### Random Seeds

```python
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
```

### Configuration

All hyperparameters are stored in `configs/config.yaml`:

```yaml
model:
  latent_dim: 64
training:
  epochs: 50
  batch_size: 256
  learning_rate: 0.001
  beta: 1.5
  kl_annealing:
    enabled: true
    start_epoch: 0
    end_epoch: 20
```
