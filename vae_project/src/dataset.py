"""
Dataset utilities for Fashion-MNIST

Fashion-MNIST:
- 60,000 training images
- 10,000 test images
- 28x28 grayscale images
- 10 classes (T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot)
"""

from typing import List, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_transforms():
    """
    Get transforms for Fashion-MNIST.
    
    Transforms:
    - ToTensor: Converts PIL Image to tensor and scales to [0, 1]
    
    Returns:
        Transform pipeline
    """
    return transforms.Compose([
        transforms.ToTensor(),
        # No normalization needed - BCE loss expects [0, 1] range
    ])


def get_dataloaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and test dataloaders for Fashion-MNIST.
    
    Args:
        data_dir: Directory to store/load dataset
        batch_size: Batch size for training
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer
        
    Returns:
        train_loader: DataLoader for training set
        test_loader: DataLoader for test set
    """
    transform = get_transforms()
    
    # Download and load training set
    train_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )
    
    # Download and load test set
    test_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,  # Drop last incomplete batch for consistent batch sizes
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    
    return train_loader, test_loader


def get_class_names() -> List[str]:
    """Get class names for Fashion-MNIST."""
    return [
        "T-shirt/top",
        "Trouser",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Sneaker",
        "Bag",
        "Ankle boot",
    ]


if __name__ == "__main__":
    # Test dataloader
    train_loader, test_loader = get_dataloaders(
        data_dir="./data",
        batch_size=128,
        num_workers=0,  # Use 0 for testing
    )
    
    print(f"Training batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Get a sample batch
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Pixel range: [{images.min():.4f}, {images.max():.4f}]")

