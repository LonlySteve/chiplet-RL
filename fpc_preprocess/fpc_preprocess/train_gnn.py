#!/usr/bin/env python3
"""
train_gnn.py - Train GNN Encoder for HPWL prediction.

Training setup:
- 80/20 train/validation split
- Loss: MSE
- Optimizer: Adam, lr=1e-3, weight_decay=1e-5
- Scheduler: ReduceLROnPlateau
- Epochs: 200 (early stopping patience=30)
- Batch size: 64
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from torch.utils.data import random_split
from torch_geometric.loader import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error

from gnn_encoder import GNNEncoder


def load_dataset(base_dir: Path):
    """Load PyG dataset."""
    data_path = base_dir / 'fpc_preprocess' / 'pyg_dataset.pt'
    checkpoint = torch.load(data_path, map_location='cpu', weights_only=False)
    dataset = checkpoint['data']
    metadata = checkpoint['metadata']
    print(f"Loaded dataset with {len(dataset)} samples")
    print(f"Metadata: {metadata}")
    return dataset, metadata


def stratified_split(dataset, train_ratio=0.8):
    """Split dataset by HPWL quartile stratification."""
    # Get labels
    labels = [d.y.item() for d in dataset]
    labels = np.array(labels)

    # Sort by label and split
    indices = np.argsort(labels)
    n = len(dataset)
    train_size = int(n * train_ratio)

    # Take every 5th sample for validation (stratified)
    val_indices = indices[::5]
    train_indices = np.array([i for i in range(n) if i not in val_indices])

    train_dataset = [dataset[i] for i in train_indices]
    val_dataset = [dataset[i] for i in val_indices]

    return train_dataset, val_dataset


def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0

    for batch in tqdm(loader, desc="Training", leave=False):
        batch = batch.to(device)

        optimizer.zero_grad()
        pred = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(pred.squeeze(), batch.y.squeeze())
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def evaluate(model, loader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    num_batches = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(pred.squeeze(), batch.y.squeeze())

            total_loss += loss.item()
            num_batches += 1
            all_preds.extend(pred.squeeze().cpu().numpy())
            all_labels.extend(batch.y.squeeze().cpu().numpy())

    avg_loss = total_loss / num_batches
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Compute metrics
    mae = mean_absolute_error(all_labels, all_preds)
    r2 = r2_score(all_labels, all_preds)

    return avg_loss, mae, r2, all_preds, all_labels


def plot_training_curves(train_losses, val_losses, output_path):
    """Plot training and validation loss curves."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(train_losses, label='Train Loss', color='blue')
    ax.plot(val_losses, label='Val Loss', color='red')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE Loss')
    ax.set_title('Training Progress')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Training curve saved to: {output_path}")


def plot_prediction_scatter(preds, labels, output_path):
    """Plot predicted vs actual HPWL scatter plot."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(labels, preds, alpha=0.5, s=10)
    ax.plot([0, 1], [0, 1], 'r--', label='Perfect prediction')
    ax.set_xlabel('Actual HPWL (normalized)')
    ax.set_ylabel('Predicted HPWL (normalized)')
    ax.set_title('Predicted vs Actual HPWL')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Scatter plot saved to: {output_path}")


def main():
    base_dir = Path(__file__).parent.parent

    # Configuration
    batch_size = 64
    epochs = 200
    lr = 1e-3
    weight_decay = 1e-5
    patience = 30
    device = torch.device('cpu')  # Use CPU for PyG operations

    print(f"Device: {device}")

    # Load dataset
    dataset, metadata = load_dataset(base_dir)

    # Split dataset
    train_dataset, val_dataset = stratified_split(dataset, train_ratio=0.8)
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Create model
    model = GNNEncoder(
        input_dim=6,
        hidden_dim=64,
        embedding_dim=128,
        num_heads=4,
        dropout=0.3
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5
    )

    # Training loop
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    epochs_no_improve = 0

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")

        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        train_losses.append(train_loss)

        # Validate
        val_loss, val_mae, val_r2, val_preds, val_labels = evaluate(
            model, val_loader, criterion, device
        )
        val_losses.append(val_loss)

        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val MAE: {val_mae:.4f}, Val R²: {val_r2:.4f}")

        # Learning rate scheduling
        scheduler.step(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            # Save best model
            model_path = base_dir / 'fpc_preprocess' / 'gnn_encoder_pretrained.pth'
            torch.save(model.state_dict(), model_path)
            print(f"Saved best model to: {model_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Load best model for final evaluation
    model.load_state_dict(torch.load(base_dir / 'fpc_preprocess' / 'gnn_encoder_pretrained.pth'))
    val_loss, final_mae, final_r2, final_preds, final_labels = evaluate(
        model, val_loader, criterion, device
    )

    print(f"\n=== Final Results ===")
    print(f"Validation MAE: {final_mae:.4f}")
    print(f"Validation R²: {final_r2:.4f}")

    # Generate plots
    plot_training_curves(
        train_losses, val_losses,
        str(base_dir / 'fpc_preprocess' / 'training_loss_curve.png')
    )

    plot_prediction_scatter(
        final_preds, final_labels,
        str(base_dir / 'fpc_preprocess' / 'prediction_scatter.png')
    )


if __name__ == '__main__':
    main()
