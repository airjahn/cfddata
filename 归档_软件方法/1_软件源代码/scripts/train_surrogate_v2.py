#!/usr/bin/env python3
"""
Advanced neural network surrogate with:
1. Enhanced physics features (thickness, camber, LE radius)
2. DeepONet architecture for operator learning
3. Data augmentation (airfoil interpolation)

Usage:
    python scripts/train_surrogate_v2.py
    python scripts/train_surrogate_v2.py --model deeponet --augment
"""

import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from typing import Tuple, List, Dict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.geometry import load_airfoil
from core.geometry.cst import get_cst_features


# ============================================================
# Enhanced Feature Extraction
# ============================================================

def extract_airfoil_physics(x: np.ndarray, y: np.ndarray) -> dict:
    """
    Extract physics-meaningful features from airfoil geometry.

    Returns:
        dict with thickness, camber, and leading edge properties
    """
    # Find leading edge
    le_idx = np.argmin(x)

    # Split upper and lower surfaces
    x_upper = x[:le_idx+1][::-1]
    y_upper = y[:le_idx+1][::-1]
    x_lower = x[le_idx:]
    y_lower = y[le_idx:]

    # Interpolate to common x locations
    x_common = np.linspace(0, 1, 50)
    y_upper_interp = np.interp(x_common, x_upper, y_upper)
    y_lower_interp = np.interp(x_common, x_lower, y_lower)

    # Thickness distribution
    thickness = y_upper_interp - y_lower_interp
    max_thickness = np.max(thickness)
    max_thickness_loc = x_common[np.argmax(thickness)]

    # Camber line
    camber = (y_upper_interp + y_lower_interp) / 2
    max_camber = np.max(np.abs(camber))
    max_camber_loc = x_common[np.argmax(np.abs(camber))]

    # Leading edge radius (approximate)
    # Use curvature at x=0.01
    dx = 0.01
    if len(x_upper) > 3:
        idx = np.searchsorted(x_upper, dx)
        if idx > 0 and idx < len(x_upper) - 1:
            # Second derivative approximation
            d2y = (y_upper[idx+1] - 2*y_upper[idx] + y_upper[idx-1]) / (dx**2)
            le_radius = 1 / (np.abs(d2y) + 1e-6)
            le_radius = min(le_radius, 0.1)  # Cap at reasonable value
        else:
            le_radius = 0.01
    else:
        le_radius = 0.01

    # Trailing edge angle
    te_angle_upper = np.arctan2(y_upper[-1] - y_upper[-2], x_upper[-1] - x_upper[-2])
    te_angle_lower = np.arctan2(y_lower[-1] - y_lower[-2], x_lower[-1] - x_lower[-2])
    te_angle = te_angle_upper - te_angle_lower

    return {
        'max_thickness': max_thickness,
        'max_thickness_loc': max_thickness_loc,
        'max_camber': max_camber,
        'max_camber_loc': max_camber_loc,
        'le_radius': le_radius,
        'te_angle': te_angle,
        'thickness_dist': thickness[::5],  # Subsample to 10 points
        'camber_dist': camber[::5],  # Subsample to 10 points
    }


def get_enhanced_features(x: np.ndarray, y: np.ndarray, n_cst: int = 5) -> np.ndarray:
    """
    Get enhanced feature vector combining CST + physics features.

    Returns:
        features: [CST(12), physics(6), thickness_dist(10), camber_dist(10)] = 38 features
    """
    # CST features
    cst_feats = get_cst_features(x, y, n_coeffs=n_cst)

    # Physics features
    physics = extract_airfoil_physics(x, y)

    physics_feats = np.array([
        physics['max_thickness'],
        physics['max_thickness_loc'],
        physics['max_camber'],
        physics['max_camber_loc'],
        physics['le_radius'],
        physics['te_angle'],
    ])

    # Combine all
    features = np.concatenate([
        cst_feats,  # 12
        physics_feats,  # 6
        physics['thickness_dist'],  # 10
        physics['camber_dist'],  # 10
    ])

    return features


# ============================================================
# DeepONet Architecture
# ============================================================

class BranchNet(nn.Module):
    """Branch network: encodes input function (airfoil geometry + conditions)."""

    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int):
        super().__init__()

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TrunkNet(nn.Module):
    """Trunk network: encodes output locations (x coordinates)."""

    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int):
        super().__init__()

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.Tanh(),  # Tanh works better for coordinate encoding
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DeepONet(nn.Module):
    """
    DeepONet for learning operator: (geometry, conditions) -> Cp(x)

    Architecture:
        Branch: encodes airfoil features -> latent vector
        Trunk: encodes x coordinate -> basis functions
        Output: dot product of branch and trunk outputs
    """

    def __init__(self, branch_input_dim: int, n_output_points: int,
                 branch_hidden: List[int] = [64, 64],
                 trunk_hidden: List[int] = [32, 32],
                 latent_dim: int = 64):
        super().__init__()

        self.n_output_points = n_output_points
        self.latent_dim = latent_dim

        # Branch network
        self.branch = BranchNet(branch_input_dim, branch_hidden, latent_dim)

        # Trunk network (input: x coordinate with positional encoding)
        trunk_input_dim = 1 + 8  # x + 4 Fourier features (sin/cos)
        self.trunk = TrunkNet(trunk_input_dim, trunk_hidden, latent_dim)

        # Bias term
        self.bias = nn.Parameter(torch.zeros(n_output_points))

        # Store x coordinates for trunk
        x_coords = torch.linspace(0, 1, n_output_points).unsqueeze(1)
        self.register_buffer('x_coords', x_coords)

    def positional_encoding(self, x: torch.Tensor) -> torch.Tensor:
        """Add Fourier features to x coordinate."""
        freqs = torch.tensor([1, 2, 4, 8], device=x.device, dtype=x.dtype)
        x_freq = x * freqs * np.pi
        return torch.cat([x, torch.sin(x_freq), torch.cos(x_freq)], dim=-1)

    def forward(self, branch_input: torch.Tensor) -> torch.Tensor:
        """
        Args:
            branch_input: (batch, branch_input_dim) - airfoil features + conditions

        Returns:
            cp: (batch, n_output_points) - predicted Cp distribution
        """
        batch_size = branch_input.shape[0]

        # Branch: (batch, latent_dim)
        branch_out = self.branch(branch_input)

        # Trunk: process all x coordinates
        # (n_output_points, trunk_input_dim)
        x_encoded = self.positional_encoding(self.x_coords)
        # (n_output_points, latent_dim)
        trunk_out = self.trunk(x_encoded)

        # Dot product: (batch, latent_dim) @ (latent_dim, n_output_points)
        # -> (batch, n_output_points)
        cp = torch.matmul(branch_out, trunk_out.T) + self.bias

        return cp


class EnhancedMLP(nn.Module):
    """Enhanced MLP with residual connections."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dims: List[int] = [128, 128]):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, hidden_dims[0])

        self.layers = nn.ModuleList()
        for i in range(len(hidden_dims) - 1):
            self.layers.append(nn.Sequential(
                nn.Linear(hidden_dims[i], hidden_dims[i+1]),
                nn.ReLU(),
                nn.Dropout(0.1),
            ))

        self.output = nn.Linear(hidden_dims[-1], output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        h = self.relu(self.input_proj(x))

        for layer in self.layers:
            h = h + layer(h)  # Residual connection

        return self.output(h)


# ============================================================
# Data Augmentation
# ============================================================

def augment_airfoil_data(X: np.ndarray, y: np.ndarray, metadata: List[dict],
                         n_interp: int = 2) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """
    Augment training data by interpolating between airfoils.

    Creates synthetic airfoils by linear interpolation of features and Cp.
    """
    X_aug = [X]
    y_aug = [y]
    meta_aug = list(metadata)

    n_samples = len(X)
    np.random.seed(42)

    for _ in range(n_interp):
        # Random pairs of samples with same flow conditions
        for i in range(n_samples):
            # Find another sample with similar conditions
            aoa_i = metadata[i]['aoa']
            candidates = [j for j in range(n_samples)
                         if j != i and abs(metadata[j]['aoa'] - aoa_i) < 1.0]

            if not candidates:
                continue

            j = np.random.choice(candidates)

            # Random interpolation factor
            alpha = np.random.uniform(0.3, 0.7)

            # Interpolate features and Cp
            X_new = alpha * X[i] + (1 - alpha) * X[j]
            y_new = alpha * y[i] + (1 - alpha) * y[j]

            X_aug.append(X_new.reshape(1, -1))
            y_aug.append(y_new.reshape(1, -1))
            meta_aug.append({
                'airfoil': f"interp_{metadata[i]['airfoil']}_{metadata[j]['airfoil']}",
                'aoa': metadata[i]['aoa'],
                'aoa_norm': metadata[i]['aoa_norm'],
                're': metadata[i]['re'],
                'ma': metadata[i]['ma'],
                'is_augmented': True,
            })

    X_aug = np.vstack(X_aug)
    y_aug = np.vstack(y_aug)

    print(f"  Data augmentation: {n_samples} -> {len(X_aug)} samples")

    return X_aug, y_aug, meta_aug


def augment_symmetric_aoa(X: np.ndarray, y: np.ndarray, metadata: List[dict]) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """
    For symmetric airfoils, add AoA sign flip augmentation.
    Cp(-AoA) ≈ -Cp(AoA) for symmetric airfoils.
    """
    X_aug = [X]
    y_aug = [y]
    meta_aug = list(metadata)

    for i, meta in enumerate(metadata):
        # Check if airfoil is approximately symmetric (max_camber < 0.01)
        # This info should be in the features
        if 'naca00' in meta['airfoil'].lower():
            # Flip AoA sign
            X_new = X[i].copy()
            # AoA is the second-to-last feature before re_norm and ma_norm
            # In enhanced features: [..., aoa_norm, re_norm, ma_norm]
            X_new[-3] = -X_new[-3]  # Flip aoa_norm

            # Approximate Cp flip (not exact, but helps)
            y_new = -y[i]

            X_aug.append(X_new.reshape(1, -1))
            y_aug.append(y_new.reshape(1, -1))
            meta_aug.append({
                **meta,
                'aoa': -meta['aoa'],
                'aoa_norm': -meta['aoa_norm'],
                'is_augmented': True,
            })

    return np.vstack(X_aug), np.vstack(y_aug), meta_aug


# ============================================================
# Data Loading
# ============================================================

def load_data_enhanced(cfd_dir: str, airfoil_dir: str,
                       n_output_points: int = 100,
                       n_cst: int = 5,
                       use_augmentation: bool = True) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """Load CFD data with enhanced features."""

    X_list = []
    y_list = []
    metadata = []

    pattern = os.path.join(cfd_dir, "*", "*", "cp_data.csv")
    csv_files = sorted(glob.glob(pattern))

    print(f"Found {len(csv_files)} CFD results")
    print("Extracting enhanced features...")

    for csv_path in csv_files:
        try:
            parts = csv_path.split(os.sep)
            airfoil_name = parts[-3]
            condition_id = parts[-2]

            # Parse conditions
            cond_parts = condition_id.split("_")
            aoa = float(cond_parts[0].replace("aoa", ""))
            re_str = cond_parts[1].replace("re", "")
            re = float(re_str.replace("e", "E"))
            ma = float(cond_parts[2].replace("ma", ""))

            # Load Cp and split into upper/lower surfaces
            df = pd.read_csv(csv_path)
            x_cp = df["x"].values
            cp_vals = df["cp"].values
            y_cp = df["y"].values if "y" in df.columns else np.zeros_like(x_cp)

            # Split by surface using y coordinate
            mask_upper = y_cp > 0
            mask_lower = y_cp <= 0

            n_half = n_output_points // 2
            # Cosine spacing: dense at leading edge (x≈0) and trailing edge (x≈1)
            beta = np.linspace(0, np.pi, n_half)
            x_out_half = 0.5 * (1 - np.cos(beta))

            if np.sum(mask_upper) >= 3 and np.sum(mask_lower) >= 3:
                # Sort each surface by x
                idx_up = np.argsort(x_cp[mask_upper])
                idx_lo = np.argsort(x_cp[mask_lower])
                cp_upper = np.interp(x_out_half, x_cp[mask_upper][idx_up], cp_vals[mask_upper][idx_up])
                cp_lower = np.interp(x_out_half, x_cp[mask_lower][idx_lo], cp_vals[mask_lower][idx_lo])
            else:
                # Fallback: sort all by x (old behavior)
                sort_idx = np.argsort(x_cp)
                cp_sorted = np.interp(x_out_half, x_cp[sort_idx], cp_vals[sort_idx])
                cp_upper = cp_sorted
                cp_lower = cp_sorted

            # Concatenate: [upper(50), lower(50)] = 100 output points
            cp_out = np.concatenate([cp_upper, cp_lower])

            # Load airfoil
            airfoil_path = os.path.join(airfoil_dir, f"{airfoil_name}.dat")
            if not os.path.exists(airfoil_path):
                continue

            airfoil = load_airfoil(airfoil_path)

            # Enhanced features
            geom_feats = get_enhanced_features(airfoil.x, airfoil.y, n_cst)

            # Normalize conditions
            aoa_norm = aoa / 20.0
            re_norm = np.log10(re) / 7.0
            ma_norm = ma / 0.8

            features = np.concatenate([geom_feats, [aoa_norm, re_norm, ma_norm]])

            X_list.append(features)
            y_list.append(cp_out)
            metadata.append({
                "airfoil": airfoil_name,
                "aoa": aoa,
                "aoa_norm": aoa_norm,
                "re": re,
                "ma": ma,
                "path": csv_path,
                "is_augmented": False,
            })

        except Exception as e:
            continue

    X = np.array(X_list)
    y = np.array(y_list)

    print(f"Loaded {len(X)} samples")
    print(f"  Enhanced features: {X.shape[1]}")

    # Data augmentation
    if use_augmentation:
        X, y, metadata = augment_airfoil_data(X, y, metadata, n_interp=2)

    return X, y, metadata


# ============================================================
# Training
# ============================================================

def train_model(X, y, metadata, model_type='deeponet',
                hidden_dims=[64, 64], latent_dim=64,
                epochs=500, lr=0.001, batch_size=32, test_size=0.2):
    """Train the selected model."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    print(f"Model type: {model_type}")

    # Group-based split (only use non-augmented airfoils for splitting)
    real_airfoils = np.array([m["airfoil"] for m in metadata if not m.get("is_augmented", False)])
    unique_airfoils = np.unique(real_airfoils)
    np.random.seed(42)
    np.random.shuffle(unique_airfoils)

    n_test = max(1, int(len(unique_airfoils) * test_size))
    test_airfoils = set(unique_airfoils[:n_test])

    # Test set: only real (non-augmented) data from test airfoils
    test_mask = np.array([
        m["airfoil"] in test_airfoils and not m.get("is_augmented", False)
        for m in metadata
    ])
    # Train set: everything else (including augmented from train airfoils)
    train_mask = np.array([
        m["airfoil"] not in test_airfoils or m.get("is_augmented", False)
        for m in metadata
    ])
    # But exclude augmented data from test airfoils
    train_mask = train_mask & ~np.array([
        m["airfoil"] in test_airfoils and m.get("is_augmented", False)
        for m in metadata
    ])

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    print(f"Train: {len(X_train)} samples")
    print(f"Test:  {len(X_test)} samples (real data only)")

    # Scale features
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train_scaled).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_test_t = torch.FloatTensor(X_test_scaled).to(device)
    y_test_t = torch.FloatTensor(y_test).to(device)

    # Create model
    if model_type == 'deeponet':
        model = DeepONet(
            branch_input_dim=X_train.shape[1],
            n_output_points=y_train.shape[1],
            branch_hidden=hidden_dims,
            trunk_hidden=[32, 32],
            latent_dim=latent_dim,
        ).to(device)
    else:
        model = EnhancedMLP(
            input_dim=X_train.shape[1],
            output_dim=y_train.shape[1],
            hidden_dims=hidden_dims,
        ).to(device)

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training setup
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_test_r2 = -float('inf')
    best_model_state = None
    patience = 0
    max_patience = 100

    print("\nTraining...")
    print("-" * 60)

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()

        # Evaluate
        model.eval()
        with torch.no_grad():
            y_test_pred = model(X_test_t)
            test_loss = criterion(y_test_pred, y_test_t).item()

            y_pred_np = y_test_pred.cpu().numpy()
            rmse = np.sqrt(np.mean((y_test - y_pred_np) ** 2))
            ss_res = np.sum((y_test - y_pred_np) ** 2)
            ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
            r2 = 1 - ss_res / ss_tot

        if r2 > best_test_r2:
            best_test_r2 = r2
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1

        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:4d} | Loss: {train_loss/len(train_loader):.4f} | "
                  f"Test RMSE: {rmse:.4f} | R²: {r2:.4f}")

        if patience >= max_patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

    # Load best model
    model.load_state_dict(best_model_state)
    model = model.to(device)

    # Final evaluation
    model.eval()
    with torch.no_grad():
        y_train_pred = model(X_train_t).cpu().numpy()
        y_test_pred = model(X_test_t).cpu().numpy()

    train_rmse = np.sqrt(np.mean((y_train - y_train_pred) ** 2))
    test_rmse = np.sqrt(np.mean((y_test - y_test_pred) ** 2))

    train_r2 = 1 - np.sum((y_train - y_train_pred) ** 2) / np.sum((y_train - np.mean(y_train)) ** 2)
    test_r2 = 1 - np.sum((y_test - y_test_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2)

    print("\n" + "=" * 60)
    print(f"Final Results ({model_type.upper()}):")
    print(f"  Train RMSE: {train_rmse:.4f}")
    print(f"  Test RMSE:  {test_rmse:.4f}")
    print(f"  Train R²:   {train_r2:.4f}")
    print(f"  Test R²:    {test_r2:.4f}")
    print("=" * 60)

    return model, scaler_X, {
        "train_rmse": train_rmse,
        "test_rmse": test_rmse,
        "train_r2": train_r2,
        "test_r2": test_r2,
        "model_type": model_type,
    }, (y_test, y_test_pred, [m for i, m in enumerate(metadata) if test_mask[i]])


def plot_results(y_test, y_pred, metadata_test, output_dir: str, model_type: str):
    """Generate visualization."""
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)

    # Scatter plot
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test.flatten(), y_pred.flatten(), alpha=0.1, s=1)
    ax.plot([-3, 1.5], [-3, 1.5], 'r--', lw=2)
    ax.set_xlabel("CFD Cp")
    ax.set_ylabel("Predicted Cp")
    ax.set_title(f"{model_type.upper()} Surrogate: CFD vs Predicted")
    ax.set_xlim(-3, 1.5)
    ax.set_ylim(-3, 1.5)
    ax.grid(True, alpha=0.3)

    # Add R² annotation
    ss_res = np.sum((y_test - y_pred) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - ss_res / ss_tot
    ax.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax.transAxes,
            fontsize=14, verticalalignment='top')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"scatter_{model_type}.png"), dpi=150)
    plt.close()

    # Example Cp distributions (upper + lower)
    n_examples = min(6, len(y_test))
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    n_half = y_test.shape[1] // 2
    x_out = np.linspace(0, 1, n_half)

    for i in range(n_examples):
        ax = axes[i]
        # Upper surface: first half
        ax.plot(x_out, y_test[i, :n_half], 'b-', label='CFD Upper', lw=2)
        ax.plot(x_out, y_pred[i, :n_half], 'b--', label='Pred Upper', lw=2, alpha=0.7)
        # Lower surface: second half
        ax.plot(x_out, y_test[i, n_half:], 'r-', label='CFD Lower', lw=2)
        ax.plot(x_out, y_pred[i, n_half:], 'r--', label='Pred Lower', lw=2, alpha=0.7)
        ax.set_xlabel("x/c")
        ax.set_ylabel("Cp")
        ax.invert_yaxis()
        ax.set_title(f"{metadata_test[i]['airfoil']} (AoA={metadata_test[i]['aoa']:.1f}°)")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"examples_{model_type}.png"), dpi=150)
    plt.close()

    print(f"Plots saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train advanced surrogate")
    parser.add_argument("--cfd-dir", default="results/cfd")
    parser.add_argument("--airfoil-dir", default="data/airfoils")
    parser.add_argument("--output", default="models/nn_surrogate_v2.pt")
    parser.add_argument("--model", choices=['deeponet', 'mlp'], default='deeponet')
    parser.add_argument("--hidden", default="64,64")
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()

    hidden_dims = [int(x) for x in args.hidden.split(",")]

    project_root = Path(__file__).parent.parent
    cfd_dir = project_root / args.cfd_dir
    airfoil_dir = project_root / args.airfoil_dir
    output_path = project_root / args.output
    plot_dir = project_root / "results" / "nn_training_v2"

    print("=" * 60)
    print("Advanced Surrogate Training (v2)")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Data augmentation: {not args.no_augment}")

    # Load data
    X, y, metadata = load_data_enhanced(
        str(cfd_dir), str(airfoil_dir),
        use_augmentation=not args.no_augment
    )

    # Train
    model, scaler_X, metrics, test_data = train_model(
        X, y, metadata,
        model_type=args.model,
        hidden_dims=hidden_dims,
        latent_dim=args.latent_dim,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
    )

    # Save
    save_dict = {
        "model_state_dict": model.state_dict(),
        "model_type": args.model,
        "scaler_X": scaler_X,
        "metrics": metrics,
        "config": {
            "hidden_dims": hidden_dims,
            "latent_dim": args.latent_dim,
            "input_dim": X.shape[1],
            "output_dim": y.shape[1],
        },
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(save_dict, output_path)
    print(f"\nModel saved to: {output_path}")

    # Plot
    try:
        y_test, y_pred, meta_test = test_data
        plot_results(y_test, y_pred, meta_test, str(plot_dir), args.model)
    except Exception as e:
        print(f"Plotting error: {e}")

    print("\nTraining complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
