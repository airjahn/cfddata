#!/usr/bin/env python3
"""
Train neural network surrogate with CST parameterization and physics constraints.

Improvements over basic training:
1. CST parameterization: 12 features vs 200 coordinates
2. Physics-Informed loss: Cl consistency, Cp smoothness, boundary conditions

Usage:
    python scripts/train_surrogate_pinn.py
    python scripts/train_surrogate_pinn.py --epochs 500 --physics-weight 0.1
"""

import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
import pickle
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.geometry import load_airfoil
from core.geometry.cst import get_cst_features, cst_reconstruction_error


class PhysicsInformedNN(nn.Module):
    """
    Neural network with physics-informed architecture.

    Features:
    - Simple architecture without BatchNorm (avoids batch size issues)
    - Output suitable for Cp range [-3, 1.5]
    """

    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list = [64, 128, 64]):
        super().__init__()

        layers = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            prev_dim = h_dim

        self.features = nn.Sequential(*layers)
        self.output = nn.Linear(prev_dim, output_dim)
        self.input_dim = input_dim

        # Initialize weights using Xavier
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.features(x)
        cp = self.output(h)
        return cp


class PhysicsLoss(nn.Module):
    """
    Physics-informed loss function with multiple constraints.

    Components:
    1. Data loss: MSE between predicted and true Cp
    2. Smoothness loss: Penalize non-smooth Cp distributions
    3. Cl consistency: Predicted Cl should match thin airfoil theory estimate
    4. Boundary conditions: Cp at TE should approach stagnation
    """

    def __init__(self, physics_weight: float = 0.1, smoothness_weight: float = 0.05,
                 cl_weight: float = 0.05, bc_weight: float = 0.02):
        super().__init__()
        self.physics_weight = physics_weight
        self.smoothness_weight = smoothness_weight
        self.cl_weight = cl_weight
        self.bc_weight = bc_weight
        self.mse = nn.MSELoss()

    def forward(self, cp_pred, cp_true, aoa_norm=None, x_coords=None):
        # 1. Data loss
        data_loss = self.mse(cp_pred, cp_true)

        # 2. Smoothness loss (penalize second derivative)
        if cp_pred.shape[1] > 2:
            # Second order differences
            d2_cp = cp_pred[:, 2:] - 2 * cp_pred[:, 1:-1] + cp_pred[:, :-2]
            smoothness_loss = torch.mean(d2_cp ** 2)
        else:
            smoothness_loss = torch.tensor(0.0, device=cp_pred.device)

        # 3. Cl consistency loss
        # Cl ≈ -∫Cp dx ≈ 2π * α (thin airfoil theory)
        if aoa_norm is not None and x_coords is not None:
            # aoa_norm is normalized by 20 degrees
            aoa_rad = aoa_norm * 20 * np.pi / 180
            cl_theory = 2 * np.pi * aoa_rad  # Thin airfoil Cl

            # Numerical integration of Cp
            dx = x_coords[1] - x_coords[0]
            cl_pred = -torch.sum(cp_pred, dim=1) * dx

            cl_loss = self.mse(cl_pred, torch.tensor(cl_theory, device=cp_pred.device).expand_as(cl_pred))
        else:
            cl_loss = torch.tensor(0.0, device=cp_pred.device)

        # 4. Boundary condition loss (TE Cp should be near 0-0.5 for typical airfoils)
        # Penalize extreme values at trailing edge
        te_cp = cp_pred[:, -1]  # Last point (TE)
        bc_loss = torch.mean(torch.relu(te_cp - 0.8) ** 2 + torch.relu(-te_cp - 0.5) ** 2)

        # Total loss
        total_loss = (data_loss +
                      self.smoothness_weight * smoothness_loss +
                      self.cl_weight * cl_loss +
                      self.bc_weight * bc_loss)

        return total_loss, {
            'data': data_loss.item(),
            'smoothness': smoothness_loss.item(),
            'cl': cl_loss.item() if isinstance(cl_loss, torch.Tensor) else cl_loss,
            'bc': bc_loss.item(),
        }


def load_cfd_data_cst(cfd_dir: str, airfoil_dir: str, n_output_points: int = 100, n_cst: int = 5):
    """
    Load CFD data with CST parameterization.

    Features: [cst_upper(5), cst_lower(5), dz_te(2), aoa_norm, re_norm, ma_norm] = 15 features
    """
    X_list = []
    y_list = []
    metadata = []

    pattern = os.path.join(cfd_dir, "*", "*", "cp_data.csv")
    csv_files = sorted(glob.glob(pattern))

    print(f"Found {len(csv_files)} CFD results")
    print("Extracting CST features...")

    cst_errors = []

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

            # Load Cp data
            df = pd.read_csv(csv_path)
            x_cp = df["x"].values
            cp = df["cp"].values

            sort_idx = np.argsort(x_cp)
            x_cp = x_cp[sort_idx]
            cp = cp[sort_idx]

            # Resample Cp to uniform x
            x_out = np.linspace(0, 1, n_output_points)
            cp_out = np.interp(x_out, x_cp, cp)

            # Load airfoil and compute CST features
            airfoil_path = os.path.join(airfoil_dir, f"{airfoil_name}.dat")
            if not os.path.exists(airfoil_path):
                continue

            airfoil = load_airfoil(airfoil_path)
            cst_feats = get_cst_features(airfoil.x, airfoil.y, n_coeffs=n_cst)

            # Check reconstruction error
            recon_err = cst_reconstruction_error(airfoil.x, airfoil.y, n_cst)
            cst_errors.append(recon_err)

            # Normalize conditions
            aoa_norm = aoa / 20.0
            re_norm = np.log10(re) / 7.0
            ma_norm = ma / 0.8

            # Concatenate features: CST (12) + conditions (3) = 15 features
            features = np.concatenate([cst_feats, [aoa_norm, re_norm, ma_norm]])

            X_list.append(features)
            y_list.append(cp_out)
            metadata.append({
                "airfoil": airfoil_name,
                "aoa": aoa,
                "aoa_norm": aoa_norm,
                "re": re,
                "ma": ma,
                "path": csv_path,
            })

        except Exception as e:
            print(f"  Error processing {csv_path}: {e}")
            continue

    if not X_list:
        raise ValueError("No valid training data found")

    X = np.array(X_list)
    y = np.array(y_list)

    print(f"\nLoaded {len(X)} samples")
    print(f"  CST features: {X.shape[1]} (vs 203 for raw coordinates)")
    print(f"  Output Cp points: {y.shape[1]}")
    print(f"  CST reconstruction RMSE: {np.mean(cst_errors):.6f} (max: {np.max(cst_errors):.6f})")

    return X, y, metadata


def train_pinn(X, y, metadata, hidden_dims=[64, 128, 64], epochs=500,
               physics_weight=0.1, lr=0.001, batch_size=32, test_size=0.2):
    """Train physics-informed neural network."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")

    # Group-based split by airfoil
    airfoils = np.array([m["airfoil"] for m in metadata])
    unique_airfoils = np.unique(airfoils)
    np.random.seed(42)
    np.random.shuffle(unique_airfoils)

    n_test = max(1, int(len(unique_airfoils) * test_size))
    test_airfoils = set(unique_airfoils[:n_test])
    train_airfoils = set(unique_airfoils[n_test:])

    train_mask = np.array([m["airfoil"] in train_airfoils for m in metadata])
    test_mask = ~train_mask

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]
    meta_train = [m for i, m in enumerate(metadata) if train_mask[i]]
    meta_test = [m for i, m in enumerate(metadata) if test_mask[i]]

    print(f"Train: {len(X_train)} samples ({len(train_airfoils)} airfoils)")
    print(f"Test:  {len(X_test)} samples ({len(test_airfoils)} airfoils)")

    # Scale features (not targets - Cp has physical meaning)
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train_scaled).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_test_t = torch.FloatTensor(X_test_scaled).to(device)
    y_test_t = torch.FloatTensor(y_test).to(device)

    # Extract AoA for physics loss
    aoa_train = np.array([m["aoa_norm"] for m in meta_train])
    aoa_train_t = torch.FloatTensor(aoa_train).to(device)

    # x coordinates for Cl integration
    x_coords = np.linspace(0, 1, y_train.shape[1])

    # Create data loader
    train_dataset = TensorDataset(X_train_t, y_train_t, aoa_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    # Create model
    model = PhysicsInformedNN(X_train.shape[1], y_train.shape[1], hidden_dims).to(device)
    print(f"\nModel architecture: {hidden_dims}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss and optimizer
    criterion = PhysicsLoss(physics_weight=physics_weight)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=30, factor=0.5)

    # Training loop
    best_test_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    max_patience = 100

    print(f"\nTraining with physics_weight={physics_weight}")
    print("-" * 60)

    for epoch in range(epochs):
        model.train()
        train_losses = []

        for X_batch, y_batch, aoa_batch in train_loader:
            optimizer.zero_grad()
            cp_pred = model(X_batch)
            loss, loss_dict = criterion(cp_pred, y_batch, aoa_batch.numpy(), x_coords)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # Validation
        model.eval()
        with torch.no_grad():
            cp_test_pred = model(X_test_t)
            test_loss, test_loss_dict = criterion(cp_test_pred, y_test_t)

            # Compute metrics
            cp_pred_np = cp_test_pred.cpu().numpy()
            rmse = np.sqrt(np.mean((y_test - cp_pred_np) ** 2))

            # R² score
            ss_res = np.sum((y_test - cp_pred_np) ** 2)
            ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
            r2 = 1 - ss_res / ss_tot

        scheduler.step(test_loss)

        # Early stopping
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:4d} | Train: {np.mean(train_losses):.4f} | "
                  f"Test: {test_loss:.4f} | RMSE: {rmse:.4f} | R²: {r2:.4f}")

        if patience_counter >= max_patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

    # Load best model
    model.load_state_dict(best_model_state)

    # Final evaluation
    model.eval()
    with torch.no_grad():
        cp_train_pred = model(X_train_t).cpu().numpy()
        cp_test_pred = model(X_test_t).cpu().numpy()

    train_rmse = np.sqrt(np.mean((y_train - cp_train_pred) ** 2))
    test_rmse = np.sqrt(np.mean((y_test - cp_test_pred) ** 2))

    ss_res_train = np.sum((y_train - cp_train_pred) ** 2)
    ss_tot_train = np.sum((y_train - np.mean(y_train)) ** 2)
    train_r2 = 1 - ss_res_train / ss_tot_train

    ss_res_test = np.sum((y_test - cp_test_pred) ** 2)
    ss_tot_test = np.sum((y_test - np.mean(y_test)) ** 2)
    test_r2 = 1 - ss_res_test / ss_tot_test

    print("\n" + "=" * 60)
    print("Final Results (CST + PINN):")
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
        "hidden_dims": hidden_dims,
        "physics_weight": physics_weight,
    }


def save_model(model, scaler_X, metrics, output_path: str):
    """Save PyTorch model and scalers."""
    save_dict = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "input_dim": model.input_dim,
            "output_dim": model.output.out_features,
            "hidden_dims": metrics["hidden_dims"],
        },
        "scaler_X": scaler_X,
        "metrics": metrics,
        "model_type": "pinn_cst",
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(save_dict, output_path)
    print(f"\nModel saved to: {output_path}")


def plot_results(y_test, y_pred, metadata_test, output_dir: str):
    """Generate visualization of model performance."""
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)

    # Scatter plot
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test.flatten(), y_pred.flatten(), alpha=0.1, s=1)
    ax.plot([-3, 1.5], [-3, 1.5], 'r--', lw=2)
    ax.set_xlabel("CFD Cp")
    ax.set_ylabel("Predicted Cp")
    ax.set_title("PINN+CST Surrogate: CFD vs Predicted")
    ax.set_xlim(-3, 1.5)
    ax.set_ylim(-3, 1.5)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "scatter_pinn.png"), dpi=150)
    plt.close()

    # Example Cp distributions
    n_examples = min(6, len(y_test))
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    x_out = np.linspace(0, 1, y_test.shape[1])

    for i in range(n_examples):
        ax = axes[i]
        ax.plot(x_out, y_test[i], 'b-', label='CFD', lw=2)
        ax.plot(x_out, y_pred[i], 'r--', label='PINN', lw=2)
        ax.set_xlabel("x/c")
        ax.set_ylabel("Cp")
        ax.invert_yaxis()
        ax.set_title(f"{metadata_test[i]['airfoil']} (AoA={metadata_test[i]['aoa']:.1f}°)")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "examples_pinn.png"), dpi=150)
    plt.close()

    print(f"Plots saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train PINN surrogate with CST")
    parser.add_argument("--cfd-dir", default="results/cfd")
    parser.add_argument("--airfoil-dir", default="data/airfoils")
    parser.add_argument("--output", default="models/nn_surrogate_pinn.pt")
    parser.add_argument("--hidden", default="64,128,64")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--physics-weight", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-cst", type=int, default=5, help="CST coefficients per surface")
    args = parser.parse_args()

    hidden_dims = [int(x) for x in args.hidden.split(",")]

    project_root = Path(__file__).parent.parent
    cfd_dir = project_root / args.cfd_dir
    airfoil_dir = project_root / args.airfoil_dir
    output_path = project_root / args.output
    plot_dir = project_root / "results" / "nn_training_pinn"

    print("=" * 60)
    print("PINN + CST Surrogate Training")
    print("=" * 60)
    print(f"CFD data: {cfd_dir}")
    print(f"CST coefficients: {args.n_cst} per surface")
    print(f"Physics weight: {args.physics_weight}")

    # Load data with CST features
    X, y, metadata = load_cfd_data_cst(str(cfd_dir), str(airfoil_dir), n_cst=args.n_cst)

    # Train model
    model, scaler_X, metrics = train_pinn(
        X, y, metadata,
        hidden_dims=hidden_dims,
        epochs=args.epochs,
        physics_weight=args.physics_weight,
        lr=args.lr,
        batch_size=args.batch_size,
    )

    # Save model
    save_model(model, scaler_X, metrics, str(output_path))

    # Generate plots
    try:
        # Re-evaluate for plotting
        device = next(model.parameters()).device
        airfoils = np.array([m["airfoil"] for m in metadata])
        unique_airfoils = np.unique(airfoils)
        np.random.seed(42)
        np.random.shuffle(unique_airfoils)
        n_test = max(1, int(len(unique_airfoils) * 0.2))
        test_airfoils = set(unique_airfoils[:n_test])
        test_mask = np.array([m["airfoil"] in test_airfoils for m in metadata])

        X_test = X[test_mask]
        y_test = y[test_mask]
        meta_test = [m for i, m in enumerate(metadata) if test_mask[i]]

        X_test_scaled = scaler_X.transform(X_test)
        X_test_t = torch.FloatTensor(X_test_scaled).to(device)

        model.eval()
        with torch.no_grad():
            y_pred = model(X_test_t).cpu().numpy()

        plot_results(y_test, y_pred, meta_test, str(plot_dir))
    except ImportError:
        print("matplotlib not available, skipping plots")

    print("\nTraining complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
