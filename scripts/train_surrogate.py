#!/usr/bin/env python3
"""
Train neural network surrogate model for airfoil Cp prediction.

Uses CFD simulation results as training data to learn the mapping:
    (airfoil_geometry, flow_conditions) -> Cp_distribution

Usage:
    python scripts/train_surrogate.py
    python scripts/train_surrogate.py --epochs 200 --hidden 256,128
"""

import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.geometry import load_airfoil


def load_cfd_data(cfd_dir: str, airfoil_dir: str, n_output_points: int = 100):
    """
    Load all CFD results and corresponding airfoil geometries.

    Returns:
        X: Feature array (n_samples, n_features)
           Features: [x_geom(100), y_geom(100), aoa_norm, re_norm, ma_norm]
        y: Target array (n_samples, n_output_points)
           Target: Cp distribution resampled to uniform x
        metadata: List of dicts with sample info
    """
    X_list = []
    y_list = []
    metadata = []

    # Find all cp_data.csv files
    pattern = os.path.join(cfd_dir, "*", "*", "cp_data.csv")
    csv_files = sorted(glob.glob(pattern))

    print(f"Found {len(csv_files)} CFD results")

    for csv_path in csv_files:
        try:
            # Parse condition from path
            parts = csv_path.split(os.sep)
            airfoil_name = parts[-3]
            condition_id = parts[-2]

            # Parse condition_id: aoa3.86_re3.0e6_ma0.5
            cond_parts = condition_id.split("_")
            aoa = float(cond_parts[0].replace("aoa", ""))
            re_str = cond_parts[1].replace("re", "")
            re = float(re_str.replace("e", "E"))
            ma = float(cond_parts[2].replace("ma", ""))

            # Load Cp data
            df = pd.read_csv(csv_path)
            x_cp = df["x"].values
            cp = df["cp"].values

            # Sort by x for interpolation
            sort_idx = np.argsort(x_cp)
            x_cp = x_cp[sort_idx]
            cp = cp[sort_idx]

            # Resample to uniform x points
            x_out = np.linspace(0, 1, n_output_points)
            cp_out = np.interp(x_out, x_cp, cp)

            # Load airfoil geometry using full path
            airfoil_path = os.path.join(airfoil_dir, f"{airfoil_name}.dat")
            if not os.path.exists(airfoil_path):
                print(f"  Skipping {airfoil_name}: geometry not found")
                continue

            airfoil = load_airfoil(airfoil_path)
            x_af, y_af = airfoil.x, airfoil.y

            # Resample geometry to fixed points using arc length
            n_geom = 100
            t = np.linspace(0, 1, n_geom)
            s = np.cumsum(np.sqrt(np.diff(x_af)**2 + np.diff(y_af)**2))
            s = np.concatenate([[0], s])
            if s[-1] > 0:
                s = s / s[-1]
            else:
                continue  # Skip invalid geometry

            x_resamp = np.interp(t, s, x_af)
            y_resamp = np.interp(t, s, y_af)

            # Normalize conditions
            aoa_norm = aoa / 20.0  # Typical range [-20, 20]
            re_norm = np.log10(re) / 7.0  # log scale, Re ~ 10^6-10^7
            ma_norm = ma / 0.8  # Subsonic range [0, 0.8]

            # Concatenate features
            features = np.concatenate([
                x_resamp, y_resamp,
                [aoa_norm, re_norm, ma_norm]
            ])

            X_list.append(features)
            y_list.append(cp_out)
            metadata.append({
                "airfoil": airfoil_name,
                "aoa": aoa,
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

    print(f"Loaded {len(X)} samples")
    print(f"  Features shape: {X.shape}")
    print(f"  Targets shape: {y.shape}")

    return X, y, metadata


def train_model(
    X: np.ndarray,
    y: np.ndarray,
    metadata: list,
    hidden_layers: tuple = (256, 128, 64),
    max_iter: int = 500,
    test_size: float = 0.2,
    random_state: int = 42,
    use_pca: bool = True,
    pca_components: int = 30,
):
    """
    Train MLP regressor for Cp prediction.

    Uses group-based split to ensure all conditions for an airfoil
    are either in train or test (not mixed).

    Returns:
        model: Trained MLPRegressor
        scaler_X: StandardScaler for features
        scaler_y: StandardScaler for targets
        metrics: Dict with train/test metrics
    """
    from sklearn.decomposition import PCA
    from sklearn.model_selection import GroupShuffleSplit

    # Group-based split by airfoil
    airfoils = np.array([m["airfoil"] for m in metadata])
    unique_airfoils = np.unique(airfoils)

    np.random.seed(random_state)
    np.random.shuffle(unique_airfoils)
    n_test = max(1, int(len(unique_airfoils) * test_size))
    test_airfoils = set(unique_airfoils[:n_test])
    train_airfoils = set(unique_airfoils[n_test:])

    train_mask = np.array([m["airfoil"] in train_airfoils for m in metadata])
    test_mask = ~train_mask

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    print(f"  Train airfoils: {len(train_airfoils)}, Test airfoils: {len(test_airfoils)}")

    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")

    # Scale features and targets
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    y_train_scaled = scaler_y.fit_transform(y_train)
    y_test_scaled = scaler_y.transform(y_test)

    # Apply PCA for dimensionality reduction
    pca = None
    if use_pca and X_train_scaled.shape[1] > pca_components:
        print(f"Applying PCA: {X_train_scaled.shape[1]} -> {pca_components} features")
        pca = PCA(n_components=pca_components, random_state=random_state)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_test_pca = pca.transform(X_test_scaled)
        print(f"  Explained variance: {pca.explained_variance_ratio_.sum():.2%}")
    else:
        X_train_pca = X_train_scaled
        X_test_pca = X_test_scaled

    # Create and train model
    print(f"\nTraining MLP with hidden layers: {hidden_layers}")
    print(f"Max iterations: {max_iter}")

    model = MLPRegressor(
        hidden_layer_sizes=hidden_layers,
        activation='relu',
        solver='adam',
        alpha=0.1,  # Strong L2 regularization to prevent overfitting
        batch_size='auto',
        learning_rate='adaptive',
        learning_rate_init=0.001,
        max_iter=max_iter,
        shuffle=True,
        random_state=random_state,
        tol=1e-5,
        verbose=True,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=50,
    )

    model.fit(X_train_pca, y_train_scaled)

    # Evaluate
    y_train_pred_scaled = model.predict(X_train_pca)
    y_test_pred_scaled = model.predict(X_test_pca)

    # Inverse transform predictions
    y_train_pred = scaler_y.inverse_transform(y_train_pred_scaled)
    y_test_pred = scaler_y.inverse_transform(y_test_pred_scaled)

    # Calculate metrics
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    train_r2 = r2_score(y_train.flatten(), y_train_pred.flatten())
    test_r2 = r2_score(y_test.flatten(), y_test_pred.flatten())

    metrics = {
        "train_rmse": train_rmse,
        "test_rmse": test_rmse,
        "train_r2": train_r2,
        "test_r2": test_r2,
        "n_iter": model.n_iter_,
        "loss_curve": model.loss_curve_,
    }

    print(f"\n{'='*50}")
    print("Training Results:")
    print(f"  Train RMSE: {train_rmse:.4f}")
    print(f"  Test RMSE:  {test_rmse:.4f}")
    print(f"  Train R²:   {train_r2:.4f}")
    print(f"  Test R²:    {test_r2:.4f}")
    print(f"  Iterations: {model.n_iter_}")
    print(f"{'='*50}")

    return model, scaler_X, scaler_y, pca, metrics


def save_model(model, scaler_X, scaler_y, pca, metadata, output_path: str):
    """Save trained model and scalers."""
    save_dict = {
        "model": model,
        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
        "pca": pca,
        "metadata": metadata,
        "n_output_points": 100,
        "feature_names": ["x_geom", "y_geom", "aoa_norm", "re_norm", "ma_norm"],
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(save_dict, f)

    print(f"\nModel saved to: {output_path}")


def plot_results(y_test, y_pred, metadata_test, output_dir: str):
    """Generate visualization of model performance."""
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)

    # 1. Overall scatter plot
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test.flatten(), y_pred.flatten(), alpha=0.1, s=1)
    ax.plot([-3, 1], [-3, 1], 'r--', lw=2)
    ax.set_xlabel("CFD Cp")
    ax.set_ylabel("Predicted Cp")
    ax.set_title("Neural Network Surrogate: CFD vs Predicted")
    ax.set_xlim(-3, 1.2)
    ax.set_ylim(-3, 1.2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "scatter_all.png"), dpi=150)
    plt.close()

    # 2. Example Cp distributions
    n_examples = min(6, len(y_test))
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    x_out = np.linspace(0, 1, y_test.shape[1])

    for i in range(n_examples):
        ax = axes[i]
        ax.plot(x_out, y_test[i], 'b-', label='CFD', lw=2)
        ax.plot(x_out, y_pred[i], 'r--', label='NN', lw=2)
        ax.set_xlabel("x/c")
        ax.set_ylabel("Cp")
        ax.invert_yaxis()
        ax.set_title(f"{metadata_test[i]['airfoil']} (AoA={metadata_test[i]['aoa']:.1f}°)")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "examples.png"), dpi=150)
    plt.close()

    # 3. Loss curve
    print(f"\nPlots saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train neural network surrogate")
    parser.add_argument("--cfd-dir", default="results/cfd", help="CFD results directory")
    parser.add_argument("--airfoil-dir", default="data/airfoils", help="Airfoil data directory")
    parser.add_argument("--output", default="models/nn_surrogate.pkl", help="Output model path")
    parser.add_argument("--hidden", default="256,128,64", help="Hidden layer sizes")
    parser.add_argument("--epochs", type=int, default=500, help="Max training iterations")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test set fraction")
    args = parser.parse_args()

    # Parse hidden layers
    hidden_layers = tuple(int(x) for x in args.hidden.split(","))

    # Get absolute paths
    project_root = Path(__file__).parent.parent
    cfd_dir = project_root / args.cfd_dir
    airfoil_dir = project_root / args.airfoil_dir
    output_path = project_root / args.output
    plot_dir = project_root / "results" / "nn_training"

    print("="*60)
    print("Neural Network Surrogate Training")
    print("="*60)
    print(f"CFD data: {cfd_dir}")
    print(f"Airfoil data: {airfoil_dir}")
    print(f"Output: {output_path}")

    # Load data
    X, y, metadata = load_cfd_data(str(cfd_dir), str(airfoil_dir))

    # Train model
    model, scaler_X, scaler_y, pca, metrics = train_model(
        X, y, metadata,
        hidden_layers=hidden_layers,
        max_iter=args.epochs,
        test_size=args.test_size,
    )

    # Save model
    save_model(model, scaler_X, scaler_y, pca, {
        "hidden_layers": hidden_layers,
        "max_iter": args.epochs,
        "metrics": metrics,
    }, str(output_path))

    # Generate plots
    try:
        X_train, X_test, y_train, y_test, meta_train, meta_test = train_test_split(
            X, y, metadata, test_size=args.test_size, random_state=42
        )
        X_test_scaled = scaler_X.transform(X_test)
        if pca is not None:
            X_test_scaled = pca.transform(X_test_scaled)
        y_pred_scaled = model.predict(X_test_scaled)
        y_pred = scaler_y.inverse_transform(y_pred_scaled)
        plot_results(y_test, y_pred, meta_test, str(plot_dir))
    except ImportError:
        print("matplotlib not available, skipping plots")

    print("\nTraining complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
