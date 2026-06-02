"""
Neural network surrogate model for airfoil analysis.

This module provides a data-driven approach to predict airfoil Cp
distributions by training on CFD simulation data.
"""

import numpy as np
import os
import pickle
from pathlib import Path
from typing import Optional, Tuple, List
from .base import PredictionModel, PredictionResult


# Default model path
DEFAULT_MODEL_PATH = Path(__file__).parent.parent.parent / "models" / "nn_surrogate.pkl"


class NeuralNetworkModel(PredictionModel):
    """
    Neural network surrogate model for airfoil Cp prediction.

    Uses sklearn MLPRegressor trained on CFD data.
    Features: airfoil geometry (200 coords) + flow conditions (3)
    Target: Cp distribution (100 points)
    """

    model_type = "neural"

    def __init__(
        self,
        model_path: Optional[str] = None,
        n_output_points: int = 100,
    ):
        """
        Initialize neural network model.

        Args:
            model_path: Path to trained model (None uses default)
            n_output_points: Number of output Cp points
        """
        if model_path is None:
            model_path = str(DEFAULT_MODEL_PATH)

        self.model_path = model_path
        self.n_output_points = n_output_points
        self.model = None
        self.scaler_X = None
        self.scaler_y = None
        self.pca = None
        self.is_trained = False

        if os.path.exists(model_path):
            self._load_model(model_path)

    def predict(
        self,
        x: np.ndarray,
        y: np.ndarray,
        aoa_deg: float,
        re: float = 3e6,
        ma: float = 0.0,
    ) -> PredictionResult:
        """
        Predict Cp distribution using neural network.

        Args:
            x: x/c coordinates of airfoil surface
            y: y/c coordinates of airfoil surface
            aoa_deg: Angle of attack in degrees
            re: Reynolds number
            ma: Mach number

        Returns:
            PredictionResult with predicted Cp distribution
        """
        if not self.is_trained:
            return self._fallback_prediction(x, y, aoa_deg, re, ma)

        # Prepare input features
        features = self._prepare_features(x, y, aoa_deg, re, ma)

        # Run inference
        cp_pred = self._inference(features)

        # Generate output x coordinates (uniform spacing)
        x_out = np.linspace(0, 1, self.n_output_points)
        y_out = np.interp(x_out, x, y)

        return PredictionResult(
            x=x_out,
            y=y_out,
            cp=cp_pred,
            cl=self._estimate_cl(x_out, cp_pred),
            cd=None,  # Neural model may not predict Cd
            cm=None,
            model_type=self.model_type,
            converged=True,
            message="Neural network prediction",
        )

    def _fallback_prediction(
        self,
        x: np.ndarray,
        y: np.ndarray,
        aoa_deg: float,
        re: float,
        ma: float,
    ) -> PredictionResult:
        """Return a placeholder result when model is not trained."""
        return PredictionResult(
            x=x,
            y=y,
            cp=np.zeros_like(x),
            cl=None,
            cd=None,
            cm=None,
            model_type=self.model_type,
            converged=False,
            message="Neural network model not trained",
        )

    def _prepare_features(
        self,
        x: np.ndarray,
        y: np.ndarray,
        aoa_deg: float,
        re: float,
        ma: float,
    ) -> np.ndarray:
        """Prepare input features for the neural network."""
        # Resample geometry to fixed size using arc length
        n_geom = 100
        t = np.linspace(0, 1, n_geom)
        s = np.cumsum(np.sqrt(np.diff(x)**2 + np.diff(y)**2))
        s = np.concatenate([[0], s])
        if s[-1] > 0:
            s = s / s[-1]
        x_resamp = np.interp(t, s, x)
        y_resamp = np.interp(t, s, y)

        # Normalize conditions
        aoa_norm = aoa_deg / 20.0
        re_norm = np.log10(re) / 7.0
        ma_norm = ma / 0.8

        # Concatenate features
        features = np.concatenate([
            x_resamp, y_resamp,
            [aoa_norm, re_norm, ma_norm]
        ])
        return features

    def _inference(self, features: np.ndarray) -> np.ndarray:
        """Run neural network inference."""
        if self.model is None:
            raise RuntimeError("Model not loaded")

        # Scale features
        features_scaled = self.scaler_X.transform(features.reshape(1, -1))

        # Apply PCA if available
        if self.pca is not None:
            features_scaled = self.pca.transform(features_scaled)

        # Predict
        cp_scaled = self.model.predict(features_scaled)

        # Inverse scale
        cp = self.scaler_y.inverse_transform(cp_scaled)
        return cp.flatten()

    def _estimate_cl(self, x: np.ndarray, cp: np.ndarray) -> Optional[float]:
        """Estimate lift coefficient from Cp distribution."""
        try:
            # Use trapezoid (numpy 2.0+) or trapz (numpy 1.x)
            trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
            if trapz_fn is None:
                return None
            cl = -trapz_fn(cp, x)
            return float(cl)
        except Exception:
            return None

    def _load_model(self, model_path: str) -> None:
        """Load trained sklearn model from pickle file."""
        try:
            with open(model_path, "rb") as f:
                data = pickle.load(f)
            self.model = data["model"]
            self.scaler_X = data["scaler_X"]
            self.scaler_y = data["scaler_y"]
            self.pca = data.get("pca")
            self.n_output_points = data.get("n_output_points", 100)
            self.is_trained = True
        except Exception as e:
            print(f"Failed to load model: {e}")
            self.is_trained = False

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
    ) -> dict:
        """
        Train the neural network model.

        Args:
            X_train: Training features (n_samples, n_features)
            y_train: Training targets (n_samples, n_output_points)
            X_val: Validation features
            y_val: Validation targets
            epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Optimizer learning rate

        Returns:
            Training history dict with loss curves
        """
        # Placeholder: actual training would use PyTorch/TensorFlow
        raise NotImplementedError(
            "Training requires PyTorch/TensorFlow. "
            "Use train_neural_model() function instead."
        )

    def save(self, model_path: str) -> None:
        """Save trained model weights."""
        if not self.is_trained:
            raise RuntimeError("Cannot save untrained model")
        # Placeholder: actual saving would depend on framework
        pass


def prepare_training_data(
    cfd_results_dir: str,
    n_output_points: int = 100,
) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """
    Prepare training data from CFD simulation results.

    Args:
        cfd_results_dir: Path to results/cfd/ directory
        n_output_points: Number of output points for Cp

    Returns:
        X: Feature array (n_samples, n_features)
        y: Target array (n_samples, n_output_points)
        metadata: List of dicts with sample info
    """
    import glob
    import pandas as pd

    X_list = []
    y_list = []
    metadata = []

    # Find all cp_data.csv files
    pattern = os.path.join(cfd_results_dir, "*", "*", "cp_data.csv")
    csv_files = glob.glob(pattern)

    for csv_path in csv_files:
        try:
            # Parse condition from path
            parts = csv_path.split(os.sep)
            airfoil = parts[-3]
            condition_id = parts[-2]

            # Parse condition_id: aoa3.86_re3.0e6_ma0.5
            cond_parts = condition_id.split("_")
            aoa = float(cond_parts[0].replace("aoa", ""))
            re_str = cond_parts[1].replace("re", "")
            re = float(re_str.replace("e", "E"))
            ma = float(cond_parts[2].replace("ma", ""))

            # Load Cp data
            df = pd.read_csv(csv_path)
            x = df["x"].values
            cp = df["cp"].values

            # Resample to fixed output points
            x_out = np.linspace(0, 1, n_output_points)
            cp_out = np.interp(x_out, x, cp)

            # Load airfoil geometry
            airfoil_path = os.path.join(
                os.path.dirname(cfd_results_dir).replace("results", "data"),
                "airfoils", f"{airfoil}.dat"
            )
            if os.path.exists(airfoil_path):
                data = np.loadtxt(airfoil_path, skiprows=1)
                x_af, y_af = data[:, 0], data[:, 1]
            else:
                continue  # Skip if geometry not found

            # Prepare features
            n_geom = 100
            t = np.linspace(0, 1, n_geom)
            s = np.cumsum(np.sqrt(np.diff(x_af)**2 + np.diff(y_af)**2))
            s = np.concatenate([[0], s]) / s[-1]
            x_resamp = np.interp(t, s, x_af)
            y_resamp = np.interp(t, s, y_af)

            features = np.concatenate([
                x_resamp, y_resamp,
                [aoa / 20.0, np.log10(re) / 7.0, ma / 0.8]
            ])

            X_list.append(features)
            y_list.append(cp_out)
            metadata.append({
                "airfoil": airfoil,
                "aoa": aoa,
                "re": re,
                "ma": ma,
                "path": csv_path,
            })

        except Exception as e:
            print(f"Error processing {csv_path}: {e}")
            continue

    if not X_list:
        raise ValueError("No valid training data found")

    X = np.array(X_list)
    y = np.array(y_list)

    return X, y, metadata


def train_neural_model(
    cfd_results_dir: str,
    output_path: str,
    architecture: str = "mlp",
    epochs: int = 100,
    validation_split: float = 0.2,
) -> dict:
    """
    Train a neural network surrogate model on CFD data.

    This is a standalone training function that can be run as a script.

    Args:
        cfd_results_dir: Path to CFD results directory
        output_path: Path to save trained model
        architecture: Network architecture
        epochs: Training epochs
        validation_split: Fraction for validation

    Returns:
        Training history and metrics
    """
    # This would contain actual PyTorch/TensorFlow training code
    # For now, return a placeholder
    raise NotImplementedError(
        "Neural network training requires additional setup. "
        "See scripts/train_surrogate.py for implementation."
    )
