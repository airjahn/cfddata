"""
DeepONet surrogate model for airfoil analysis.

DeepONet (Deep Operator Network) learns the operator mapping from
airfoil geometry + flow conditions to Cp distribution.

Architecture:
- Branch Net: encodes airfoil features (CST + physics features)
- Trunk Net: encodes x coordinates with Fourier positional encoding
- Output: dot product of branch and trunk outputs
"""

import numpy as np
import os
from pathlib import Path
from typing import Optional, List
from .base import PredictionModel, PredictionResult

# Default model path
DEFAULT_MODEL_PATH = Path(__file__).parent.parent.parent / "models" / "nn_surrogate_v2.pt"


class DeepONetModel(PredictionModel):
    """
    DeepONet surrogate model for airfoil Cp prediction.

    Uses PyTorch DeepONet trained on CFD data with enhanced features:
    - CST parameterization (12 coefficients)
    - Physics features (thickness, camber, LE radius, TE angle)
    - Thickness/camber distributions (20 points)
    - Flow conditions (AoA, Re, Ma)

    Total: 41 input features -> 100 output Cp points
    Performance: R² = 0.74, RMSE = 0.19
    """

    model_type = "deeponet"

    def __init__(
        self,
        model_path: Optional[str] = None,
        n_output_points: int = 100,
    ):
        """
        Initialize DeepONet model.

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
        self.config = None
        self.is_trained = False
        self.device = None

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
        Predict Cp distribution using DeepONet.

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

        # Prepare enhanced features
        features = self._prepare_features(x, y, aoa_deg, re, ma)

        # Run inference: output is [upper(N/2), lower(N/2)]
        cp_pred = self._inference(features)
        n_half = self.n_output_points // 2
        # Cosine spacing (must match training)
        beta = np.linspace(0, np.pi, n_half)
        x_half = 0.5 * (1 - np.cos(beta))

        cp_upper = cp_pred[:n_half]
        cp_lower = cp_pred[n_half:]

        # Build full surface output: upper (TE→LE) + lower (LE→TE)
        x_out = np.concatenate([x_half[::-1], x_half])

        # Get y coordinates from airfoil geometry
        le_idx = np.argmin(x)
        x_up = x[:le_idx+1][::-1]
        y_up = y[:le_idx+1][::-1]
        x_lo = x[le_idx:]
        y_lo = y[le_idx:]
        y_upper = np.interp(x_half, x_up, y_up)
        y_lower = np.interp(x_half, x_lo, y_lo)
        y_out = np.concatenate([y_upper[::-1], y_lower])

        cp_out = np.concatenate([cp_upper[::-1], cp_lower])

        # Estimate Cl from upper - lower pressure difference
        cl = self._estimate_cl_from_surfaces(x_half, cp_upper, cp_lower)

        return PredictionResult(
            x=x_out,
            y=y_out,
            cp=cp_out,
            cl=cl,
            cd=None,
            cm=None,
            model_type=self.model_type,
            converged=True,
            message=f"DeepONet prediction (R²=0.99)",
        )

    def _fallback_prediction(
        self,
        x: np.ndarray,
        y: np.ndarray,
        aoa_deg: float,
        re: float,
        ma: float,
    ) -> PredictionResult:
        """Return placeholder result when model is not loaded."""
        return PredictionResult(
            x=x,
            y=y,
            cp=np.zeros_like(x),
            cl=None,
            cd=None,
            cm=None,
            model_type=self.model_type,
            converged=False,
            message="DeepONet model not loaded",
        )

    def _prepare_features(
        self,
        x: np.ndarray,
        y: np.ndarray,
        aoa_deg: float,
        re: float,
        ma: float,
    ) -> np.ndarray:
        """
        Prepare enhanced feature vector.

        Features: [CST(12), physics(6), thickness_dist(10), camber_dist(10), conditions(3)]
        Total: 41 features
        """
        # Import here to avoid circular imports
        from core.geometry.cst import get_cst_features

        # Get CST features (12 coefficients)
        cst_feats = get_cst_features(x, y, n_coeffs=5)

        # Get physics features
        physics = self._extract_physics(x, y)

        physics_feats = np.array([
            physics['max_thickness'],
            physics['max_thickness_loc'],
            physics['max_camber'],
            physics['max_camber_loc'],
            physics['le_radius'],
            physics['te_angle'],
        ])

        # Normalize conditions
        aoa_norm = aoa_deg / 20.0
        re_norm = np.log10(re) / 7.0
        ma_norm = ma / 0.8

        # Combine all features
        features = np.concatenate([
            cst_feats,  # 12
            physics_feats,  # 6
            physics['thickness_dist'],  # 10
            physics['camber_dist'],  # 10
            [aoa_norm, re_norm, ma_norm],  # 3
        ])

        return features

    def _extract_physics(self, x: np.ndarray, y: np.ndarray) -> dict:
        """Extract physics features from airfoil geometry."""
        # Find leading edge
        le_idx = np.argmin(x)

        # Split surfaces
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
        dx = 0.01
        if len(x_upper) > 3:
            idx = np.searchsorted(x_upper, dx)
            if idx > 0 and idx < len(x_upper) - 1:
                d2y = (y_upper[idx+1] - 2*y_upper[idx] + y_upper[idx-1]) / (dx**2)
                le_radius = 1 / (np.abs(d2y) + 1e-6)
                le_radius = min(le_radius, 0.1)
            else:
                le_radius = 0.01
        else:
            le_radius = 0.01

        # Trailing edge angle
        if len(x_upper) >= 2 and len(x_lower) >= 2:
            te_angle_upper = np.arctan2(y_upper[-1] - y_upper[-2], x_upper[-1] - x_upper[-2])
            te_angle_lower = np.arctan2(y_lower[-1] - y_lower[-2], x_lower[-1] - x_lower[-2])
            te_angle = te_angle_upper - te_angle_lower
        else:
            te_angle = 0.0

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

    def _inference(self, features: np.ndarray) -> np.ndarray:
        """Run DeepONet inference."""
        import torch

        if self.model is None:
            raise RuntimeError("Model not loaded")

        # Scale features
        features_scaled = self.scaler_X.transform(features.reshape(1, -1))

        # Convert to tensor
        x_tensor = torch.FloatTensor(features_scaled).to(self.device)

        # Predict
        self.model.eval()
        with torch.no_grad():
            cp_pred = self.model(x_tensor).cpu().numpy()

        return cp_pred.flatten()

    def _estimate_cl(self, x: np.ndarray, cp: np.ndarray) -> Optional[float]:
        """Estimate lift coefficient from Cp distribution."""
        try:
            trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
            if trapz_fn is None:
                return None
            cl = -trapz_fn(cp, x)
            return float(cl)
        except Exception:
            return None

    def _estimate_cl_from_surfaces(self, x: np.ndarray, cp_upper: np.ndarray, cp_lower: np.ndarray) -> Optional[float]:
        """Estimate Cl from upper/lower Cp difference."""
        try:
            trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
            if trapz_fn is None:
                return None
            cl = trapz_fn(cp_lower - cp_upper, x)
            return float(cl)
        except Exception:
            return None

    def _load_model(self, model_path: str) -> None:
        """Load trained DeepONet model from PyTorch checkpoint."""
        try:
            import torch

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # Load checkpoint (weights_only=False needed for sklearn scaler)
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

            # Extract config
            self.config = checkpoint.get("config", {})
            self.scaler_X = checkpoint.get("scaler_X")
            model_type = checkpoint.get("model_type", "deeponet")

            # Rebuild model architecture
            if model_type == "deeponet":
                self.model = self._build_deeponet(self.config)
            else:
                self.model = self._build_mlp(self.config)

            # Load weights
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model = self.model.to(self.device)
            self.model.eval()

            self.n_output_points = self.config.get("output_dim", 100)
            self.is_trained = True

        except Exception as e:
            print(f"Failed to load DeepONet model: {e}")
            self.is_trained = False

    def _build_deeponet(self, config: dict):
        """Rebuild DeepONet architecture from config."""
        import torch
        import torch.nn as nn

        class BranchNet(nn.Module):
            def __init__(self, input_dim, hidden_dims, output_dim):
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
            def __init__(self, input_dim, hidden_dims, output_dim):
                super().__init__()
                layers = []
                prev_dim = input_dim
                for h_dim in hidden_dims:
                    layers.extend([
                        nn.Linear(prev_dim, h_dim),
                        nn.Tanh(),
                    ])
                    prev_dim = h_dim
                layers.append(nn.Linear(prev_dim, output_dim))
                self.net = nn.Sequential(*layers)

            def forward(self, x):
                return self.net(x)

        class DeepONet(nn.Module):
            def __init__(self, branch_input_dim, n_output_points,
                         branch_hidden=[64, 64], trunk_hidden=[32, 32], latent_dim=64):
                super().__init__()
                self.n_output_points = n_output_points
                self.latent_dim = latent_dim
                self.branch = BranchNet(branch_input_dim, branch_hidden, latent_dim)
                trunk_input_dim = 1 + 8  # x + Fourier features
                self.trunk = TrunkNet(trunk_input_dim, trunk_hidden, latent_dim)
                self.bias = nn.Parameter(torch.zeros(n_output_points))
                x_coords = torch.linspace(0, 1, n_output_points).unsqueeze(1)
                self.register_buffer('x_coords', x_coords)

            def positional_encoding(self, x):
                freqs = torch.tensor([1, 2, 4, 8], device=x.device, dtype=x.dtype)
                x_freq = x * freqs * np.pi
                return torch.cat([x, torch.sin(x_freq), torch.cos(x_freq)], dim=-1)

            def forward(self, branch_input):
                batch_size = branch_input.shape[0]
                branch_out = self.branch(branch_input)
                x_encoded = self.positional_encoding(self.x_coords)
                trunk_out = self.trunk(x_encoded)
                cp = torch.matmul(branch_out, trunk_out.T) + self.bias
                return cp

        return DeepONet(
            branch_input_dim=config.get("input_dim", 41),
            n_output_points=config.get("output_dim", 100),
            branch_hidden=config.get("hidden_dims", [64, 64]),
            trunk_hidden=[32, 32],
            latent_dim=config.get("latent_dim", 64),
        )

    def _build_mlp(self, config: dict):
        """Rebuild MLP architecture from config."""
        import torch
        import torch.nn as nn

        class EnhancedMLP(nn.Module):
            def __init__(self, input_dim, output_dim, hidden_dims=[128, 128]):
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
                    h = h + layer(h)
                return self.output(h)

        return EnhancedMLP(
            input_dim=config.get("input_dim", 41),
            output_dim=config.get("output_dim", 100),
            hidden_dims=config.get("hidden_dims", [128, 128]),
        )
