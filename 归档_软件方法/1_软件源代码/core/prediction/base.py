"""
Base classes for prediction models.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class PredictionResult:
    """Result from a prediction model."""

    # Coordinates and pressure coefficient
    x: np.ndarray          # x/c coordinates
    y: np.ndarray          # y/c coordinates
    cp: np.ndarray         # Pressure coefficient

    # Aerodynamic coefficients (optional, model-dependent)
    cl: Optional[float] = None    # Lift coefficient
    cd: Optional[float] = None    # Drag coefficient
    cm: Optional[float] = None    # Moment coefficient

    # Model info
    model_type: str = "unknown"
    converged: bool = True
    message: str = ""

    @property
    def n_points(self) -> int:
        return len(self.x)

    @property
    def cp_min(self) -> float:
        return float(np.nanmin(self.cp))

    @property
    def cp_max(self) -> float:
        return float(np.nanmax(self.cp))


class PredictionModel:
    """Base class for prediction models."""

    model_type: str = "base"

    def predict(
        self,
        x: np.ndarray,
        y: np.ndarray,
        aoa_deg: float,
        re: float = 3e6,
        ma: float = 0.0,
    ) -> PredictionResult:
        """
        Predict pressure distribution for given airfoil geometry.

        Args:
            x: x/c coordinates of airfoil surface
            y: y/c coordinates of airfoil surface
            aoa_deg: Angle of attack in degrees
            re: Reynolds number
            ma: Mach number (for compressibility correction)

        Returns:
            PredictionResult with Cp distribution
        """
        raise NotImplementedError("Subclasses must implement predict()")

    def predict_from_file(
        self,
        airfoil_path: str,
        aoa_deg: float,
        re: float = 3e6,
        ma: float = 0.0,
    ) -> PredictionResult:
        """
        Predict from airfoil .dat file.

        Args:
            airfoil_path: Path to airfoil .dat file
            aoa_deg: Angle of attack in degrees
            re: Reynolds number
            ma: Mach number

        Returns:
            PredictionResult with Cp distribution
        """
        # Load airfoil coordinates
        data = np.loadtxt(airfoil_path, skiprows=1)
        x, y = data[:, 0], data[:, 1]
        return self.predict(x, y, aoa_deg, re, ma)
