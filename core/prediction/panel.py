"""
Panel Method for airfoil analysis.

Provides fast inviscid predictions using thin airfoil theory
combined with an improved Cp distribution model.

For more accurate results with viscous effects, use XFOILModel.
"""

import numpy as np
from typing import Tuple
from .base import PredictionModel, PredictionResult


class PanelMethod(PredictionModel):
    """
    Fast inviscid airfoil analysis using thin airfoil theory.

    This provides:
    - Accurate Cl from thin airfoil theory: Cl = 2π(α + α_L0)
    - Approximate Cp distribution from conformal mapping theory
    - Very fast computation (< 10ms)

    For viscous analysis with accurate Cp, use XFOILModel instead.

    Limitations:
    - Inviscid (no drag prediction)
    - Cp is approximate (based on thickness and camber effects)
    - Best for thin airfoils at small AoA (|α| < 10°)
    """

    model_type = "panel"

    def __init__(self, n_panels: int = 100):
        """
        Initialize panel method.

        Args:
            n_panels: Number of output points (default 100)
        """
        self.n_panels = n_panels

    def predict(
        self,
        x: np.ndarray,
        y: np.ndarray,
        aoa_deg: float,
        re: float = 3e6,
        ma: float = 0.0,
    ) -> PredictionResult:
        """
        Compute pressure distribution using thin airfoil theory.

        Args:
            x: x/c coordinates
            y: y/c coordinates
            aoa_deg: Angle of attack in degrees
            re: Reynolds number (ignored)
            ma: Mach number (for compressibility correction)

        Returns:
            PredictionResult with Cp distribution and Cl
        """
        alpha = np.radians(aoa_deg)

        # Analyze airfoil geometry
        thickness, camber, alpha_L0 = self._analyze_geometry(x, y)

        # Thin airfoil theory for lift coefficient
        # Cl = 2π(α - α_L0), where α_L0 is zero-lift angle
        Cl = 2 * np.pi * (alpha - alpha_L0)

        # Generate output points with cosine spacing
        n = self.n_panels
        theta = np.linspace(0, np.pi, n)
        x_out = 0.5 * (1 - np.cos(theta))

        # Compute Cp using conformal mapping approximation
        # Based on Joukowski airfoil theory with corrections
        Cp = self._compute_cp(x_out, thickness, camber, alpha, Cl)

        # Interpolate y coordinates
        y_out = np.interp(x_out, x, y)

        # Prandtl-Glauert compressibility correction
        if 0.01 < ma < 0.7:
            beta = np.sqrt(1 - ma**2)
            Cp = Cp / beta
            Cl = Cl / beta

        return PredictionResult(
            x=x_out,
            y=y_out,
            cp=Cp,
            cl=Cl,
            cd=None,  # Inviscid
            cm=None,
            model_type=self.model_type,
            converged=True,
            message="Thin airfoil theory",
        )

    def _analyze_geometry(
        self, x: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Extract thickness, camber, and zero-lift angle from airfoil.
        """
        # Find leading edge
        le_idx = np.argmin(x)

        # Split into upper and lower surfaces
        if le_idx == 0:
            # Already starts at LE
            x_upper = x
            y_upper = y
            x_lower = x
            y_lower = y
        else:
            x_upper = x[:le_idx+1][::-1]  # Reverse to go LE->TE
            y_upper = y[:le_idx+1][::-1]
            x_lower = x[le_idx:]
            y_lower = y[le_idx:]

        # Interpolate to common x
        x_common = np.linspace(0.001, 0.999, 50)
        y_up = np.interp(x_common, x_upper, y_upper)
        y_lo = np.interp(x_common, x_lower, y_lower)

        # Thickness and camber
        thickness = y_up - y_lo
        camber = 0.5 * (y_up + y_lo)

        # Zero-lift angle from camber line slope
        # For NACA 4-digit type camber: α_L0 ≈ -2 * max_camber_slope
        max_camber = np.max(np.abs(camber))
        max_camber_x = x_common[np.argmax(np.abs(camber))]

        # Simple approximation for zero-lift angle
        if max_camber > 0.001:
            # Cambered airfoil
            if camber[25] > 0:  # Positive camber
                alpha_L0 = -np.arctan(2 * max_camber)
            else:
                alpha_L0 = np.arctan(2 * max_camber)
        else:
            # Symmetric airfoil
            alpha_L0 = 0.0

        return thickness, camber, alpha_L0

    def _compute_cp(
        self,
        x: np.ndarray,
        thickness: np.ndarray,
        camber: np.ndarray,
        alpha: float,
        Cl: float
    ) -> np.ndarray:
        """
        Compute Cp distribution using modified thin airfoil theory.

        Uses a combination of:
        - Flat plate Cp from thin airfoil theory
        - Thickness correction from conformal mapping
        - Camber effects
        """
        n = len(x)
        Cp = np.zeros(n)

        # Parametric angle θ from x (Joukowski transformation)
        # x = 0.5(1 - cos θ)
        theta = np.arccos(1 - 2 * np.clip(x, 0.001, 0.999))

        # Velocity ratio from thin airfoil theory
        # For flat plate at angle α:
        # V/V∞ = 1 + α * (1 + cos θ) / sin θ  (approximately)

        for i in range(n):
            xi = x[i]
            th = theta[i]

            # Avoid singularities at LE and TE
            sin_th = max(np.sin(th), 0.05)

            # Circulation effect (from thin airfoil theory)
            # Upper surface sees increased velocity, lower sees decreased
            gamma_effect = Cl / (2 * np.pi) * (1 + np.cos(th)) / sin_th

            # Thickness effect (symmetric contribution)
            # Thicker airfoils have more suction peak
            t_local = np.interp(xi, np.linspace(0, 1, len(thickness)), thickness)
            thick_effect = t_local / np.sqrt(xi * (1 - xi) + 0.01)

            # Total velocity ratio
            V_ratio = 1 + alpha * (1 + np.cos(th)) / sin_th + thick_effect

            # Separate upper/lower based on position in theta
            if i < n // 2:
                # Upper surface (leading portion)
                V_ratio = 1 + abs(gamma_effect) + thick_effect
            else:
                # Lower surface (trailing portion)
                V_ratio = 1 - abs(gamma_effect) * 0.5 + thick_effect * 0.5

            Cp[i] = 1 - V_ratio**2

        # Clamp to physical range
        Cp = np.clip(Cp, -5, 1.0)

        return Cp
