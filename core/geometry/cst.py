"""
CST (Class Shape Transformation) parameterization for airfoils.

CST represents airfoil shapes using Bernstein polynomials with class functions,
reducing geometry from ~200 coordinates to 8-12 parameters.

Reference: Kulfan, B.M., "Universal Parametric Geometry Representation Method"
"""

import numpy as np
from scipy.special import comb
from scipy.optimize import least_squares
from typing import Tuple, Optional


def bernstein(n: int, k: int, x: np.ndarray) -> np.ndarray:
    """Bernstein polynomial basis function."""
    return comb(n, k) * (x ** k) * ((1 - x) ** (n - k))


def class_function(x: np.ndarray, N1: float = 0.5, N2: float = 1.0) -> np.ndarray:
    """
    Class function C(x) = x^N1 * (1-x)^N2

    For airfoils: N1=0.5, N2=1.0 gives round leading edge, sharp trailing edge.
    """
    return (x ** N1) * ((1 - x) ** N2)


def shape_function(x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """
    Shape function S(x) using Bernstein polynomials.

    S(x) = sum_{i=0}^{n} A_i * B_{i,n}(x)
    """
    n = len(coeffs) - 1
    S = np.zeros_like(x)
    for i, A in enumerate(coeffs):
        S += A * bernstein(n, i, x)
    return S


def cst_curve(x: np.ndarray, coeffs: np.ndarray,
              dz_te: float = 0.0, N1: float = 0.5, N2: float = 1.0) -> np.ndarray:
    """
    Generate CST curve (upper or lower surface).

    y(x) = C(x) * S(x) + x * dz_te

    Args:
        x: Chordwise coordinates [0, 1]
        coeffs: CST coefficients (typically 4-6)
        dz_te: Trailing edge thickness offset
        N1, N2: Class function exponents

    Returns:
        y: Surface coordinates
    """
    C = class_function(x, N1, N2)
    S = shape_function(x, coeffs)
    return C * S + x * dz_te


def fit_cst_surface(x: np.ndarray, y: np.ndarray,
                    n_coeffs: int = 5, N1: float = 0.5, N2: float = 1.0) -> Tuple[np.ndarray, float]:
    """
    Fit CST coefficients to a given surface.

    Args:
        x: Chordwise coordinates
        y: Surface coordinates
        n_coeffs: Number of CST coefficients
        N1, N2: Class function exponents

    Returns:
        coeffs: Fitted CST coefficients
        dz_te: Trailing edge offset
    """
    # Trailing edge offset
    dz_te = y[-1] if len(y) > 0 and x[-1] > 0.99 else 0.0

    # Remove TE contribution
    y_adjusted = y - x * dz_te

    # Build least squares matrix
    C = class_function(x, N1, N2)

    # Avoid division by zero at LE and TE
    valid = (C > 1e-10)
    if not np.any(valid):
        return np.zeros(n_coeffs), dz_te

    # Target shape function values
    S_target = np.zeros_like(y_adjusted)
    S_target[valid] = y_adjusted[valid] / C[valid]

    # Build Bernstein matrix
    n = n_coeffs - 1
    B_matrix = np.zeros((len(x), n_coeffs))
    for i in range(n_coeffs):
        B_matrix[:, i] = bernstein(n, i, x)

    # Weighted least squares (more weight in middle, less at edges)
    weights = np.sqrt(C + 0.01)
    W = np.diag(weights)

    # Solve weighted least squares: (B'WB) * coeffs = B'W * S_target
    BtWB = B_matrix.T @ W @ B_matrix
    BtWS = B_matrix.T @ W @ S_target

    try:
        coeffs = np.linalg.solve(BtWB + 1e-6 * np.eye(n_coeffs), BtWS)
    except np.linalg.LinAlgError:
        coeffs = np.linalg.lstsq(B_matrix, S_target, rcond=None)[0]

    return coeffs, dz_te


def airfoil_to_cst(x: np.ndarray, y: np.ndarray,
                   n_upper: int = 5, n_lower: int = 5) -> dict:
    """
    Convert airfoil coordinates to CST parameters.

    Args:
        x, y: Airfoil coordinates (Selig format: TE-upper-LE-lower-TE)
        n_upper: Number of CST coefficients for upper surface
        n_lower: Number of CST coefficients for lower surface

    Returns:
        dict with 'upper_coeffs', 'lower_coeffs', 'dz_te_upper', 'dz_te_lower'
    """
    # Find leading edge (minimum x)
    le_idx = np.argmin(x)

    # Split into upper and lower surfaces
    # Upper: from LE to TE (x increasing)
    # Lower: from LE to TE (x increasing)

    if le_idx == 0:
        # Already starts at LE
        x_upper = x[:len(x)//2]
        y_upper = y[:len(y)//2]
        x_lower = x[len(x)//2:]
        y_lower = y[len(y)//2:]
    else:
        # Selig format: TE -> upper -> LE -> lower -> TE
        x_upper = x[:le_idx+1][::-1]  # Reverse to go LE->TE
        y_upper = y[:le_idx+1][::-1]
        x_lower = x[le_idx:]
        y_lower = y[le_idx:]

    # Ensure x starts at 0 and ends at 1
    x_upper = np.clip(x_upper, 0, 1)
    x_lower = np.clip(x_lower, 0, 1)

    # Fit CST to each surface
    upper_coeffs, dz_te_upper = fit_cst_surface(x_upper, y_upper, n_upper)
    lower_coeffs, dz_te_lower = fit_cst_surface(x_lower, y_lower, n_lower)

    return {
        'upper_coeffs': upper_coeffs,
        'lower_coeffs': lower_coeffs,
        'dz_te_upper': dz_te_upper,
        'dz_te_lower': dz_te_lower,
    }


def cst_to_airfoil(cst_params: dict, n_points: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert CST parameters back to airfoil coordinates.

    Args:
        cst_params: Dict with 'upper_coeffs', 'lower_coeffs', etc.
        n_points: Number of points per surface

    Returns:
        x, y: Airfoil coordinates in Selig format
    """
    x_surf = np.linspace(0, 1, n_points)

    y_upper = cst_curve(x_surf, cst_params['upper_coeffs'],
                        cst_params.get('dz_te_upper', 0))
    y_lower = cst_curve(x_surf, cst_params['lower_coeffs'],
                        cst_params.get('dz_te_lower', 0))

    # Combine in Selig format: TE-upper-LE-lower-TE
    x = np.concatenate([x_surf[::-1], x_surf[1:]])
    y = np.concatenate([y_upper[::-1], y_lower[1:]])

    return x, y


def get_cst_features(x: np.ndarray, y: np.ndarray,
                     n_coeffs: int = 5) -> np.ndarray:
    """
    Extract CST feature vector from airfoil coordinates.

    Returns flat array: [upper_coeffs(5), lower_coeffs(5), dz_te_upper, dz_te_lower]
    Total: 12 features (vs 200 for raw coordinates)
    """
    cst = airfoil_to_cst(x, y, n_coeffs, n_coeffs)

    features = np.concatenate([
        cst['upper_coeffs'],
        cst['lower_coeffs'],
        [cst['dz_te_upper'], cst['dz_te_lower']]
    ])

    return features


def cst_reconstruction_error(x: np.ndarray, y: np.ndarray, n_coeffs: int = 5) -> float:
    """
    Compute reconstruction error when using CST parameterization.

    Returns RMSE between original and reconstructed airfoil.
    """
    cst = airfoil_to_cst(x, y, n_coeffs, n_coeffs)
    x_recon, y_recon = cst_to_airfoil(cst, len(x) // 2)

    # Interpolate to same x locations for comparison
    y_recon_interp = np.interp(x, x_recon, y_recon)

    rmse = np.sqrt(np.mean((y - y_recon_interp) ** 2))
    return rmse
