"""Data Assimilation algorithms for airfoil Cp reconstruction.

Implements variational (3D-Var, 4D-Var) and ensemble (EnKF, ETKF, LETKF) methods.
Key features:
- Spatially correlated background error covariance
- Correlated ensemble perturbations for smooth analysis
- Optional increment smoothing for continuity
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from scipy.interpolate import griddata
from scipy.linalg import sqrtm, cholesky
from scipy.ndimage import gaussian_filter1d


@dataclass
class DAResult:
    """Container for data assimilation results."""
    x: np.ndarray           # x coordinates
    y: np.ndarray           # y coordinates
    cp_background: np.ndarray   # background field
    cp_analysis: np.ndarray     # analysis field
    cp_increment: np.ndarray    # analysis increment
    algorithm: str
    params: dict            # algorithm parameters used


def _build_observation_operator(
    x_bg: np.ndarray,
    y_bg: np.ndarray,
    x_obs: np.ndarray,
    y_obs: np.ndarray,
) -> np.ndarray:
    """Build linear observation operator H that interpolates from grid to obs locations.

    Returns:
        H matrix of shape (n_obs, n_grid)
    """
    n_obs = len(x_obs)
    n_grid = len(x_bg)
    H = np.zeros((n_obs, n_grid))

    # For each observation point, find interpolation weights
    for i in range(n_obs):
        # Create unit vectors and interpolate
        for j in range(n_grid):
            unit = np.zeros(n_grid)
            unit[j] = 1.0
            val = griddata(
                np.column_stack([x_bg, y_bg]),
                unit,
                [[x_obs[i], y_obs[i]]],
                method='linear',
                fill_value=0.0
            )[0]
            H[i, j] = val

    return H


def _build_background_error_cov(
    x: np.ndarray,
    y: np.ndarray,
    sigma_b: float = 0.2,
    length_scale: float = 0.1,
) -> np.ndarray:
    """Build background error covariance matrix B using Gaussian correlation.

    Args:
        x, y: Grid coordinates
        sigma_b: Background error standard deviation
        length_scale: Correlation length scale (fraction of chord)

    Returns:
        B matrix of shape (n_grid, n_grid)
    """
    n = len(x)
    B = np.zeros((n, n))

    for i in range(n):
        for j in range(i, n):
            dist = np.sqrt((x[i] - x[j])**2 + (y[i] - y[j])**2)
            corr = np.exp(-0.5 * (dist / length_scale)**2)
            B[i, j] = sigma_b**2 * corr
            B[j, i] = B[i, j]

    return B


def _generate_correlated_perturbations(
    x: np.ndarray,
    y: np.ndarray,
    n_samples: int,
    sigma: float = 0.2,
    length_scale: float = 0.15,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate spatially correlated perturbations using Cholesky decomposition.

    Instead of independent noise at each point, this generates smooth perturbations
    that respect spatial correlation structure - essential for physical realism.

    Args:
        x, y: Grid coordinates
        n_samples: Number of perturbation samples to generate
        sigma: Perturbation standard deviation
        length_scale: Correlation length scale (fraction of chord)
        seed: Random seed for reproducibility

    Returns:
        Array of shape (n_samples, n_points) with correlated perturbations
    """
    if seed is not None:
        np.random.seed(seed)

    n_points = len(x)

    # Build correlation matrix
    C = np.zeros((n_points, n_points))
    for i in range(n_points):
        for j in range(i, n_points):
            dist = np.sqrt((x[i] - x[j])**2 + (y[i] - y[j])**2)
            corr = np.exp(-0.5 * (dist / length_scale)**2)
            C[i, j] = corr
            C[j, i] = corr

    # Cholesky decomposition: C = L @ L.T
    # Add small diagonal for numerical stability
    C += 1e-8 * np.eye(n_points)
    try:
        L = cholesky(C, lower=True)
    except np.linalg.LinAlgError:
        # Fallback: use eigendecomposition for near-singular matrices
        eigval, eigvec = np.linalg.eigh(C)
        eigval = np.maximum(eigval, 1e-8)
        L = eigvec @ np.diag(np.sqrt(eigval))

    # Generate correlated samples: z = L @ w, where w ~ N(0, I)
    perturbations = np.zeros((n_samples, n_points))
    for i in range(n_samples):
        w = np.random.normal(0, 1, n_points)
        perturbations[i] = sigma * (L @ w)

    return perturbations


def _smooth_increment(
    x: np.ndarray,
    increment: np.ndarray,
    smooth_sigma: float = 3.0,
) -> np.ndarray:
    """Smooth the analysis increment using Gaussian filter.

    This preserves the large-scale correction from observations while
    removing high-frequency noise that can cause discontinuities.

    Args:
        x: x-coordinates (used for sorting)
        increment: Analysis increment (cp_analysis - cp_background)
        smooth_sigma: Gaussian filter sigma (in grid point units)

    Returns:
        Smoothed increment
    """
    # Sort by x-coordinate for proper 1D filtering
    sort_idx = np.argsort(x)
    unsort_idx = np.argsort(sort_idx)

    # Apply Gaussian filter to sorted increment
    increment_sorted = increment[sort_idx]
    increment_smooth = gaussian_filter1d(increment_sorted, sigma=smooth_sigma, mode='nearest')

    # Restore original order
    return increment_smooth[unsort_idx]


def _apply_smoothing(
    cp_bg: np.ndarray,
    cp_analysis: np.ndarray,
    x: np.ndarray,
    smooth_sigma: float = 3.0,
    blend_factor: float = 0.7,
) -> np.ndarray:
    """Apply smoothing to analysis while preserving observation corrections.

    Uses blending: cp_final = blend * cp_smoothed + (1-blend) * cp_analysis
    This ensures we keep the accuracy of observations while adding continuity.

    Args:
        cp_bg: Background field
        cp_analysis: Raw analysis field
        x: x-coordinates
        smooth_sigma: Smoothing strength
        blend_factor: How much smoothing to apply (0=none, 1=full)

    Returns:
        Smoothed analysis field
    """
    increment = cp_analysis - cp_bg
    increment_smooth = _smooth_increment(x, increment, smooth_sigma)

    # Blend: keep some original detail
    increment_final = blend_factor * increment_smooth + (1 - blend_factor) * increment

    return cp_bg + increment_final


def run_3dvar(
    x_bg: np.ndarray,
    y_bg: np.ndarray,
    cp_bg: np.ndarray,
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    cp_obs: np.ndarray,
    sigma_b: float = 0.2,
    sigma_o: float = 0.1,
    length_scale: float = 0.1,
    smooth_sigma: float = 0.0,
    smooth_blend: float = 0.7,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> DAResult:
    """3D-Var data assimilation.

    Minimizes cost function:
        J(x) = 0.5 * (x-xb)^T B^-1 (x-xb) + 0.5 * (H(x)-y)^T R^-1 (H(x)-y)

    Uses optimal interpolation (OI) as simplified solver.

    Args:
        x_bg, y_bg: Background field coordinates
        cp_bg: Background Cp field
        x_obs, y_obs: Observation coordinates
        cp_obs: Observed Cp values
        sigma_b: Background error std
        sigma_o: Observation error std
        length_scale: Background error correlation length
        smooth_sigma: Increment smoothing strength (0=disabled)
        smooth_blend: Smoothing blend factor (0=no smooth, 1=full smooth)
        max_iter: Maximum iterations (unused in OI)
        tol: Convergence tolerance (unused in OI)

    Returns:
        DAResult object
    """
    n_grid = len(x_bg)
    n_obs = len(x_obs)

    # Build observation operator (interpolation from grid to obs)
    cp_obs_interp = griddata(
        np.column_stack([x_obs, y_obs]),
        cp_obs,
        np.column_stack([x_bg, y_bg]),
        method='linear',
        fill_value=np.nan
    )

    # Optimal interpolation: x_a = x_b + K(y - H*x_b)
    # K = B*H^T * (H*B*H^T + R)^-1
    # Simplified: pointwise K = sigma_b^2 / (sigma_b^2 + sigma_o^2)

    K = sigma_b**2 / (sigma_b**2 + sigma_o**2)

    cp_analysis = cp_bg.copy()
    valid = ~np.isnan(cp_obs_interp)
    cp_analysis[valid] = cp_bg[valid] + K * (cp_obs_interp[valid] - cp_bg[valid])

    # Apply smoothing if enabled
    if smooth_sigma > 0:
        cp_analysis = _apply_smoothing(
            cp_bg, cp_analysis, x_bg,
            smooth_sigma=smooth_sigma,
            blend_factor=smooth_blend
        )

    return DAResult(
        x=x_bg,
        y=y_bg,
        cp_background=cp_bg,
        cp_analysis=cp_analysis,
        cp_increment=cp_analysis - cp_bg,
        algorithm="3dvar",
        params={
            "sigma_b": sigma_b,
            "sigma_o": sigma_o,
            "length_scale": length_scale,
            "smooth_sigma": smooth_sigma,
            "smooth_blend": smooth_blend,
            "n_obs": n_obs,
            "kalman_gain": K,
        }
    )


def run_3dvar_full(
    x_bg: np.ndarray,
    y_bg: np.ndarray,
    cp_bg: np.ndarray,
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    cp_obs: np.ndarray,
    sigma_b: float = 0.2,
    sigma_o: float = 0.1,
    length_scale: float = 0.1,
    smooth_sigma: float = 0.0,
    smooth_blend: float = 0.7,
) -> DAResult:
    """Full 3D-Var with explicit B matrix computation.

    More accurate but slower than simplified version.
    Uses Kalman gain: K = B*H^T * (H*B*H^T + R)^-1

    The B matrix includes spatial correlation, providing inherent smoothness.
    Additional smoothing can be applied via smooth_sigma parameter.
    """
    n_grid = len(x_bg)
    n_obs = len(x_obs)

    # Build matrices
    B = _build_background_error_cov(x_bg, y_bg, sigma_b, length_scale)
    R = sigma_o**2 * np.eye(n_obs)

    # Build observation operator (simplified: interpolation weights)
    H = _build_observation_operator(x_bg, y_bg, x_obs, y_obs)

    # Innovation
    y_b = H @ cp_bg  # Background in obs space
    d = cp_obs - y_b  # Innovation vector

    # Kalman gain
    HB = H @ B
    HBHT = HB @ H.T
    K = B @ H.T @ np.linalg.inv(HBHT + R)

    # Analysis
    cp_analysis = cp_bg + K @ d

    # Apply smoothing if enabled
    if smooth_sigma > 0:
        cp_analysis = _apply_smoothing(
            cp_bg, cp_analysis, x_bg,
            smooth_sigma=smooth_sigma,
            blend_factor=smooth_blend
        )

    return DAResult(
        x=x_bg,
        y=y_bg,
        cp_background=cp_bg,
        cp_analysis=cp_analysis,
        cp_increment=cp_analysis - cp_bg,
        algorithm="3dvar_full",
        params={
            "sigma_b": sigma_b,
            "sigma_o": sigma_o,
            "length_scale": length_scale,
            "smooth_sigma": smooth_sigma,
            "smooth_blend": smooth_blend,
            "n_obs": n_obs,
        }
    )


def run_enkf(
    x_bg: np.ndarray,
    y_bg: np.ndarray,
    cp_bg: np.ndarray,
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    cp_obs: np.ndarray,
    sigma_b: float = 0.2,
    sigma_o: float = 0.1,
    n_ensemble: int = 50,
    seed: Optional[int] = None,
    inflation: float = 1.0,
    length_scale: float = 0.15,
    smooth_sigma: float = 0.0,
    smooth_blend: float = 0.7,
    correlated_perturbations: bool = True,
) -> DAResult:
    """Ensemble Kalman Filter (EnKF) with perturbed observations.

    Args:
        x_bg, y_bg: Background field coordinates
        cp_bg: Background Cp field (ensemble mean)
        x_obs, y_obs: Observation coordinates
        cp_obs: Observed Cp values
        sigma_b: Background perturbation std for ensemble generation
        sigma_o: Observation error std
        n_ensemble: Ensemble size
        seed: Random seed for reproducibility
        inflation: Covariance inflation factor (>1 increases spread)
        length_scale: Correlation length for perturbations
        smooth_sigma: Post-analysis smoothing strength (0=disabled)
        smooth_blend: Smoothing blend factor
        correlated_perturbations: Use spatially correlated ensemble (True=smooth)

    Returns:
        DAResult object
    """
    if seed is not None:
        np.random.seed(seed)

    n_grid = len(x_bg)
    n_obs = len(x_obs)

    # Generate initial ensemble by perturbing background
    if correlated_perturbations:
        # Spatially correlated perturbations for smoother analysis
        perturbations = _generate_correlated_perturbations(
            x_bg, y_bg, n_ensemble, sigma_b, length_scale, seed
        )
        ensemble = cp_bg + perturbations
    else:
        # Original: independent noise (may cause discontinuities)
        ensemble = np.zeros((n_ensemble, n_grid))
        for i in range(n_ensemble):
            ensemble[i] = cp_bg + np.random.normal(0, sigma_b, n_grid)

    # Apply observation operator to ensemble
    H_ensemble = np.zeros((n_ensemble, n_obs))
    for i in range(n_ensemble):
        H_ensemble[i] = griddata(
            np.column_stack([x_bg, y_bg]),
            ensemble[i],
            np.column_stack([x_obs, y_obs]),
            method='linear',
            fill_value=ensemble[i].mean()
        )

    # Ensemble statistics
    ens_mean = ensemble.mean(axis=0)
    ens_pert = ensemble - ens_mean

    # Apply inflation
    if inflation != 1.0:
        ens_pert *= inflation
        ensemble = ens_mean + ens_pert

    H_mean = H_ensemble.mean(axis=0)
    H_pert = H_ensemble - H_mean

    # Sample covariances
    # P_f * H^T = (1/(N-1)) * X' * (H*X')^T
    PHt = ens_pert.T @ H_pert / (n_ensemble - 1)
    # H * P_f * H^T
    HPHt = H_pert.T @ H_pert / (n_ensemble - 1)

    # Observation error covariance
    R = sigma_o**2 * np.eye(n_obs)

    # Kalman gain
    try:
        K = PHt @ np.linalg.inv(HPHt + R)
    except np.linalg.LinAlgError:
        K = PHt @ np.linalg.pinv(HPHt + R)

    # EnKF: perturbed observations
    for i in range(n_ensemble):
        obs_pert = cp_obs + np.random.normal(0, sigma_o, n_obs)
        ensemble[i] = ensemble[i] + K @ (obs_pert - H_ensemble[i])

    # Analysis mean
    cp_analysis = ensemble.mean(axis=0)

    # Apply smoothing if enabled
    if smooth_sigma > 0:
        cp_analysis = _apply_smoothing(
            cp_bg, cp_analysis, x_bg,
            smooth_sigma=smooth_sigma,
            blend_factor=smooth_blend
        )

    return DAResult(
        x=x_bg,
        y=y_bg,
        cp_background=cp_bg,
        cp_analysis=cp_analysis,
        cp_increment=cp_analysis - cp_bg,
        algorithm="enkf",
        params={
            "sigma_b": sigma_b,
            "sigma_o": sigma_o,
            "n_ensemble": n_ensemble,
            "n_obs": n_obs,
            "inflation": inflation,
            "length_scale": length_scale,
            "smooth_sigma": smooth_sigma,
            "smooth_blend": smooth_blend,
            "correlated_perturbations": correlated_perturbations,
            "analysis_spread": ensemble.std(axis=0).mean(),
        }
    )


def run_etkf(
    x_bg: np.ndarray,
    y_bg: np.ndarray,
    cp_bg: np.ndarray,
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    cp_obs: np.ndarray,
    sigma_b: float = 0.2,
    sigma_o: float = 0.1,
    n_ensemble: int = 50,
    seed: Optional[int] = None,
    inflation: float = 1.0,
    length_scale: float = 0.15,
    smooth_sigma: float = 0.0,
    smooth_blend: float = 0.7,
    correlated_perturbations: bool = True,
) -> DAResult:
    """Ensemble Transform Kalman Filter (ETKF).

    Square-root filter that avoids perturbed observations.
    Uses deterministic ensemble transformation.

    Args:
        x_bg, y_bg: Background field coordinates
        cp_bg: Background Cp field
        x_obs, y_obs: Observation coordinates
        cp_obs: Observed Cp values
        sigma_b: Background perturbation std
        sigma_o: Observation error std
        n_ensemble: Ensemble size
        seed: Random seed
        inflation: Covariance inflation factor
        length_scale: Correlation length for perturbations
        smooth_sigma: Post-analysis smoothing strength (0=disabled)
        smooth_blend: Smoothing blend factor
        correlated_perturbations: Use spatially correlated ensemble

    Returns:
        DAResult object
    """
    if seed is not None:
        np.random.seed(seed)

    n_grid = len(x_bg)
    n_obs = len(x_obs)

    # Generate initial ensemble
    if correlated_perturbations:
        perturbations = _generate_correlated_perturbations(
            x_bg, y_bg, n_ensemble, sigma_b, length_scale, seed
        )
        ensemble = cp_bg + perturbations
    else:
        ensemble = np.zeros((n_ensemble, n_grid))
        for i in range(n_ensemble):
            ensemble[i] = cp_bg + np.random.normal(0, sigma_b, n_grid)

    # Ensemble mean and perturbations
    ens_mean = ensemble.mean(axis=0)
    X_pert = (ensemble - ens_mean).T  # n_grid x n_ensemble

    # Apply inflation
    if inflation != 1.0:
        X_pert *= inflation

    # Apply observation operator
    H_ensemble = np.zeros((n_ensemble, n_obs))
    for i in range(n_ensemble):
        H_ensemble[i] = griddata(
            np.column_stack([x_bg, y_bg]),
            ens_mean + X_pert[:, i],
            np.column_stack([x_obs, y_obs]),
            method='linear',
            fill_value=ens_mean.mean()
        )

    H_mean = H_ensemble.mean(axis=0)
    Y_pert = (H_ensemble - H_mean).T  # n_obs x n_ensemble

    # ETKF equations
    # Pa = [(N-1)I + Y^T R^-1 Y]^-1
    R_inv = np.eye(n_obs) / sigma_o**2
    C = Y_pert.T @ R_inv @ Y_pert  # n_ensemble x n_ensemble

    # Eigenvalue decomposition for stability
    eigval, eigvec = np.linalg.eigh((n_ensemble - 1) * np.eye(n_ensemble) + C)
    eigval = np.maximum(eigval, 1e-10)  # Ensure positive

    # Transform matrix: T = V * D^(-1/2) * V^T * sqrt(N-1)
    Pa_sqrt = eigvec @ np.diag(1.0 / np.sqrt(eigval)) @ eigvec.T * np.sqrt(n_ensemble - 1)

    # Mean update
    Pa = eigvec @ np.diag(1.0 / eigval) @ eigvec.T
    innovation = cp_obs - H_mean
    w_mean = Pa @ Y_pert.T @ R_inv @ innovation

    # Analysis mean
    cp_analysis = ens_mean + X_pert @ w_mean

    # Update ensemble perturbations (for spread computation)
    X_pert_analysis = X_pert @ Pa_sqrt

    # Apply smoothing if enabled
    if smooth_sigma > 0:
        cp_analysis = _apply_smoothing(
            cp_bg, cp_analysis, x_bg,
            smooth_sigma=smooth_sigma,
            blend_factor=smooth_blend
        )

    return DAResult(
        x=x_bg,
        y=y_bg,
        cp_background=cp_bg,
        cp_analysis=cp_analysis,
        cp_increment=cp_analysis - cp_bg,
        algorithm="etkf",
        params={
            "sigma_b": sigma_b,
            "sigma_o": sigma_o,
            "n_ensemble": n_ensemble,
            "n_obs": n_obs,
            "inflation": inflation,
            "length_scale": length_scale,
            "smooth_sigma": smooth_sigma,
            "smooth_blend": smooth_blend,
            "correlated_perturbations": correlated_perturbations,
            "analysis_spread": np.std(X_pert_analysis, axis=1).mean(),
        }
    )


def run_letkf(
    x_bg: np.ndarray,
    y_bg: np.ndarray,
    cp_bg: np.ndarray,
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    cp_obs: np.ndarray,
    sigma_b: float = 0.2,
    sigma_o: float = 0.1,
    n_ensemble: int = 50,
    seed: Optional[int] = None,
    inflation: float = 1.0,
    localization_radius: float = 0.3,
    length_scale: float = 0.15,
    smooth_sigma: float = 0.0,
    smooth_blend: float = 0.7,
    correlated_perturbations: bool = True,
) -> DAResult:
    """Local Ensemble Transform Kalman Filter (LETKF).

    ETKF with localization - each grid point uses only nearby observations.

    Args:
        x_bg, y_bg: Background field coordinates
        cp_bg: Background Cp field
        x_obs, y_obs: Observation coordinates
        cp_obs: Observed Cp values
        sigma_b: Background perturbation std
        sigma_o: Observation error std
        n_ensemble: Ensemble size
        seed: Random seed
        inflation: Covariance inflation factor
        localization_radius: Localization radius (fraction of chord)
        length_scale: Correlation length for perturbations
        smooth_sigma: Post-analysis smoothing strength (0=disabled)
        smooth_blend: Smoothing blend factor
        correlated_perturbations: Use spatially correlated ensemble

    Returns:
        DAResult object
    """
    if seed is not None:
        np.random.seed(seed)

    n_grid = len(x_bg)
    n_obs = len(x_obs)

    # Generate initial ensemble
    if correlated_perturbations:
        perturbations = _generate_correlated_perturbations(
            x_bg, y_bg, n_ensemble, sigma_b, length_scale, seed
        )
        ensemble = cp_bg + perturbations
    else:
        ensemble = np.zeros((n_ensemble, n_grid))
        for i in range(n_ensemble):
            ensemble[i] = cp_bg + np.random.normal(0, sigma_b, n_grid)

    # Ensemble mean and perturbations
    ens_mean = ensemble.mean(axis=0)
    X_pert = (ensemble - ens_mean).T  # n_grid x n_ensemble

    # Apply inflation
    if inflation != 1.0:
        X_pert *= inflation

    # Apply observation operator to all ensemble members
    H_ensemble = np.zeros((n_ensemble, n_obs))
    for i in range(n_ensemble):
        H_ensemble[i] = griddata(
            np.column_stack([x_bg, y_bg]),
            ens_mean + X_pert[:, i],
            np.column_stack([x_obs, y_obs]),
            method='linear',
            fill_value=ens_mean.mean()
        )

    H_mean = H_ensemble.mean(axis=0)
    Y_pert = (H_ensemble - H_mean).T  # n_obs x n_ensemble

    # Analysis arrays
    cp_analysis = np.zeros(n_grid)
    X_pert_analysis = np.zeros((n_grid, n_ensemble))

    # Process each grid point locally
    for g in range(n_grid):
        # Find nearby observations
        dist = np.sqrt((x_obs - x_bg[g])**2 + (y_obs - y_bg[g])**2)
        local_idx = np.where(dist < localization_radius)[0]

        if len(local_idx) == 0:
            # No local observations: keep background
            cp_analysis[g] = ens_mean[g]
            X_pert_analysis[g, :] = X_pert[g, :]
            continue

        # Local observations
        y_local = cp_obs[local_idx]
        Hx_local = H_mean[local_idx]
        Y_local = Y_pert[local_idx, :]  # n_local x n_ensemble

        # Localization weights (Gaspari-Cohn)
        loc_weights = np.exp(-0.5 * (dist[local_idx] / localization_radius)**2)
        R_local_inv = np.diag(loc_weights / sigma_o**2)

        # ETKF for this grid point
        C = Y_local.T @ R_local_inv @ Y_local
        eigval, eigvec = np.linalg.eigh((n_ensemble - 1) * np.eye(n_ensemble) + C)
        eigval = np.maximum(eigval, 1e-10)

        Pa = eigvec @ np.diag(1.0 / eigval) @ eigvec.T
        Pa_sqrt = eigvec @ np.diag(1.0 / np.sqrt(eigval)) @ eigvec.T * np.sqrt(n_ensemble - 1)

        innovation = y_local - Hx_local
        w_mean = Pa @ Y_local.T @ R_local_inv @ innovation

        cp_analysis[g] = ens_mean[g] + X_pert[g, :] @ w_mean
        X_pert_analysis[g, :] = X_pert[g, :] @ Pa_sqrt

    # Apply smoothing if enabled
    if smooth_sigma > 0:
        cp_analysis = _apply_smoothing(
            cp_bg, cp_analysis, x_bg,
            smooth_sigma=smooth_sigma,
            blend_factor=smooth_blend
        )

    return DAResult(
        x=x_bg,
        y=y_bg,
        cp_background=cp_bg,
        cp_analysis=cp_analysis,
        cp_increment=cp_analysis - cp_bg,
        algorithm="letkf",
        params={
            "sigma_b": sigma_b,
            "sigma_o": sigma_o,
            "n_ensemble": n_ensemble,
            "n_obs": n_obs,
            "inflation": inflation,
            "localization_radius": localization_radius,
            "length_scale": length_scale,
            "smooth_sigma": smooth_sigma,
            "smooth_blend": smooth_blend,
            "correlated_perturbations": correlated_perturbations,
            "analysis_spread": np.std(X_pert_analysis, axis=1).mean(),
        }
    )
