"""OSSE (Observing System Simulation Experiment) framework.

Generate synthetic observations from CFD "truth" for DA algorithm validation.
"""
from __future__ import annotations

from enum import Enum
from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np


class ObservationStrategy(Enum):
    """Observation sampling strategies."""
    RANDOM = "random"           # Random sampling
    UNIFORM = "uniform"         # Uniform spacing in x
    LEADING_EDGE = "le"         # Dense near leading edge
    TRAILING_EDGE = "te"        # Dense near trailing edge
    UPPER_SURFACE = "upper"     # Only upper surface
    LOWER_SURFACE = "lower"     # Only lower surface
    SPARSE = "sparse"           # Very sparse (10% of points)
    DENSE = "dense"             # Dense (50% of points)


@dataclass
class SyntheticObservation:
    """Container for synthetic observation data."""
    x: np.ndarray           # x coordinates
    y: np.ndarray           # y coordinates
    cp_obs: np.ndarray      # observed Cp (with noise)
    cp_true: np.ndarray     # true Cp (from CFD)
    obs_error: float        # observation error std
    obs_indices: np.ndarray # indices in original array
    strategy: ObservationStrategy


def generate_synthetic_obs(
    x_truth: np.ndarray,
    y_truth: np.ndarray,
    cp_truth: np.ndarray,
    n_obs: Optional[int] = None,
    obs_fraction: float = 0.2,
    obs_error: float = 0.1,
    strategy: ObservationStrategy = ObservationStrategy.RANDOM,
    seed: Optional[int] = None,
) -> SyntheticObservation:
    """Generate synthetic observations from CFD truth.

    Args:
        x_truth: x coordinates of truth field
        y_truth: y coordinates of truth field
        cp_truth: Cp values of truth field
        n_obs: Number of observations (overrides obs_fraction if set)
        obs_fraction: Fraction of points to sample (0-1)
        obs_error: Standard deviation of observation noise
        strategy: Observation sampling strategy
        seed: Random seed for reproducibility

    Returns:
        SyntheticObservation object
    """
    if seed is not None:
        np.random.seed(seed)

    n_total = len(x_truth)

    # Determine number of observations
    if n_obs is None:
        n_obs = max(10, int(n_total * obs_fraction))
    n_obs = min(n_obs, n_total)

    # Select observation indices based on strategy
    obs_indices = _select_indices(x_truth, y_truth, n_obs, strategy)

    # Extract observations
    x_obs = x_truth[obs_indices]
    y_obs = y_truth[obs_indices]
    cp_true = cp_truth[obs_indices]

    # Add observation noise
    noise = np.random.normal(0, obs_error, len(obs_indices))
    cp_obs = cp_true + noise

    return SyntheticObservation(
        x=x_obs,
        y=y_obs,
        cp_obs=cp_obs,
        cp_true=cp_true,
        obs_error=obs_error,
        obs_indices=obs_indices,
        strategy=strategy,
    )


def _select_indices(
    x: np.ndarray,
    y: np.ndarray,
    n_obs: int,
    strategy: ObservationStrategy,
) -> np.ndarray:
    """Select observation indices based on strategy."""
    n_total = len(x)

    if strategy == ObservationStrategy.RANDOM:
        return np.random.choice(n_total, n_obs, replace=False)

    elif strategy == ObservationStrategy.UNIFORM:
        # Uniform spacing in x
        x_sorted_idx = np.argsort(x)
        step = max(1, n_total // n_obs)
        return x_sorted_idx[::step][:n_obs]

    elif strategy == ObservationStrategy.LEADING_EDGE:
        # Dense near x=0 (leading edge)
        # Use inverse weighting by x
        weights = 1.0 / (x + 0.05)
        weights /= weights.sum()
        return np.random.choice(n_total, n_obs, replace=False, p=weights)

    elif strategy == ObservationStrategy.TRAILING_EDGE:
        # Dense near x=1 (trailing edge)
        weights = x + 0.05
        weights /= weights.sum()
        return np.random.choice(n_total, n_obs, replace=False, p=weights)

    elif strategy == ObservationStrategy.UPPER_SURFACE:
        # Only upper surface (y > 0)
        upper_idx = np.where(y > 0.001)[0]
        if len(upper_idx) < n_obs:
            return upper_idx
        return np.random.choice(upper_idx, n_obs, replace=False)

    elif strategy == ObservationStrategy.LOWER_SURFACE:
        # Only lower surface (y < 0)
        lower_idx = np.where(y < -0.001)[0]
        if len(lower_idx) < n_obs:
            return lower_idx
        return np.random.choice(lower_idx, n_obs, replace=False)

    elif strategy == ObservationStrategy.SPARSE:
        # Very sparse: 10% of points
        n_sparse = max(10, n_total // 10)
        return np.random.choice(n_total, min(n_sparse, n_obs), replace=False)

    elif strategy == ObservationStrategy.DENSE:
        # Dense: 50% of points
        n_dense = n_total // 2
        return np.random.choice(n_total, min(n_dense, n_obs), replace=False)

    else:
        # Default to random
        return np.random.choice(n_total, n_obs, replace=False)


def perturb_background(
    cp_truth: np.ndarray,
    bias: float = 0.0,
    noise_std: float = 0.15,
    smooth_scale: float = 0.1,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate perturbed background field from truth.

    Simulates model error by adding:
    - Systematic bias
    - Spatially correlated noise

    Args:
        cp_truth: True Cp field
        bias: Systematic bias to add
        noise_std: Standard deviation of perturbation noise
        smooth_scale: Spatial correlation scale (not used in simple version)
        seed: Random seed

    Returns:
        Perturbed background Cp field
    """
    if seed is not None:
        np.random.seed(seed)

    # Add bias and random noise
    noise = np.random.normal(0, noise_std, len(cp_truth))

    # Simple smoothing using running average
    kernel_size = max(3, int(len(noise) * smooth_scale))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones(kernel_size) / kernel_size
    noise_smooth = np.convolve(noise, kernel, mode='same')

    return cp_truth + bias + noise_smooth


def create_osse_experiment(
    x_truth: np.ndarray,
    y_truth: np.ndarray,
    cp_truth: np.ndarray,
    bg_bias: float = 0.05,
    bg_noise: float = 0.15,
    obs_fraction: float = 0.2,
    obs_error: float = 0.1,
    obs_strategy: ObservationStrategy = ObservationStrategy.RANDOM,
    seed: int = 42,
) -> dict:
    """Create complete OSSE experiment setup.

    Returns dict with:
        - truth: true Cp field
        - background: perturbed background
        - observations: SyntheticObservation object
        - x, y: coordinates
    """
    # Generate background with model error
    cp_background = perturb_background(
        cp_truth, bias=bg_bias, noise_std=bg_noise, seed=seed
    )

    # Generate synthetic observations
    obs = generate_synthetic_obs(
        x_truth, y_truth, cp_truth,
        obs_fraction=obs_fraction,
        obs_error=obs_error,
        strategy=obs_strategy,
        seed=seed + 1,
    )

    return {
        "x": x_truth,
        "y": y_truth,
        "truth": cp_truth,
        "background": cp_background,
        "observations": obs,
    }
