"""Evaluation metrics for data assimilation.

Provides RMSE, correlation, spread-skill ratio, and other diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
from scipy.interpolate import griddata


@dataclass
class DAMetrics:
    """Container for DA evaluation metrics."""
    rmse_background: float      # RMSE of background vs truth
    rmse_analysis: float        # RMSE of analysis vs truth
    improvement: float          # Relative improvement (%)
    correlation_bg: float       # Correlation of background vs truth
    correlation_ana: float      # Correlation of analysis vs truth
    max_error_bg: float         # Maximum absolute error (background)
    max_error_ana: float        # Maximum absolute error (analysis)
    mean_increment: float       # Mean analysis increment
    std_increment: float        # Std of analysis increment
    n_points: int               # Number of evaluation points


def compute_rmse(
    pred: np.ndarray,
    truth: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> float:
    """Compute root mean square error.

    Args:
        pred: Predicted values
        truth: True values
        weights: Optional weights for weighted RMSE

    Returns:
        RMSE value
    """
    diff = pred - truth
    if weights is not None:
        return np.sqrt(np.average(diff**2, weights=weights))
    return np.sqrt(np.mean(diff**2))


def compute_correlation(
    pred: np.ndarray,
    truth: np.ndarray,
) -> float:
    """Compute Pearson correlation coefficient.

    Args:
        pred: Predicted values
        truth: True values

    Returns:
        Correlation coefficient (-1 to 1)
    """
    if len(pred) < 2:
        return np.nan

    pred_centered = pred - pred.mean()
    truth_centered = truth - truth.mean()

    numerator = np.sum(pred_centered * truth_centered)
    denominator = np.sqrt(np.sum(pred_centered**2) * np.sum(truth_centered**2))

    if denominator < 1e-10:
        return np.nan

    return numerator / denominator


def compute_bias(
    pred: np.ndarray,
    truth: np.ndarray,
) -> float:
    """Compute mean bias (pred - truth).

    Args:
        pred: Predicted values
        truth: True values

    Returns:
        Mean bias
    """
    return np.mean(pred - truth)


def compute_mae(
    pred: np.ndarray,
    truth: np.ndarray,
) -> float:
    """Compute mean absolute error.

    Args:
        pred: Predicted values
        truth: True values

    Returns:
        MAE value
    """
    return np.mean(np.abs(pred - truth))


def evaluate_analysis(
    x_bg: np.ndarray,
    y_bg: np.ndarray,
    cp_background: np.ndarray,
    cp_analysis: np.ndarray,
    cp_truth: np.ndarray,
    x_truth: Optional[np.ndarray] = None,
    y_truth: Optional[np.ndarray] = None,
) -> DAMetrics:
    """Evaluate DA analysis against truth.

    If truth is on a different grid, interpolates to background grid.

    Args:
        x_bg, y_bg: Background grid coordinates
        cp_background: Background Cp field
        cp_analysis: Analysis Cp field
        cp_truth: True Cp field
        x_truth, y_truth: Truth grid coordinates (optional, defaults to bg grid)

    Returns:
        DAMetrics object with comprehensive evaluation
    """
    # If truth is on different grid, interpolate to background grid
    if x_truth is not None and y_truth is not None:
        cp_truth_interp = griddata(
            np.column_stack([x_truth, y_truth]),
            cp_truth,
            np.column_stack([x_bg, y_bg]),
            method='linear',
            fill_value=np.nan
        )
        valid = ~np.isnan(cp_truth_interp)
        cp_truth_eval = cp_truth_interp[valid]
        cp_bg_eval = cp_background[valid]
        cp_ana_eval = cp_analysis[valid]
    else:
        # Same grid
        cp_truth_eval = cp_truth
        cp_bg_eval = cp_background
        cp_ana_eval = cp_analysis

    # RMSE
    rmse_bg = compute_rmse(cp_bg_eval, cp_truth_eval)
    rmse_ana = compute_rmse(cp_ana_eval, cp_truth_eval)

    # Improvement
    if rmse_bg > 1e-10:
        improvement = (rmse_bg - rmse_ana) / rmse_bg * 100
    else:
        improvement = 0.0

    # Correlation
    corr_bg = compute_correlation(cp_bg_eval, cp_truth_eval)
    corr_ana = compute_correlation(cp_ana_eval, cp_truth_eval)

    # Max error
    max_err_bg = np.max(np.abs(cp_bg_eval - cp_truth_eval))
    max_err_ana = np.max(np.abs(cp_ana_eval - cp_truth_eval))

    # Increment statistics
    increment = cp_ana_eval - cp_bg_eval

    return DAMetrics(
        rmse_background=rmse_bg,
        rmse_analysis=rmse_ana,
        improvement=improvement,
        correlation_bg=corr_bg,
        correlation_ana=corr_ana,
        max_error_bg=max_err_bg,
        max_error_ana=max_err_ana,
        mean_increment=np.mean(increment),
        std_increment=np.std(increment),
        n_points=len(cp_truth_eval),
    )


def evaluate_at_observations(
    x_bg: np.ndarray,
    y_bg: np.ndarray,
    cp_background: np.ndarray,
    cp_analysis: np.ndarray,
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    cp_obs: np.ndarray,
) -> Dict[str, float]:
    """Evaluate analysis at observation locations.

    Args:
        x_bg, y_bg: Background grid coordinates
        cp_background: Background Cp field
        cp_analysis: Analysis Cp field
        x_obs, y_obs: Observation coordinates
        cp_obs: Observed Cp values

    Returns:
        Dict with evaluation metrics at obs locations
    """
    # Interpolate to observation locations
    cp_bg_at_obs = griddata(
        np.column_stack([x_bg, y_bg]),
        cp_background,
        np.column_stack([x_obs, y_obs]),
        method='linear',
        fill_value=np.nan
    )

    cp_ana_at_obs = griddata(
        np.column_stack([x_bg, y_bg]),
        cp_analysis,
        np.column_stack([x_obs, y_obs]),
        method='linear',
        fill_value=np.nan
    )

    # Filter valid points
    valid = ~np.isnan(cp_bg_at_obs) & ~np.isnan(cp_ana_at_obs)

    if not np.any(valid):
        return {
            "rmse_bg": np.nan,
            "rmse_ana": np.nan,
            "improvement": np.nan,
            "n_valid": 0,
        }

    cp_obs_valid = cp_obs[valid]
    cp_bg_valid = cp_bg_at_obs[valid]
    cp_ana_valid = cp_ana_at_obs[valid]

    rmse_bg = compute_rmse(cp_bg_valid, cp_obs_valid)
    rmse_ana = compute_rmse(cp_ana_valid, cp_obs_valid)

    if rmse_bg > 1e-10:
        improvement = (rmse_bg - rmse_ana) / rmse_bg * 100
    else:
        improvement = 0.0

    return {
        "rmse_bg": rmse_bg,
        "rmse_ana": rmse_ana,
        "improvement": improvement,
        "correlation_bg": compute_correlation(cp_bg_valid, cp_obs_valid),
        "correlation_ana": compute_correlation(cp_ana_valid, cp_obs_valid),
        "n_valid": int(np.sum(valid)),
    }


def compute_spread_skill_ratio(
    ensemble: np.ndarray,
    truth: np.ndarray,
) -> float:
    """Compute spread-skill ratio for ensemble verification.

    A well-calibrated ensemble has spread/skill ratio near 1.0.

    Args:
        ensemble: Ensemble array of shape (n_members, n_points)
        truth: True values of shape (n_points,)

    Returns:
        Spread-skill ratio
    """
    # Spread: ensemble standard deviation
    spread = np.mean(ensemble.std(axis=0))

    # Skill: RMSE of ensemble mean
    ens_mean = ensemble.mean(axis=0)
    skill = compute_rmse(ens_mean, truth)

    if skill < 1e-10:
        return np.nan

    return spread / skill


def compute_crps(
    ensemble: np.ndarray,
    truth: np.ndarray,
) -> float:
    """Compute Continuous Ranked Probability Score.

    CRPS measures how well the ensemble PDF matches observations.
    Lower is better.

    Args:
        ensemble: Ensemble array of shape (n_members, n_points)
        truth: True values of shape (n_points,)

    Returns:
        Mean CRPS
    """
    n_members, n_points = ensemble.shape
    crps_sum = 0.0

    for i in range(n_points):
        ens_sorted = np.sort(ensemble[:, i])
        obs = truth[i]

        # CRPS = integral of (F(x) - H(x-obs))^2 dx
        # where F is ensemble CDF, H is Heaviside function

        # Approximate using ensemble members
        crps_point = 0.0
        for j in range(n_members):
            if ens_sorted[j] < obs:
                crps_point += (j / n_members - 0)**2 * (ens_sorted[min(j+1, n_members-1)] - ens_sorted[j])
            else:
                crps_point += (j / n_members - 1)**2 * (ens_sorted[min(j+1, n_members-1)] - ens_sorted[j])

        crps_sum += crps_point

    return crps_sum / n_points


def summarize_experiment(
    metrics_list: list,
    algorithm_names: list,
) -> Dict[str, Dict[str, float]]:
    """Summarize results from multiple DA experiments.

    Args:
        metrics_list: List of DAMetrics objects
        algorithm_names: List of algorithm names

    Returns:
        Summary dict organized by algorithm
    """
    summary = {}

    for metrics, name in zip(metrics_list, algorithm_names):
        summary[name] = {
            "rmse_bg": metrics.rmse_background,
            "rmse_ana": metrics.rmse_analysis,
            "improvement_pct": metrics.improvement,
            "correlation_ana": metrics.correlation_ana,
            "max_error_ana": metrics.max_error_ana,
        }

    # Add ranking
    if len(metrics_list) > 1:
        improvements = [m.improvement for m in metrics_list]
        ranks = np.argsort(np.argsort(-np.array(improvements))) + 1
        for i, name in enumerate(algorithm_names):
            summary[name]["rank"] = int(ranks[i])

    return summary
