"""Data Assimilation module for airfoil Cp reconstruction.

This module provides:
- OSSE framework for synthetic observation generation
- DA algorithms (3D-Var, EnKF, ETKF, LETKF)
- Evaluation metrics and diagnostics
"""

from .osse import (
    generate_synthetic_obs,
    perturb_background,
    create_osse_experiment,
    ObservationStrategy,
    SyntheticObservation,
)
from .algorithms import (
    run_3dvar,
    run_3dvar_full,
    run_enkf,
    run_etkf,
    run_letkf,
    DAResult,
)
from .metrics import (
    compute_rmse,
    compute_correlation,
    compute_bias,
    compute_mae,
    evaluate_analysis,
    evaluate_at_observations,
    compute_spread_skill_ratio,
    summarize_experiment,
    DAMetrics,
)

__all__ = [
    # OSSE
    "generate_synthetic_obs",
    "perturb_background",
    "create_osse_experiment",
    "ObservationStrategy",
    "SyntheticObservation",
    # Algorithms
    "run_3dvar",
    "run_3dvar_full",
    "run_enkf",
    "run_etkf",
    "run_letkf",
    "DAResult",
    # Metrics
    "compute_rmse",
    "compute_correlation",
    "compute_bias",
    "compute_mae",
    "evaluate_analysis",
    "evaluate_at_observations",
    "compute_spread_skill_ratio",
    "summarize_experiment",
    "DAMetrics",
]
