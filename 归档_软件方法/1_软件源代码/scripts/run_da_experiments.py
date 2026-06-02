#!/usr/bin/env python3
"""Run OSSE-based Data Assimilation experiments.

This script:
1. Loads CFD truth data for selected airfoils
2. Creates synthetic observations using various strategies
3. Runs DA algorithms (3DVar, EnKF, ETKF, LETKF)
4. Evaluates performance and generates comparison report
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.assimilation import (
    generate_synthetic_obs,
    perturb_background,
    create_osse_experiment,
    ObservationStrategy,
    run_3dvar,
    run_enkf,
    run_etkf,
    run_letkf,
    evaluate_analysis,
    evaluate_at_observations,
    summarize_experiment,
    DAMetrics,
)

# Paths
CFD_RESULTS_DIR = PROJECT_ROOT / "results" / "cfd"
DA_RESULTS_DIR = PROJECT_ROOT / "results" / "da"


def load_cfd_data(airfoil: str, condition_id: str = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load CFD Cp data for an airfoil.

    Args:
        airfoil: Airfoil name (e.g., 'naca0012')
        condition_id: Specific condition (defaults to first available)

    Returns:
        x, y, cp arrays
    """
    airfoil_dir = CFD_RESULTS_DIR / airfoil

    if not airfoil_dir.exists():
        raise FileNotFoundError(f"No CFD data for {airfoil}")

    if condition_id:
        cp_file = airfoil_dir / condition_id / "cp_data.csv"
    else:
        # Find first available condition
        for d in sorted(airfoil_dir.iterdir()):
            if d.is_dir() and (d / "cp_data.csv").exists():
                cp_file = d / "cp_data.csv"
                condition_id = d.name
                break
        else:
            raise FileNotFoundError(f"No Cp data found for {airfoil}")

    data = np.loadtxt(cp_file, delimiter=",", skiprows=1)
    return data[:, 0], data[:, 1], data[:, 2]


def run_single_experiment(
    airfoil: str,
    obs_strategy: ObservationStrategy = ObservationStrategy.RANDOM,
    obs_fraction: float = 0.3,
    obs_error: float = 0.05,
    bg_bias: float = 0.1,
    bg_noise: float = 0.25,
    n_ensemble: int = 100,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """Run a single OSSE experiment with multiple DA algorithms.

    Args:
        airfoil: Airfoil name
        obs_strategy: Observation sampling strategy
        obs_fraction: Fraction of points to observe
        obs_error: Observation noise std
        bg_bias: Background systematic bias
        bg_noise: Background random noise std
        n_ensemble: Ensemble size for EnKF/ETKF/LETKF
        seed: Random seed
        verbose: Print progress

    Returns:
        Dict with results for all algorithms
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Running OSSE for: {airfoil}")
        print(f"Strategy: {obs_strategy.value}, Obs fraction: {obs_fraction}")
        print(f"Obs error: {obs_error}, Bg bias: {bg_bias}, Bg noise: {bg_noise}")
        print(f"{'='*60}")

    # Load CFD truth
    x_truth, y_truth, cp_truth = load_cfd_data(airfoil)

    if verbose:
        print(f"Loaded {len(cp_truth)} points, Cp range: [{cp_truth.min():.3f}, {cp_truth.max():.3f}]")

    # Create OSSE experiment
    osse = create_osse_experiment(
        x_truth, y_truth, cp_truth,
        bg_bias=bg_bias,
        bg_noise=bg_noise,
        obs_fraction=obs_fraction,
        obs_error=obs_error,
        obs_strategy=obs_strategy,
        seed=seed,
    )

    obs = osse["observations"]
    cp_bg = osse["background"]

    if verbose:
        print(f"Generated {len(obs.cp_obs)} observations")
        bg_rmse = np.sqrt(np.mean((cp_bg - cp_truth)**2))
        print(f"Background RMSE (vs truth): {bg_rmse:.4f}")

    # Run DA algorithms with optimized parameters
    # Key insight: sigma_b for ensemble methods should be smaller than bg_noise
    # to avoid over-spreading the ensemble
    results = {}
    algorithms = [
        ("3dvar", lambda: run_3dvar(
            x_truth, y_truth, cp_bg,
            obs.x, obs.y, obs.cp_obs,
            sigma_b=0.2, sigma_o=obs_error,  # sigma_b tuned for 3DVar
        )),
        ("enkf", lambda: run_enkf(
            x_truth, y_truth, cp_bg,
            obs.x, obs.y, obs.cp_obs,
            sigma_b=0.02, sigma_o=obs_error,  # smaller sigma_b for EnKF
            n_ensemble=n_ensemble, seed=seed,
        )),
        ("etkf", lambda: run_etkf(
            x_truth, y_truth, cp_bg,
            obs.x, obs.y, obs.cp_obs,
            sigma_b=0.02, sigma_o=obs_error,  # smaller sigma_b for ETKF
            n_ensemble=n_ensemble, seed=seed,
        )),
        ("letkf", lambda: run_letkf(
            x_truth, y_truth, cp_bg,
            obs.x, obs.y, obs.cp_obs,
            sigma_b=0.05, sigma_o=obs_error,  # LETKF is robust to larger sigma_b
            n_ensemble=n_ensemble, seed=seed,
            localization_radius=0.15,  # optimized localization radius
        )),
    ]

    for name, algo_fn in algorithms:
        if verbose:
            print(f"\nRunning {name.upper()}...", end=" ")

        try:
            da_result = algo_fn()

            # Evaluate against truth
            metrics = evaluate_analysis(
                x_truth, y_truth,
                da_result.cp_background,
                da_result.cp_analysis,
                cp_truth,
            )

            # Evaluate at observations
            obs_metrics = evaluate_at_observations(
                x_truth, y_truth,
                da_result.cp_background,
                da_result.cp_analysis,
                obs.x, obs.y, obs.cp_obs,
            )

            results[name] = {
                "da_result": da_result,
                "metrics": metrics,
                "obs_metrics": obs_metrics,
            }

            if verbose:
                print(f"RMSE: {metrics.rmse_analysis:.4f} "
                      f"(improvement: {metrics.improvement:+.1f}%)")

        except Exception as e:
            if verbose:
                print(f"FAILED: {e}")
            results[name] = {"error": str(e)}

    return {
        "airfoil": airfoil,
        "osse": osse,
        "results": results,
        "config": {
            "obs_strategy": obs_strategy.value,
            "obs_fraction": obs_fraction,
            "obs_error": obs_error,
            "bg_bias": bg_bias,
            "bg_noise": bg_noise,
            "n_ensemble": n_ensemble,
            "seed": seed,
        }
    }


def run_sensitivity_study(
    airfoil: str,
    parameter: str = "obs_fraction",
    values: List = None,
    base_config: Dict = None,
    verbose: bool = True,
) -> List[Dict]:
    """Run sensitivity study varying one parameter.

    Args:
        airfoil: Airfoil name
        parameter: Parameter to vary
        values: List of values to test
        base_config: Base configuration dict
        verbose: Print progress

    Returns:
        List of experiment results
    """
    if base_config is None:
        base_config = {
            "obs_fraction": 0.2,
            "obs_error": 0.1,
            "bg_bias": 0.05,
            "bg_noise": 0.15,
            "n_ensemble": 50,
            "seed": 42,
        }

    if values is None:
        if parameter == "obs_fraction":
            values = [0.05, 0.1, 0.2, 0.3, 0.5]
        elif parameter == "obs_error":
            values = [0.05, 0.1, 0.15, 0.2, 0.3]
        elif parameter == "bg_noise":
            values = [0.05, 0.1, 0.15, 0.2, 0.3]
        elif parameter == "n_ensemble":
            values = [10, 20, 50, 100]
        else:
            raise ValueError(f"Unknown parameter: {parameter}")

    if verbose:
        print(f"\n{'#'*60}")
        print(f"Sensitivity study: {parameter}")
        print(f"Values: {values}")
        print(f"{'#'*60}")

    results = []
    for val in values:
        config = base_config.copy()
        config[parameter] = val

        if verbose:
            print(f"\n--- {parameter} = {val} ---")

        exp = run_single_experiment(
            airfoil,
            obs_strategy=ObservationStrategy.RANDOM,
            verbose=verbose,
            **config,
        )
        exp["varied_param"] = parameter
        exp["varied_value"] = val
        results.append(exp)

    return results


def generate_report(
    experiments: List[Dict],
    output_dir: Path = None,
) -> pd.DataFrame:
    """Generate summary report from experiments.

    Args:
        experiments: List of experiment results
        output_dir: Optional directory to save results

    Returns:
        Summary DataFrame
    """
    rows = []

    for exp in experiments:
        airfoil = exp["airfoil"]
        config = exp["config"]

        for algo, result in exp["results"].items():
            if "error" in result:
                continue

            metrics = result["metrics"]
            row = {
                "airfoil": airfoil,
                "algorithm": algo,
                "obs_strategy": config["obs_strategy"],
                "obs_fraction": config["obs_fraction"],
                "obs_error": config["obs_error"],
                "bg_noise": config["bg_noise"],
                "rmse_bg": metrics.rmse_background,
                "rmse_ana": metrics.rmse_analysis,
                "improvement_pct": metrics.improvement,
                "correlation_ana": metrics.correlation_ana,
            }

            # Add varied parameter if present
            if "varied_param" in exp:
                row["varied_param"] = exp["varied_param"]
                row["varied_value"] = exp["varied_value"]

            rows.append(row)

    df = pd.DataFrame(rows)

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_dir / "da_experiments_summary.csv", index=False)
        print(f"\nResults saved to {output_dir / 'da_experiments_summary.csv'}")

    return df


def print_summary(df: pd.DataFrame):
    """Print formatted summary of results."""
    print("\n" + "="*70)
    print("EXPERIMENT SUMMARY")
    print("="*70)

    # Best algorithm per airfoil
    print("\nBest Algorithm by Airfoil:")
    print("-"*50)
    for airfoil in df["airfoil"].unique():
        af_df = df[df["airfoil"] == airfoil]
        best = af_df.loc[af_df["improvement_pct"].idxmax()]
        print(f"  {airfoil:15s}: {best['algorithm']:8s} "
              f"({best['improvement_pct']:+.1f}% improvement)")

    # Algorithm statistics
    print("\nAlgorithm Statistics (mean over all experiments):")
    print("-"*50)
    algo_stats = df.groupby("algorithm").agg({
        "rmse_ana": "mean",
        "improvement_pct": ["mean", "std", "min", "max"],
    })
    print(algo_stats.round(3).to_string())

    # Overall best
    best = df.loc[df["improvement_pct"].idxmax()]
    print(f"\nOverall Best: {best['algorithm']} on {best['airfoil']}")
    print(f"  Improvement: {best['improvement_pct']:.1f}%")
    print(f"  RMSE: {best['rmse_bg']:.4f} -> {best['rmse_ana']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Run DA experiments")
    parser.add_argument(
        "--airfoils",
        type=str,
        default="naca0012,naca2412,rae2822",
        help="Comma-separated list of airfoils",
    )
    parser.add_argument(
        "--strategies",
        type=str,
        default="random,uniform,leading_edge",
        help="Comma-separated list of obs strategies",
    )
    parser.add_argument(
        "--sensitivity",
        type=str,
        default=None,
        help="Run sensitivity study on parameter (obs_fraction, obs_error, etc.)",
    )
    parser.add_argument(
        "--obs-fraction",
        type=float,
        default=0.2,
        help="Observation fraction (default: 0.2)",
    )
    parser.add_argument(
        "--obs-error",
        type=float,
        default=0.1,
        help="Observation error std (default: 0.1)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DA_RESULTS_DIR / "experiments",
        help="Output directory for results",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce output verbosity",
    )
    args = parser.parse_args()

    airfoils = [a.strip() for a in args.airfoils.split(",") if a.strip()]
    verbose = not args.quiet

    # Strategy mapping
    strategy_map = {
        "random": ObservationStrategy.RANDOM,
        "uniform": ObservationStrategy.UNIFORM,
        "leading_edge": ObservationStrategy.LEADING_EDGE,
        "le": ObservationStrategy.LEADING_EDGE,
        "trailing_edge": ObservationStrategy.TRAILING_EDGE,
        "te": ObservationStrategy.TRAILING_EDGE,
        "upper": ObservationStrategy.UPPER_SURFACE,
        "lower": ObservationStrategy.LOWER_SURFACE,
        "sparse": ObservationStrategy.SPARSE,
        "dense": ObservationStrategy.DENSE,
    }

    experiments = []

    if args.sensitivity:
        # Sensitivity study
        for airfoil in airfoils:
            results = run_sensitivity_study(
                airfoil,
                parameter=args.sensitivity,
                verbose=verbose,
            )
            experiments.extend(results)
    else:
        # Standard experiments with different strategies
        strategies = [strategy_map.get(s.strip().lower(), ObservationStrategy.RANDOM)
                      for s in args.strategies.split(",") if s.strip()]

        for airfoil in airfoils:
            for strategy in strategies:
                try:
                    exp = run_single_experiment(
                        airfoil,
                        obs_strategy=strategy,
                        obs_fraction=args.obs_fraction,
                        obs_error=args.obs_error,
                        verbose=verbose,
                    )
                    experiments.append(exp)
                except FileNotFoundError as e:
                    print(f"Skipping {airfoil}: {e}")

    # Generate report
    if experiments:
        df = generate_report(experiments, args.output_dir)
        print_summary(df)

        print(f"\n{'='*70}")
        print(f"Completed {len(experiments)} experiments")
        print(f"Results saved to: {args.output_dir}")
        print(f"{'='*70}")


if __name__ == "__main__":
    main()
