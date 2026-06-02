#!/usr/bin/env python3
"""Visualize Data Assimilation results.

Generates:
1. Cp distribution comparison (truth vs background vs analysis)
2. Analysis increment plot
3. Algorithm comparison bar chart
4. Sensitivity analysis plots
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from core.assimilation import (
    create_osse_experiment,
    ObservationStrategy,
    run_3dvar,
    run_enkf,
    run_etkf,
    run_letkf,
    evaluate_analysis,
)

# Paths
CFD_RESULTS_DIR = PROJECT_ROOT / "results" / "cfd"
DA_RESULTS_DIR = PROJECT_ROOT / "results" / "da"


def load_cfd_data(airfoil: str):
    """Load CFD Cp data."""
    airfoil_dir = CFD_RESULTS_DIR / airfoil
    for d in sorted(airfoil_dir.iterdir()):
        if d.is_dir() and (d / "cp_data.csv").exists():
            cp_file = d / "cp_data.csv"
            data = np.loadtxt(cp_file, delimiter=",", skiprows=1)
            return data[:, 0], data[:, 1], data[:, 2]
    raise FileNotFoundError(f"No Cp data for {airfoil}")


def plot_cp_comparison(
    x: np.ndarray,
    y: np.ndarray,
    cp_truth: np.ndarray,
    cp_bg: np.ndarray,
    cp_analysis: np.ndarray,
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    cp_obs: np.ndarray,
    title: str,
    output_path: Path,
):
    """Plot Cp distribution comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Upper surface
    upper = y > 0.001
    lower = y < -0.001

    ax = axes[0]
    if np.any(upper):
        idx = np.argsort(x[upper])
        ax.plot(x[upper][idx], cp_truth[upper][idx], 'k-', lw=2, label='Truth')
        ax.plot(x[upper][idx], cp_bg[upper][idx], 'b--', lw=1.5, alpha=0.7, label='Background')
        ax.plot(x[upper][idx], cp_analysis[upper][idx], 'r-', lw=1.5, label='Analysis')

    # Observations on upper surface
    obs_upper = y_obs > 0.001
    if np.any(obs_upper):
        ax.scatter(x_obs[obs_upper], cp_obs[obs_upper], c='green', s=30, zorder=5, label='Obs', alpha=0.6)

    ax.set_xlabel('x/c')
    ax.set_ylabel('Cp')
    ax.set_title('Upper Surface')
    ax.invert_yaxis()
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Lower surface
    ax = axes[1]
    if np.any(lower):
        idx = np.argsort(x[lower])
        ax.plot(x[lower][idx], cp_truth[lower][idx], 'k-', lw=2, label='Truth')
        ax.plot(x[lower][idx], cp_bg[lower][idx], 'b--', lw=1.5, alpha=0.7, label='Background')
        ax.plot(x[lower][idx], cp_analysis[lower][idx], 'r-', lw=1.5, label='Analysis')

    # Observations on lower surface
    obs_lower = y_obs < -0.001
    if np.any(obs_lower):
        ax.scatter(x_obs[obs_lower], cp_obs[obs_lower], c='green', s=30, zorder=5, label='Obs', alpha=0.6)

    ax.set_xlabel('x/c')
    ax.set_ylabel('Cp')
    ax.set_title('Lower Surface')
    ax.invert_yaxis()
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_increment(
    x: np.ndarray,
    y: np.ndarray,
    increment: np.ndarray,
    title: str,
    output_path: Path,
):
    """Plot analysis increment."""
    fig, ax = plt.subplots(figsize=(10, 6))

    upper = y > 0.001
    lower = y < -0.001

    if np.any(upper):
        idx = np.argsort(x[upper])
        ax.plot(x[upper][idx], increment[upper][idx], 'b-o', markersize=2, label='Upper')
    if np.any(lower):
        idx = np.argsort(x[lower])
        ax.plot(x[lower][idx], increment[lower][idx], 'r-s', markersize=2, label='Lower')

    ax.axhline(0, color='k', linestyle='--', alpha=0.5)
    ax.set_xlabel('x/c')
    ax.set_ylabel('Cp Increment (Analysis - Background)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_algorithm_comparison(
    algorithms: list,
    improvements: list,
    rmses: list,
    title: str,
    output_path: Path,
):
    """Plot algorithm comparison bar chart."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    colors = ['#2ecc71' if imp > 0 else '#e74c3c' for imp in improvements]

    # Improvement plot
    ax = axes[0]
    bars = ax.bar(algorithms, improvements, color=colors, edgecolor='black')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_ylabel('Improvement (%)')
    ax.set_title('RMSE Improvement (higher is better)')
    for bar, val in zip(bars, improvements):
        ypos = val + 0.5 if val > 0 else val - 2
        ax.text(bar.get_x() + bar.get_width()/2, ypos, f'{val:.1f}%',
                ha='center', va='bottom' if val > 0 else 'top', fontsize=10)

    # RMSE plot
    ax = axes[1]
    x = np.arange(len(algorithms))
    width = 0.35
    ax.bar(x - width/2, [r[0] for r in rmses], width, label='Background', color='#3498db', alpha=0.7)
    ax.bar(x + width/2, [r[1] for r in rmses], width, label='Analysis', color='#e74c3c', alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(algorithms)
    ax.set_ylabel('RMSE')
    ax.set_title('RMSE Before/After DA')
    ax.legend()

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def run_and_visualize(
    airfoil: str,
    output_dir: Path,
    bg_bias: float = 0.1,
    bg_noise: float = 0.25,
    obs_fraction: float = 0.3,
    obs_error: float = 0.05,
    seed: int = 42,
):
    """Run DA experiment and generate visualizations."""
    print(f"\nProcessing: {airfoil}")
    print("-" * 50)

    # Load CFD truth
    x, y, cp_truth = load_cfd_data(airfoil)

    # Create OSSE
    osse = create_osse_experiment(
        x, y, cp_truth,
        bg_bias=bg_bias,
        bg_noise=bg_noise,
        obs_fraction=obs_fraction,
        obs_error=obs_error,
        seed=seed,
    )

    obs = osse["observations"]
    cp_bg = osse["background"]

    # Create output directory
    af_out = output_dir / airfoil
    af_out.mkdir(parents=True, exist_ok=True)

    # Run all algorithms with optimized parameters
    algorithms = []
    results = []

    # 3DVar (sigma_b=0.2 gives best results)
    result = run_3dvar(x, y, cp_bg, obs.x, obs.y, obs.cp_obs, sigma_b=0.2, sigma_o=obs_error)
    metrics = evaluate_analysis(x, y, cp_bg, result.cp_analysis, cp_truth)
    algorithms.append('3DVar')
    results.append((result, metrics))

    # EnKF (sigma_b=0.02 is optimal - smaller spread)
    result = run_enkf(x, y, cp_bg, obs.x, obs.y, obs.cp_obs, sigma_b=0.02, sigma_o=obs_error, n_ensemble=100, seed=seed)
    metrics = evaluate_analysis(x, y, cp_bg, result.cp_analysis, cp_truth)
    algorithms.append('EnKF')
    results.append((result, metrics))

    # ETKF (sigma_b=0.02 is optimal)
    result = run_etkf(x, y, cp_bg, obs.x, obs.y, obs.cp_obs, sigma_b=0.02, sigma_o=obs_error, n_ensemble=100, seed=seed)
    metrics = evaluate_analysis(x, y, cp_bg, result.cp_analysis, cp_truth)
    algorithms.append('ETKF')
    results.append((result, metrics))

    # LETKF (sigma_b=0.05, localization_radius=0.15 are optimal)
    result = run_letkf(x, y, cp_bg, obs.x, obs.y, obs.cp_obs, sigma_b=0.05, sigma_o=obs_error, n_ensemble=100, seed=seed, localization_radius=0.15)
    metrics = evaluate_analysis(x, y, cp_bg, result.cp_analysis, cp_truth)
    algorithms.append('LETKF')
    results.append((result, metrics))

    # Print summary
    print(f"  Background RMSE: {results[0][1].rmse_background:.4f}")
    for algo, (res, met) in zip(algorithms, results):
        print(f"  {algo:6s}: RMSE {met.rmse_analysis:.4f} ({met.improvement:+.1f}%)")

    # Generate plots for best algorithm
    best_idx = np.argmax([m.improvement for r, m in results])
    best_result, best_metrics = results[best_idx]

    # Cp comparison plot
    plot_cp_comparison(
        x, y, cp_truth, cp_bg, best_result.cp_analysis,
        obs.x, obs.y, obs.cp_obs,
        title=f'{airfoil.upper()} - {algorithms[best_idx]} Analysis',
        output_path=af_out / 'cp_comparison.png',
    )

    # Increment plot
    plot_increment(
        x, y, best_result.cp_increment,
        title=f'{airfoil.upper()} - Analysis Increment',
        output_path=af_out / 'increment.png',
    )

    # Algorithm comparison
    improvements = [m.improvement for r, m in results]
    rmses = [(m.rmse_background, m.rmse_analysis) for r, m in results]
    plot_algorithm_comparison(
        algorithms, improvements, rmses,
        title=f'{airfoil.upper()} - Algorithm Comparison',
        output_path=af_out / 'algorithm_comparison.png',
    )

    # Save analysis data
    np.savetxt(
        af_out / 'cp_analysis.csv',
        np.column_stack([x, y, best_result.cp_analysis]),
        header='x,y,cp',
        delimiter=',',
        comments='',
    )

    return {
        'airfoil': airfoil,
        'algorithms': algorithms,
        'results': results,
    }


def main():
    parser = argparse.ArgumentParser(description="Visualize DA results")
    parser.add_argument(
        "--airfoils",
        type=str,
        default="naca0012,naca2412,rae2822",
        help="Comma-separated list of airfoils",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DA_RESULTS_DIR / "visualizations",
        help="Output directory",
    )
    args = parser.parse_args()

    airfoils = [a.strip() for a in args.airfoils.split(",") if a.strip()]
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("DA Results Visualization")
    print("=" * 60)

    all_results = []
    for airfoil in airfoils:
        try:
            result = run_and_visualize(airfoil, output_dir)
            all_results.append(result)
        except FileNotFoundError as e:
            print(f"Skipping {airfoil}: {e}")

    # Generate summary plot
    if len(all_results) > 1:
        fig, ax = plt.subplots(figsize=(12, 6))

        algorithms = all_results[0]['algorithms']
        n_airfoils = len(all_results)
        n_algos = len(algorithms)

        x = np.arange(n_airfoils)
        width = 0.8 / n_algos
        colors = plt.cm.Set2(np.linspace(0, 1, n_algos))

        for i, algo in enumerate(algorithms):
            improvements = [r['results'][i][1].improvement for r in all_results]
            offset = (i - n_algos/2 + 0.5) * width
            bars = ax.bar(x + offset, improvements, width, label=algo, color=colors[i])

        ax.set_xticks(x)
        ax.set_xticklabels([r['airfoil'].upper() for r in all_results])
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_ylabel('Improvement (%)')
        ax.set_title('DA Performance Comparison Across Airfoils')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3, axis='y')

        fig.tight_layout()
        fig.savefig(output_dir / 'summary_comparison.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"\nSaved summary: {output_dir / 'summary_comparison.png'}")

    print("\n" + "=" * 60)
    print(f"All visualizations saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
