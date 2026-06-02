#!/usr/bin/env python3
"""
Test: DeepONet-learned B matrix vs fixed Gaussian B matrix for 3DVar.

Compares:
  - Baseline: B with fixed sigma_b=0.2, length_scale=0.1 (Gaussian correlation)
  - New: B computed from DeepONet ensemble (perturbed AoA + CST coefficients)
"""

import sys, os
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from core.geometry import load_airfoil
from core.geometry.cst import airfoil_to_cst, cst_to_airfoil
from core.prediction.deeponet import DeepONetModel


def cosine_x(n):
    """Cosine spacing matching DeepONet training."""
    beta = np.linspace(0, np.pi, n)
    return 0.5 * (1 - np.cos(beta))


def load_cfd_truth(airfoil_name, aoa_target=4.0):
    """Load CFD data interpolated to DeepONet grid (200 points: 100 upper + 100 lower)."""
    cfd_dir = Path("results/cfd") / airfoil_name
    best_file, best_dist = None, float('inf')
    for cond_dir in cfd_dir.iterdir():
        cp_path = cond_dir / "cp_data.csv"
        if not cp_path.exists():
            continue
        try:
            aoa = float(cond_dir.name.split("_")[0].replace("aoa", ""))
            if abs(aoa - aoa_target) < best_dist:
                best_dist = abs(aoa - aoa_target)
                best_file = cp_path
        except:
            pass

    if best_file is None:
        return None

    data = np.loadtxt(best_file, delimiter=",", skiprows=1)
    x, y, cp = data[:, 0], data[:, 1], data[:, 2]

    # Split into upper/lower and interpolate to cosine grid
    x_half = cosine_x(100)
    up = y > 0; lo = y <= 0

    if np.sum(up) >= 3 and np.sum(lo) >= 3:
        idx_up = np.argsort(x[up]); idx_lo = np.argsort(x[lo])
        cp_upper = np.interp(x_half, x[up][idx_up], cp[up][idx_up])
        cp_lower = np.interp(x_half, x[lo][idx_lo], cp[lo][idx_lo])
    else:
        idx = np.argsort(x)
        cp_sorted = np.interp(x_half, x[idx], cp[idx])
        cp_upper = cp_sorted; cp_lower = cp_sorted

    return np.concatenate([cp_upper, cp_lower])  # 200 points


def build_gaussian_B(n, sigma_b=0.2, length_scale=0.1):
    """Baseline: fixed Gaussian correlation B matrix."""
    x_half = cosine_x(n // 2)
    x_full = np.concatenate([x_half, x_half])  # upper + lower
    B = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist = abs(x_full[i] - x_full[j])
            B[i, j] = sigma_b**2 * np.exp(-0.5 * (dist / length_scale)**2)
    return B


def build_deeponet_B(airfoil_name, aoa_deg, re=3e6, ma=0.5, n_ensemble=80):
    """New: B from DeepONet ensemble with perturbed inputs."""
    model = DeepONetModel()
    if not model.is_trained:
        raise RuntimeError("DeepONet not loaded")

    af = load_airfoil(airfoil_name)

    # Get CST coefficients
    try:
        cst_upper, cst_lower = airfoil_to_cst(af.x, af.y, n_coeffs=5)
    except:
        cst_upper = np.zeros(5)
        cst_lower = np.zeros(5)

    # Generate ensemble by perturbing AoA and CST
    rng = np.random.RandomState(42)
    ensemble = []

    for i in range(n_ensemble):
        # Perturb AoA
        aoa_pert = aoa_deg + rng.normal(0, 0.5)
        # Perturb CST coefficients
        cst_up_pert = cst_upper + rng.normal(0, 0.02, len(cst_upper))
        cst_lo_pert = cst_lower + rng.normal(0, 0.02, len(cst_lower))

        # Reconstruct airfoil from perturbed CST
        try:
            x_new = np.linspace(0, 1, 100)
            y_up = np.zeros_like(x_new)
            y_lo = np.zeros_like(x_new)
            for k, c in enumerate(cst_up_pert):
                from scipy.special import comb
                n_c = len(cst_up_pert) - 1
                y_up += c * comb(n_c, k) * x_new**k * (1 - x_new)**(n_c - k)
            y_up *= x_new**0.5 * (1 - x_new)
            for k, c in enumerate(cst_lo_pert):
                n_c = len(cst_lo_pert) - 1
                y_lo += c * comb(n_c, k) * x_new**k * (1 - x_new)**(n_c - k)
            y_lo *= x_new**0.5 * (1 - x_new)
            y_lo = -np.abs(y_lo)

            x_af = np.concatenate([x_new[::-1], x_new[1:]])
            y_af = np.concatenate([y_up[::-1], y_lo[1:]])
        except:
            x_af, y_af = af.x, af.y

        # Run DeepONet prediction
        result = model.predict(x_af, y_af, aoa_pert, re, ma)

        # Extract 200-point Cp (already upper+lower from DeepONet)
        if len(result.cp) == 200:
            ensemble.append(result.cp)
        else:
            # Fallback: interpolate to 200 points
            x_half = cosine_x(100)
            up = result.y > 0; lo = result.y <= 0
            if np.any(up) and np.any(lo):
                i_u = np.argsort(result.x[up]); i_l = np.argsort(result.x[lo])
                cp_u = np.interp(x_half, result.x[up][i_u], result.cp[up][i_u])
                cp_l = np.interp(x_half, result.x[lo][i_l], result.cp[lo][i_l])
                ensemble.append(np.concatenate([cp_u, cp_l]))

    if len(ensemble) < 10:
        raise RuntimeError(f"Only {len(ensemble)} valid ensemble members")

    ensemble = np.array(ensemble)  # (N, 200)
    ens_mean = ensemble.mean(axis=0)
    X_prime = ensemble - ens_mean  # deviations
    B = X_prime.T @ X_prime / (len(ensemble) - 1)

    # Scale B to match typical sigma_b^2 magnitude
    target_var = 0.2**2  # same as fixed B
    current_var = np.mean(np.diag(B))
    if current_var > 1e-10:
        B = B * (target_var / current_var)

    return B, ensemble


def run_3dvar(cp_bg, cp_obs, obs_idx, B, R):
    """Run 3DVar with given B matrix."""
    n = len(cp_bg)
    n_obs = len(obs_idx)

    # Observation operator H (selection matrix)
    H = np.zeros((n_obs, n))
    for i, j in enumerate(obs_idx):
        H[i, j] = 1.0

    # Innovation
    d = cp_obs - H @ cp_bg

    # Kalman gain: K = B H^T (H B H^T + R)^{-1}
    HBHT = H @ B @ H.T
    K = B @ H.T @ np.linalg.solve(HBHT + R, np.eye(n_obs))

    # Analysis
    cp_analysis = cp_bg + K @ d
    return cp_analysis


def run_experiment(airfoil_name, aoa_deg=4.0, seed=None):
    """Run OSSE experiment comparing fixed B vs DeepONet B."""
    print(f"\n--- {airfoil_name} (AoA={aoa_deg}°) ---")

    # Load truth
    cp_truth = load_cfd_truth(airfoil_name, aoa_deg)
    if cp_truth is None:
        print("  No CFD data, skipping")
        return None
    n = len(cp_truth)
    print(f"  Truth: {n} pts, Cp=[{cp_truth.min():.3f}, {cp_truth.max():.3f}]")

    # Generate background (truth + bias + noise) — different seed per airfoil
    if seed is None:
        seed = hash(airfoil_name) % 10000
    rng = np.random.RandomState(seed)
    bias = 0.05
    noise_std = 0.15
    cp_bg = cp_truth + bias + rng.normal(0, noise_std, n)

    # Generate observations (30% random sampling)
    obs_fraction = 0.3
    obs_noise = 0.05
    n_obs = int(n * obs_fraction)
    obs_idx = np.sort(rng.choice(n, n_obs, replace=False))
    cp_obs = cp_truth[obs_idx] + rng.normal(0, obs_noise, n_obs)
    R = np.eye(n_obs) * obs_noise**2

    # Background RMSE
    rmse_bg = np.sqrt(np.mean((cp_bg - cp_truth)**2))

    # Method 1: Fixed Gaussian B
    B_fixed = build_gaussian_B(n, sigma_b=0.2, length_scale=0.1)
    cp_ana_fixed = run_3dvar(cp_bg, cp_obs, obs_idx, B_fixed, R)
    rmse_fixed = np.sqrt(np.mean((cp_ana_fixed - cp_truth)**2))

    # Method 2: DeepONet B
    try:
        B_deeponet, ensemble = build_deeponet_B(airfoil_name, aoa_deg, n_ensemble=80)
        # Add small regularization
        B_deeponet += np.eye(n) * 1e-4
        cp_ana_deeponet = run_3dvar(cp_bg, cp_obs, obs_idx, B_deeponet, R)
        rmse_deeponet = np.sqrt(np.mean((cp_ana_deeponet - cp_truth)**2))
    except Exception as e:
        print(f"  DeepONet B failed: {e}")
        cp_ana_deeponet = cp_bg
        rmse_deeponet = rmse_bg
        B_deeponet = B_fixed

    # Results
    impr_fixed = (rmse_bg - rmse_fixed) / rmse_bg * 100
    impr_deeponet = (rmse_bg - rmse_deeponet) / rmse_bg * 100

    print(f"  Background RMSE:  {rmse_bg:.4f}")
    print(f"  Fixed B RMSE:     {rmse_fixed:.4f} (improvement: {impr_fixed:+.1f}%)")
    print(f"  DeepONet B RMSE:  {rmse_deeponet:.4f} (improvement: {impr_deeponet:+.1f}%)")

    return {
        "airfoil": airfoil_name, "aoa": aoa_deg,
        "rmse_bg": rmse_bg, "rmse_fixed": rmse_fixed, "rmse_deeponet": rmse_deeponet,
        "impr_fixed": impr_fixed, "impr_deeponet": impr_deeponet,
        "cp_truth": cp_truth, "cp_bg": cp_bg,
        "cp_ana_fixed": cp_ana_fixed, "cp_ana_deeponet": cp_ana_deeponet,
        "obs_idx": obs_idx, "cp_obs": cp_obs,
        "B_fixed_diag": np.diag(B_fixed), "B_deeponet_diag": np.diag(B_deeponet),
    }


def main():
    print("=" * 60)
    print("DA Innovation Test: DeepONet-Learned B Matrix")
    print("=" * 60)

    airfoils = ["naca0012", "naca2412", "naca4412", "rae2822", "e205"]
    results = []

    for af in airfoils:
        r = run_experiment(af, aoa_deg=4.0)
        if r:
            results.append(r)

    if not results:
        print("No results!")
        return

    # ===== Summary =====
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Airfoil':<12} {'BG RMSE':>10} {'Fixed B':>10} {'DeepONet B':>10} {'Fixed %':>8} {'DONet %':>8}")
    print("-" * 60)
    for r in results:
        print(f"{r['airfoil']:<12} {r['rmse_bg']:>10.4f} {r['rmse_fixed']:>10.4f} {r['rmse_deeponet']:>10.4f} {r['impr_fixed']:>+7.1f}% {r['impr_deeponet']:>+7.1f}%")

    avg_fixed = np.mean([r['impr_fixed'] for r in results])
    avg_donet = np.mean([r['impr_deeponet'] for r in results])
    print(f"\n{'Average':<12} {'':>10} {'':>10} {'':>10} {avg_fixed:>+7.1f}% {avg_donet:>+7.1f}%")

    # ===== Plot =====
    out_dir = Path("results/validation")
    out_dir.mkdir(parents=True, exist_ok=True)

    n_af = len(results)
    fig, axes = plt.subplots(n_af, 3, figsize=(18, 4 * n_af))
    if n_af == 1:
        axes = axes.reshape(1, -1)

    x_half = cosine_x(100)

    for i, r in enumerate(results):
        n_half = len(r['cp_truth']) // 2

        # Col 1: Cp comparison
        ax = axes[i, 0]
        ax.plot(x_half, r['cp_truth'][:n_half], 'k-', lw=2, label='Truth Upper')
        ax.plot(x_half, r['cp_truth'][n_half:], 'k--', lw=2, label='Truth Lower')
        ax.plot(x_half, r['cp_bg'][:n_half], 'gray', lw=1, alpha=0.5, label='Background')
        ax.plot(x_half, r['cp_ana_fixed'][:n_half], 'b-', lw=1.5, label=f'Fixed B ({r["impr_fixed"]:+.1f}%)')
        ax.plot(x_half, r['cp_ana_deeponet'][:n_half], 'r-', lw=1.5, label=f'DeepONet B ({r["impr_deeponet"]:+.1f}%)')
        ax.scatter(x_half[r['obs_idx'][r['obs_idx'] < n_half]],
                   r['cp_obs'][r['obs_idx'] < n_half], c='green', s=15, zorder=5, label='Obs')
        ax.invert_yaxis(); ax.set_xlabel('x/c'); ax.set_ylabel('Cp')
        ax.set_title(f'{r["airfoil"].upper()} — Cp (Upper Surface)')
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

        # Col 2: Absolute error
        ax = axes[i, 1]
        err_fixed = np.abs(r['cp_ana_fixed'] - r['cp_truth'])
        err_donet = np.abs(r['cp_ana_deeponet'] - r['cp_truth'])
        ax.plot(x_half, err_fixed[:n_half], 'b-', label=f'Fixed B (RMSE={r["rmse_fixed"]:.4f})')
        ax.plot(x_half, err_donet[:n_half], 'r-', label=f'DeepONet B (RMSE={r["rmse_deeponet"]:.4f})')
        ax.set_xlabel('x/c'); ax.set_ylabel('|Error|')
        ax.set_title(f'{r["airfoil"].upper()} — Absolute Error (Upper)')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

        # Col 3: B matrix diagonal
        ax = axes[i, 2]
        ax.plot(r['B_fixed_diag'][:n_half], 'b-', label='Fixed B diag')
        ax.plot(r['B_deeponet_diag'][:n_half], 'r-', label='DeepONet B diag')
        ax.set_xlabel('Grid point'); ax.set_ylabel('B diagonal')
        ax.set_title(f'{r["airfoil"].upper()} — B Matrix Diagonal')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.suptitle('3DVar: Fixed Gaussian B vs DeepONet-Learned B', fontsize=16, y=1.01)
    plt.tight_layout()
    fig.savefig(out_dir / "da_deeponet_B_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nPlot saved: {out_dir / 'da_deeponet_B_comparison.png'}")

    # Bar chart summary
    fig, ax = plt.subplots(figsize=(10, 5))
    x_pos = np.arange(len(results))
    w = 0.35
    ax.bar(x_pos - w/2, [r['impr_fixed'] for r in results], w, label='Fixed Gaussian B', color='steelblue')
    ax.bar(x_pos + w/2, [r['impr_deeponet'] for r in results], w, label='DeepONet B', color='tomato')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([r['airfoil'].upper() for r in results])
    ax.set_ylabel('RMSE Improvement (%)')
    ax.set_title('3DVar RMSE Improvement: Fixed B vs DeepONet-Learned B')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=0, color='black', lw=0.5)
    fig.savefig(out_dir / "da_deeponet_B_summary.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Summary saved: {out_dir / 'da_deeponet_B_summary.png'}")


if __name__ == "__main__":
    main()
