#!/usr/bin/env python3
"""
DA Innovation: Multi-Fidelity EnKF (DeepONet LF + CFD HF)

Compare:
  1. Standard EnKF (noise perturbation)
  2. DeepONet-only EnKF (200 LF members)
  3. Multi-Fidelity EnKF (LF correlation + HF variance)
"""

import sys, os, glob
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

from core.geometry import load_airfoil
from core.prediction.deeponet import DeepONetModel


def cosine_x(n):
    beta = np.linspace(0, np.pi, n)
    return 0.5 * (1 - np.cos(beta))


def load_cfd_truth(airfoil, aoa_target=4.0, n_half=100):
    x_half = cosine_x(n_half)
    cfd_dir = Path("results/cfd") / airfoil
    best_file, best_dist = None, float('inf')
    for cond_dir in cfd_dir.iterdir():
        cp_path = cond_dir / "cp_data.csv"
        if not cp_path.exists(): continue
        try:
            aoa = float(cond_dir.name.split("_")[0].replace("aoa", ""))
            if abs(aoa - aoa_target) < best_dist:
                best_dist = abs(aoa - aoa_target)
                best_file = cp_path
        except: pass
    if not best_file: return None
    data = np.loadtxt(best_file, delimiter=",", skiprows=1)
    x, y, cp = data[:, 0], data[:, 1], data[:, 2]
    up = y > 0; lo = y <= 0
    if np.sum(up) < 3 or np.sum(lo) < 3: return None
    i_up = np.argsort(x[up]); i_lo = np.argsort(x[lo])
    return np.concatenate([
        np.interp(x_half, x[up][i_up], cp[up][i_up]),
        np.interp(x_half, x[lo][i_lo], cp[lo][i_lo]),
    ])


def load_cfd_ensemble(airfoil, n_half=100):
    """Load multiple CFD conditions as HF ensemble members."""
    x_half = cosine_x(n_half)
    cfd_dir = Path("results/cfd") / airfoil
    members = []
    for cond_dir in sorted(cfd_dir.iterdir()):
        cp_path = cond_dir / "cp_data.csv"
        if not cp_path.exists(): continue
        try:
            data = np.loadtxt(cp_path, delimiter=",", skiprows=1)
            x, y, cp = data[:, 0], data[:, 1], data[:, 2]
            up = y > 0; lo = y <= 0
            if np.sum(up) < 3 or np.sum(lo) < 3: continue
            i_up = np.argsort(x[up]); i_lo = np.argsort(x[lo])
            cp_vec = np.concatenate([
                np.interp(x_half, x[up][i_up], cp[up][i_up]),
                np.interp(x_half, x[lo][i_lo], cp[lo][i_lo]),
            ])
            members.append(cp_vec)
        except: continue
    return np.array(members) if members else None


def generate_deeponet_ensemble(airfoil, aoa_center=4.0, n_members=200):
    """Generate LF ensemble from DeepONet with perturbed inputs."""
    model = DeepONetModel()
    if not model.is_trained: return None
    af = load_airfoil(airfoil).interpolate(100)
    rng = np.random.RandomState(42)
    ensemble = []
    for i in range(n_members):
        aoa = aoa_center + rng.normal(0, 1.5)
        re = 3e6 * (1 + rng.normal(0, 0.05))
        ma = 0.5
        result = model.predict(af.x, af.y, aoa, re, ma)
        # Get 200-point vector
        up = result.y > 0; lo = result.y <= 0
        if np.any(up) and np.any(lo):
            x_half = cosine_x(100)
            i_u = np.argsort(result.x[up]); i_l = np.argsort(result.x[lo])
            cp_u = np.interp(x_half, result.x[up][i_u], result.cp[up][i_u])
            cp_l = np.interp(x_half, result.x[lo][i_l], result.cp[lo][i_l])
            ensemble.append(np.concatenate([cp_u, cp_l]))
    return np.array(ensemble)


def enkf_update(cp_bg, obs_idx, cp_obs, P_bg, obs_noise=0.05):
    """EnKF-style update with given background covariance."""
    n = len(cp_bg)
    n_obs = len(obs_idx)
    H = np.zeros((n_obs, n))
    for i, j in enumerate(obs_idx): H[i, j] = 1.0
    R = np.eye(n_obs) * obs_noise**2
    K = P_bg @ H.T @ np.linalg.solve(H @ P_bg @ H.T + R, np.eye(n_obs))
    return cp_bg + K @ (cp_obs - H @ cp_bg)


def run_experiment(airfoil, aoa_deg=4.0):
    print(f"\n--- {airfoil} ---")
    cp_truth = load_cfd_truth(airfoil, aoa_deg)
    if cp_truth is None:
        print("  No CFD truth, skipping"); return None
    n = len(cp_truth)

    seed = hash(airfoil) % 10000
    rng = np.random.RandomState(seed)
    cp_bg = cp_truth + 0.05 + rng.normal(0, 0.15, n)
    n_obs = int(0.3 * n)
    obs_idx = np.sort(rng.choice(n, n_obs, replace=False))
    cp_obs = cp_truth[obs_idx] + rng.normal(0, 0.05, n_obs)
    rmse_bg = np.sqrt(np.mean((cp_bg - cp_truth)**2))

    # Method 1: Standard EnKF (noise perturbation)
    ens_std = cp_bg[None, :] + rng.normal(0, 0.2, (50, n))
    P_std = np.cov(ens_std, rowvar=False) + np.eye(n) * 1e-4
    cp_std = enkf_update(cp_bg, obs_idx, cp_obs, P_std)
    rmse_std = np.sqrt(np.mean((cp_std - cp_truth)**2))

    # Method 2: DeepONet-only EnKF (200 LF members)
    ens_lf = generate_deeponet_ensemble(airfoil, aoa_deg, n_members=200)
    if ens_lf is None or len(ens_lf) < 10:
        print("  DeepONet ensemble failed"); return None
    P_lf = np.cov(ens_lf, rowvar=False) + np.eye(n) * 1e-4
    # Scale to match sigma_b
    P_lf *= (0.2**2) / (np.mean(np.diag(P_lf)) + 1e-10)
    cp_lf = enkf_update(cp_bg, obs_idx, cp_obs, P_lf)
    rmse_lf = np.sqrt(np.mean((cp_lf - cp_truth)**2))

    # Method 3: Multi-Fidelity (LF correlation + HF variance)
    ens_hf = load_cfd_ensemble(airfoil)
    if ens_hf is not None and len(ens_hf) >= 3:
        P_hf_diag = np.var(ens_hf, axis=0)
        P_lf_diag = np.var(ens_lf, axis=0) + 1e-10
        # Correlation from LF (better sampled), variance from HF (more accurate)
        corr_lf = P_lf / np.sqrt(np.outer(P_lf_diag, P_lf_diag) + 1e-10)
        P_mf = corr_lf * np.sqrt(np.outer(P_hf_diag, P_hf_diag))
        # Scale
        P_mf *= (0.2**2) / (np.mean(np.diag(P_mf)) + 1e-10)
        P_mf += np.eye(n) * 1e-4
    else:
        # Fallback: blend LF with standard
        P_mf = 0.7 * P_lf + 0.3 * P_std
    cp_mf = enkf_update(cp_bg, obs_idx, cp_obs, P_mf)
    rmse_mf = np.sqrt(np.mean((cp_mf - cp_truth)**2))

    impr = lambda r: (rmse_bg - r) / rmse_bg * 100
    print(f"  BG: {rmse_bg:.4f}")
    print(f"  Std EnKF:    {rmse_std:.4f} ({impr(rmse_std):+.1f}%)")
    print(f"  DeepONet:    {rmse_lf:.4f} ({impr(rmse_lf):+.1f}%)")
    print(f"  Multi-Fid:   {rmse_mf:.4f} ({impr(rmse_mf):+.1f}%)")

    return {
        "airfoil": airfoil, "rmse_bg": rmse_bg,
        "rmse_std": rmse_std, "rmse_lf": rmse_lf, "rmse_mf": rmse_mf,
        "impr_std": impr(rmse_std), "impr_lf": impr(rmse_lf), "impr_mf": impr(rmse_mf),
        "cp_truth": cp_truth, "cp_bg": cp_bg,
        "cp_std": cp_std, "cp_lf": cp_lf, "cp_mf": cp_mf,
    }


def main():
    print("=" * 60)
    print("DA Innovation: Multi-Fidelity EnKF")
    print("=" * 60)

    airfoils = ["naca0012", "naca2412", "naca4412", "rae2822", "e205"]
    results = []
    for af in airfoils:
        r = run_experiment(af)
        if r: results.append(r)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Airfoil':<12} {'BG':>8} {'StdEnKF':>9} {'DONet':>9} {'MF-EnKF':>9} {'Std%':>7} {'DON%':>7} {'MF%':>7}")
    print("-" * 65)
    for r in results:
        print(f"{r['airfoil']:<12} {r['rmse_bg']:>8.4f} {r['rmse_std']:>9.4f} {r['rmse_lf']:>9.4f} {r['rmse_mf']:>9.4f} {r['impr_std']:>+6.1f}% {r['impr_lf']:>+6.1f}% {r['impr_mf']:>+6.1f}%")

    print(f"\n{'Average':<12} {'':>8} {'':>9} {'':>9} {'':>9} "
          f"{np.mean([r['impr_std'] for r in results]):>+6.1f}% "
          f"{np.mean([r['impr_lf'] for r in results]):>+6.1f}% "
          f"{np.mean([r['impr_mf'] for r in results]):>+6.1f}%")

    # Bar chart
    out_dir = Path("results/validation")
    fig, ax = plt.subplots(figsize=(12, 5))
    x_pos = np.arange(len(results))
    w = 0.25
    ax.bar(x_pos - w, [r['impr_std'] for r in results], w, label='Standard EnKF', color='steelblue')
    ax.bar(x_pos, [r['impr_lf'] for r in results], w, label='DeepONet EnKF', color='orange')
    ax.bar(x_pos + w, [r['impr_mf'] for r in results], w, label='Multi-Fidelity EnKF', color='tomato')
    ax.set_xticks(x_pos); ax.set_xticklabels([r['airfoil'].upper() for r in results])
    ax.set_ylabel('RMSE Improvement (%)'); ax.set_title('EnKF Comparison: Standard vs DeepONet vs Multi-Fidelity')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y'); ax.axhline(y=0, color='black', lw=0.5)
    fig.savefig(out_dir / "da_multifidelity_enkf_summary.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nPlot saved: {out_dir / 'da_multifidelity_enkf_summary.png'}")


if __name__ == "__main__":
    main()
