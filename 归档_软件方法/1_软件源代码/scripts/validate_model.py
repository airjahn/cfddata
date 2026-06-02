#!/usr/bin/env python3
"""
Validate DeepONet model against experimental data and CFD.

Generates comparison plots for thesis:
1. DeepONet vs CFD (at training conditions) - model accuracy
2. DeepONet vs Experiments (at experiment conditions) - real-world applicability
3. Error statistics summary

Usage:
    python scripts/validate_model.py
"""

import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from core.geometry import load_airfoil
from core.prediction.deeponet import DeepONetModel

RESULTS_DIR = REPO_ROOT / "results" / "validation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CFD_DIR = REPO_ROOT / "results" / "cfd"
EXP_DIR = REPO_ROOT / "data" / "experiments"


def load_cfd_data(airfoil, condition_dir):
    """Load CFD cp_data.csv and split into upper/lower."""
    path = CFD_DIR / airfoil / condition_dir / "cp_data.csv"
    if not path.exists():
        return None
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    x, y, cp = data[:, 0], data[:, 1], data[:, 2]
    return split_surfaces(x, y, cp)


def load_naca4412_exp():
    """Load NACA 4412 Coles & Wadcock experiment."""
    path = EXP_DIR / "naca4412_cp_exp.dat"
    lines = open(path).readlines()
    data_lines = [l for l in lines if not l.strip().startswith('#') and not l.strip().startswith('var') and l.strip()]
    data = np.array([[float(v) for v in l.split()] for l in data_lines])
    x, y, cp = data[:, 0], data[:, 1], data[:, 2]
    return split_surfaces(x, y, cp), {"aoa": 13.87, "re": 1.52e6, "ma": 0.0, "source": "Coles & Wadcock"}


def load_rae2822_exp():
    """Load RAE 2822 experiment."""
    path = EXP_DIR / "rae2822_cp_exp.gen"
    lines = open(path).readlines()
    # Parse: skip header, find numeric data
    data = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) == 2:
            try:
                x, cp = float(parts[0]), float(parts[1])
                if 0 <= x <= 1:
                    data.append([x, cp])
            except ValueError:
                continue
    data = np.array(data)
    x, cp = data[:, 0], data[:, 1]
    # No y data, approximate from airfoil geometry
    return {"x": x, "cp": cp}, {"aoa": 2.31, "re": 6.5e6, "ma": 0.729, "source": "RAE 2822 Case 9"}


def split_surfaces(x, y, cp):
    """Split data into upper and lower surfaces."""
    mask_up = y > 0
    mask_lo = y <= 0
    result = {}
    if np.any(mask_up):
        idx = np.argsort(x[mask_up])
        result["x_upper"] = x[mask_up][idx]
        result["cp_upper"] = cp[mask_up][idx]
    if np.any(mask_lo):
        idx = np.argsort(x[mask_lo])
        result["x_lower"] = x[mask_lo][idx]
        result["cp_lower"] = cp[mask_lo][idx]
    return result


def predict_deeponet(airfoil_name, aoa_deg, re=3e6, ma=0.5):
    """Run DeepONet prediction."""
    model = DeepONetModel()
    if not model.is_trained:
        print("ERROR: DeepONet model not loaded!")
        return None
    af = load_airfoil(airfoil_name).interpolate(100)
    result = model.predict(af.x, af.y, aoa_deg, re, ma)

    # Split into upper/lower
    mask_up = result.y > 0
    mask_lo = result.y <= 0
    out = {}
    if np.any(mask_up):
        idx = np.argsort(result.x[mask_up])
        out["x_upper"] = result.x[mask_up][idx]
        out["cp_upper"] = result.cp[mask_up][idx]
    if np.any(mask_lo):
        idx = np.argsort(result.x[mask_lo])
        out["x_lower"] = result.x[mask_lo][idx]
        out["cp_lower"] = result.cp[mask_lo][idx]
    return out


def compute_rmse(x_ref, cp_ref, x_pred, cp_pred):
    """Compute RMSE between two Cp distributions by interpolation."""
    cp_interp = np.interp(x_ref, x_pred, cp_pred)
    return np.sqrt(np.mean((cp_ref - cp_interp) ** 2))


def plot_comparison(ax, cfd=None, pred=None, exp=None, title="", show_legend=True):
    """Plot Cp comparison on given axis."""
    if cfd:
        if "x_upper" in cfd:
            ax.plot(cfd["x_upper"], cfd["cp_upper"], 'b-', lw=2, alpha=0.6, label='CFD Upper')
        if "x_lower" in cfd:
            ax.plot(cfd["x_lower"], cfd["cp_lower"], 'r-', lw=2, alpha=0.6, label='CFD Lower')

    if exp:
        if "x_upper" in exp:
            ax.plot(exp["x_upper"], exp["cp_upper"], 'bs', ms=5, mfc='none', label='Exp Upper')
        if "x_lower" in exp:
            ax.plot(exp["x_lower"], exp["cp_lower"], 'r^', ms=5, mfc='none', label='Exp Lower')
        if "x" in exp:
            ax.plot(exp["x"], exp["cp"], 'ko', ms=4, mfc='none', label='Experiment')

    if pred:
        if "x_upper" in pred:
            ax.plot(pred["x_upper"], pred["cp_upper"], 'b--', lw=2, label='DeepONet Upper')
        if "x_lower" in pred:
            ax.plot(pred["x_lower"], pred["cp_lower"], 'r--', lw=2, label='DeepONet Lower')

    ax.set_xlabel('x/c', fontsize=11)
    ax.set_ylabel('Cp', fontsize=11)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=12)
    ax.grid(True, alpha=0.3)
    if show_legend:
        ax.legend(fontsize=8, loc='best')


def main():
    print("=" * 70)
    print("DeepONet Model Validation")
    print("=" * 70)

    # ===================================================================
    # Part 1: DeepONet vs CFD (at training conditions)
    # ===================================================================
    print("\n--- Part 1: DeepONet vs CFD ---")

    test_cases = [
        ("naca0012", "aoa4.0_re3.0e6_ma0.5", 4.0),
        ("naca0012", "aoa0.0_re3.0e6_ma0.5", 0.0),
        ("naca0012", "aoa8.0_re3.0e6_ma0.5", 8.0),
        ("naca4412", "aoa4.0_re3.0e6_ma0.5", 4.0),
        ("naca4412", "aoa0.0_re3.0e6_ma0.5", 0.0),
        ("naca4412", "aoa8.0_re3.0e6_ma0.5", 8.0),
        ("rae2822",  "aoa4.0_re3.0e6_ma0.5", 4.0),
        ("rae2822",  "aoa2.0_re3.0e6_ma0.5", 2.0),
        ("e205",     "aoa4.0_re3.0e6_ma0.5", 4.0),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    axes = axes.flatten()
    stats = []

    for i, (airfoil, cond, aoa) in enumerate(test_cases):
        cfd = load_cfd_data(airfoil, cond)
        if cfd is None:
            print(f"  SKIP {airfoil}/{cond} (no CFD data)")
            continue

        pred = predict_deeponet(airfoil, aoa)
        if pred is None:
            continue

        # Compute RMSE
        rmse_up, rmse_lo = None, None
        if "x_upper" in cfd and "x_upper" in pred:
            rmse_up = compute_rmse(cfd["x_upper"], cfd["cp_upper"],
                                   pred["x_upper"], pred["cp_upper"])
        if "x_lower" in cfd and "x_lower" in pred:
            rmse_lo = compute_rmse(cfd["x_lower"], cfd["cp_lower"],
                                   pred["x_lower"], pred["cp_lower"])

        rmse_avg = np.mean([r for r in [rmse_up, rmse_lo] if r is not None])
        stats.append({"airfoil": airfoil, "aoa": aoa, "rmse_upper": rmse_up,
                       "rmse_lower": rmse_lo, "rmse_avg": rmse_avg})

        title = f"{airfoil.upper()} AoA={aoa}° (RMSE={rmse_avg:.4f})"
        plot_comparison(axes[i], cfd=cfd, pred=pred, title=title)
        print(f"  {airfoil} AoA={aoa}°: RMSE_upper={rmse_up:.4f}, RMSE_lower={rmse_lo:.4f}, avg={rmse_avg:.4f}")

    plt.suptitle("DeepONet vs CFD — Model Accuracy at Training Conditions", fontsize=16, y=1.01)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "deeponet_vs_cfd.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {RESULTS_DIR / 'deeponet_vs_cfd.png'}")

    # ===================================================================
    # Part 2: DeepONet vs Experimental Data
    # ===================================================================
    print("\n--- Part 2: DeepONet vs Experiment ---")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # --- NACA 4412 experiment ---
    exp_data, exp_meta = load_naca4412_exp()
    aoa_exp = exp_meta["aoa"]
    re_exp = exp_meta["re"]

    # Predict at experiment conditions
    pred_exp = predict_deeponet("naca4412", aoa_exp, re=re_exp, ma=0.0)

    # Also get CFD at closest available condition for reference
    cfd_close = load_cfd_data("naca4412", "aoa8.0_re3.0e6_ma0.5")

    ax = axes[0]
    plot_comparison(ax, pred=pred_exp, exp=exp_data,
                    title=f"NACA 4412: Experiment vs DeepONet\n(AoA={aoa_exp}°, Re={re_exp/1e6:.2f}M)")
    if "x_upper" in exp_data and "x_upper" in pred_exp:
        rmse = compute_rmse(exp_data["x_upper"], exp_data["cp_upper"],
                            pred_exp["x_upper"], pred_exp["cp_upper"])
        ax.text(0.02, 0.02, f'RMSE(upper)={rmse:.3f}', transform=ax.transAxes,
                fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        print(f"  NACA 4412 exp: RMSE(upper)={rmse:.3f}")

    # --- RAE 2822 experiment ---
    exp_rae, exp_rae_meta = load_rae2822_exp()
    aoa_rae = exp_rae_meta["aoa"]
    ma_rae = exp_rae_meta["ma"]

    pred_rae = predict_deeponet("rae2822", aoa_rae, re=6.5e6, ma=ma_rae)

    ax = axes[1]
    # RAE experiment doesn't have y, so show as single line
    ax.plot(exp_rae["x"], exp_rae["cp"], 'ko', ms=4, mfc='none', label='Experiment')
    if pred_rae and "x_upper" in pred_rae:
        ax.plot(pred_rae["x_upper"], pred_rae["cp_upper"], 'b--', lw=2, label='DeepONet Upper')
    if pred_rae and "x_lower" in pred_rae:
        ax.plot(pred_rae["x_lower"], pred_rae["cp_lower"], 'r--', lw=2, label='DeepONet Lower')
    ax.set_xlabel('x/c', fontsize=11)
    ax.set_ylabel('Cp', fontsize=11)
    ax.invert_yaxis()
    ax.set_title(f"RAE 2822: Experiment vs DeepONet\n(AoA={aoa_rae}°, Ma={ma_rae}, Re=6.5M)", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    note = "Note: Experiment at transonic Ma=0.729\nModel trained at Ma=0.5"
    ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

    plt.suptitle("DeepONet vs Wind Tunnel Experiments", fontsize=16, y=1.02)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "deeponet_vs_experiment.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {RESULTS_DIR / 'deeponet_vs_experiment.png'}")

    # ===================================================================
    # Part 3: DeepONet vs CFD — AoA sweep
    # ===================================================================
    print("\n--- Part 3: AoA Sweep Comparison ---")

    for airfoil in ["naca0012", "naca4412", "rae2822"]:
        fig, axes_row = plt.subplots(1, 5, figsize=(25, 5))
        aoas = [-2.0, 0.0, 2.0, 4.0, 8.0]
        aoa_rmses = []

        for j, aoa in enumerate(aoas):
            cond = f"aoa{aoa}_re3.0e6_ma0.5"
            cfd = load_cfd_data(airfoil, cond)
            pred = predict_deeponet(airfoil, aoa)
            ax = axes_row[j]

            if cfd and pred:
                rmse_vals = []
                if "x_upper" in cfd and "x_upper" in pred:
                    rmse_vals.append(compute_rmse(cfd["x_upper"], cfd["cp_upper"],
                                                   pred["x_upper"], pred["cp_upper"]))
                if "x_lower" in cfd and "x_lower" in pred:
                    rmse_vals.append(compute_rmse(cfd["x_lower"], cfd["cp_lower"],
                                                   pred["x_lower"], pred["cp_lower"]))
                rmse = np.mean(rmse_vals) if rmse_vals else 0
                aoa_rmses.append((aoa, rmse))
                plot_comparison(ax, cfd=cfd, pred=pred,
                                title=f"AoA={aoa}° (RMSE={rmse:.4f})",
                                show_legend=(j == 0))
            else:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f"AoA={aoa}°")

        plt.suptitle(f"{airfoil.upper()} — DeepONet vs CFD Across AoA Sweep", fontsize=14, y=1.02)
        plt.tight_layout()
        fig.savefig(RESULTS_DIR / f"aoa_sweep_{airfoil}.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  {airfoil}: AoA sweep saved. RMSE: {', '.join(f'{a}°={r:.4f}' for a,r in aoa_rmses)}")

    # ===================================================================
    # Part 4: Summary statistics
    # ===================================================================
    print("\n--- Summary ---")
    print(f"{'Airfoil':<12} {'AoA':>6} {'RMSE_upper':>12} {'RMSE_lower':>12} {'RMSE_avg':>10}")
    print("-" * 55)
    for s in stats:
        print(f"{s['airfoil']:<12} {s['aoa']:>6.1f} {s['rmse_upper']:>12.4f} {s['rmse_lower']:>12.4f} {s['rmse_avg']:>10.4f}")

    avg_rmse = np.mean([s['rmse_avg'] for s in stats])
    print(f"\nOverall average RMSE: {avg_rmse:.4f}")
    print(f"\nResults saved to: {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
