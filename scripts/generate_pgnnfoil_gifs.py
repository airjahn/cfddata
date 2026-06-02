#!/usr/bin/env python3
"""
Generate thesis-quality PGNNfoil animated GIFs:
  - Fig 5-15: Rollout mode (prediction vs ground truth)
  - Fig 5-16: Hybrid mode (prediction vs ground truth, with OF corrections)
"""
import sys, os
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

from core.prediction import PGNNfoilModel


def extract_gt_cp_sequence(model, case_idx, num_steps):
    """Extract ground truth Cp at each timestep from dataset."""
    data = model.dataset['data'][case_idx]  # (T, 4, N)
    gt_cp_seq = []
    for t in range(min(num_steps + 1, data.shape[0])):
        state = data[t].numpy()
        cp, xs, zs = model._extract_cp_from_state(state)
        gt_cp_seq.append((cp, xs, zs))
    return gt_cp_seq


def run_rollout_with_gt(model, case_idx, num_steps, correction_interval=0):
    """Run rollout and collect both prediction and ground truth Cp."""
    data = model.dataset['data'][case_idx]
    T_max = data.shape[0]
    num_steps = min(num_steps, T_max - 1)

    mean = model.mean
    std = model.std

    def normalize(x):
        return (x - mean) / (std + 1e-8)

    def denormalize(x):
        return x * (std + 1e-8) + mean

    data_norm = normalize(data.unsqueeze(0)).squeeze(0)

    pred_cp_seq = []
    gt_cp_seq = []
    errors = [0.0]
    correction_times = []

    # t=0: prediction = ground truth
    state0 = data[0].numpy()
    cp0 = model._extract_cp_from_state(state0)
    pred_cp_seq.append(cp0)
    gt_cp_seq.append(cp0)

    u = data_norm[0:1].to(model.device)

    model.model.eval()
    with torch.no_grad():
        for t in range(1, num_steps + 1):
            u_pred = model.model(u)

            if (correction_interval > 0 and t % correction_interval == 0):
                correction_times.append(t)
                # Use ground truth as correction (simulating OF)
                u_pred = data_norm[t:t+1].to(model.device)

            u_true = data_norm[t:t+1].to(model.device)
            mse = F.mse_loss(u_pred, u_true).item()
            errors.append(mse)

            pred_state = denormalize(u_pred).squeeze(0).cpu().numpy()
            pred_cp_seq.append(model._extract_cp_from_state(pred_state))

            gt_state = data[t].numpy()
            gt_cp_seq.append(model._extract_cp_from_state(gt_state))

            u = u_pred

    omega = model.physics_params['omega']
    amp = model.dataset['amplitudes_deg'][case_idx]
    time_steps = [float(ts) for ts in model.dataset['time_steps'][:num_steps+1]]
    aoa_seq = [amp * np.sin(omega * t_val) for t_val in time_steps]

    return {
        "pred_cp_seq": pred_cp_seq,
        "gt_cp_seq": gt_cp_seq,
        "errors": errors,
        "aoa_seq": aoa_seq,
        "correction_times": correction_times,
        "num_steps": num_steps,
        "amplitude": amp,
        "case_name": model.dataset['case_names'][case_idx],
    }


def make_gif(result, mode_label, out_path, fps=5):
    """Generate thesis-quality GIF with prediction vs ground truth."""
    pred_seq = result["pred_cp_seq"]
    gt_seq = result["gt_cp_seq"]
    errors = result["errors"]
    aoa_seq = result["aoa_seq"]
    correction_times = result["correction_times"]
    num_steps = result["num_steps"]
    amp = result["amplitude"]

    # Compute RMSE at each step
    rmse_seq = []
    for i in range(len(pred_seq)):
        cp_p, _, _ = pred_seq[i]
        cp_g, _, _ = gt_seq[i]
        rmse_seq.append(np.sqrt(np.mean((cp_p - cp_g)**2)))

    # Global Cp range
    all_cp_pred = np.concatenate([c[0] for c in pred_seq])
    all_cp_gt = np.concatenate([c[0] for c in gt_seq])
    cp_min = min(all_cp_pred.min(), all_cp_gt.min())
    cp_max = max(all_cp_pred.max(), all_cp_gt.max())

    fig = plt.figure(figsize=(18, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 0.8], wspace=0.3)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    # ---- Left: Cp distribution comparison ----
    cp0, xs0, zs0 = pred_seq[0]
    upper0 = zs0 > 0; lower0 = zs0 <= 0

    line_pred_up, = ax1.plot([], [], 'b-', lw=2, label='Pred Upper')
    line_pred_lo, = ax1.plot([], [], 'r-', lw=2, label='Pred Lower')
    line_gt_up, = ax1.plot([], [], 'b--', lw=1.5, alpha=0.6, label='GT Upper')
    line_gt_lo, = ax1.plot([], [], 'r--', lw=1.5, alpha=0.6, label='GT Lower')

    ax1.set_xlim(-0.05, 1.05)
    ax1.set_ylim(cp_max + 0.3, cp_min - 0.3)
    ax1.set_xlabel('x/c', fontsize=12)
    ax1.set_ylabel('Cp', fontsize=12)
    ax1.legend(fontsize=9, loc='lower right')
    ax1.grid(True, alpha=0.3)
    title1 = ax1.set_title('', fontsize=13)

    # ---- Middle: Pressure field on airfoil ----
    norm_pf = Normalize(vmin=cp_min, vmax=cp_max)

    def build_segments(xs_s, zs_s):
        pts = np.array([xs_s, zs_s]).T.reshape(-1, 1, 2)
        return np.concatenate([pts[:-1], pts[1:]], axis=1)

    lc_up = LineCollection([], cmap='RdBu', norm=norm_pf, linewidths=8)
    lc_lo = LineCollection([], cmap='RdBu', norm=norm_pf, linewidths=8)
    ax2.add_collection(lc_up)
    ax2.add_collection(lc_lo)
    ax2.set_xlim(-0.05, 1.1)
    ax2.set_ylim(-0.15, 0.15)
    ax2.set_aspect('equal')
    ax2.set_xlabel('x/c', fontsize=12)
    ax2.set_ylabel('z/c', fontsize=12)
    ax2.grid(True, alpha=0.2)
    title2 = ax2.set_title('', fontsize=13)
    sm = plt.cm.ScalarMappable(cmap='RdBu', norm=norm_pf)
    sm.set_array([])
    plt.colorbar(sm, ax=ax2, shrink=0.7, label='Cp')

    # ---- Right: RMSE over time ----
    ax3.set_xlim(-0.5, num_steps + 0.5)
    rmse_max = max(rmse_seq) * 1.2 if max(rmse_seq) > 0 else 0.5
    ax3.set_ylim(0, rmse_max)
    ax3.set_xlabel('Timestep', fontsize=12)
    ax3.set_ylabel('RMSE', fontsize=12)
    ax3.set_title('Prediction RMSE', fontsize=13)
    ax3.grid(True, alpha=0.3)

    # Draw correction lines for hybrid
    for ct in correction_times:
        ax3.axvline(x=ct, color='green', ls='--', alpha=0.6, lw=1.5,
                     label='OF correction' if ct == correction_times[0] else '')
    if correction_times:
        ax3.legend(fontsize=9)

    rmse_line, = ax3.plot([], [], 'b-o', ms=4, lw=1.5)
    rmse_dot, = ax3.plot([], [], 'ro', ms=8, zorder=5)

    plt.suptitle(f'PGNNfoil {mode_label}: NACA 0012, Ma=0.75, Amp={amp:.1f}°',
                 fontsize=15, y=1.02)

    def animate(frame):
        cp_p, xs_p, zs_p = pred_seq[frame]
        cp_g, xs_g, zs_g = gt_seq[frame]
        aoa = aoa_seq[frame]

        up_p = zs_p > 0; lo_p = zs_p <= 0
        up_g = zs_g > 0; lo_g = zs_g <= 0

        # Cp curves
        if np.any(up_p):
            i_u = np.argsort(xs_p[up_p])
            line_pred_up.set_data(xs_p[up_p][i_u], cp_p[up_p][i_u])
        if np.any(lo_p):
            i_l = np.argsort(xs_p[lo_p])
            line_pred_lo.set_data(xs_p[lo_p][i_l], cp_p[lo_p][i_l])
        if np.any(up_g):
            i_u = np.argsort(xs_g[up_g])
            line_gt_up.set_data(xs_g[up_g][i_u], cp_g[up_g][i_u])
        if np.any(lo_g):
            i_l = np.argsort(xs_g[lo_g])
            line_gt_lo.set_data(xs_g[lo_g][i_l], cp_g[lo_g][i_l])

        title1.set_text(f'Cp — AoA={aoa:.2f}° (t={frame})  RMSE={rmse_seq[frame]:.4f}')

        # Pressure field (prediction)
        if np.any(up_p):
            i_u = np.argsort(xs_p[up_p])
            segs = build_segments(xs_p[up_p][i_u], zs_p[up_p][i_u])
            lc_up.set_segments(segs)
            lc_up.set_array(cp_p[up_p][i_u][:-1])
        if np.any(lo_p):
            i_l = np.argsort(xs_p[lo_p])
            segs = build_segments(xs_p[lo_p][i_l], zs_p[lo_p][i_l])
            lc_lo.set_segments(segs)
            lc_lo.set_array(cp_p[lo_p][i_l][:-1])
        title2.set_text(f'Pressure Field — AoA={aoa:.2f}°')

        # RMSE curve
        rmse_line.set_data(range(frame + 1), rmse_seq[:frame + 1])
        rmse_dot.set_data([frame], [rmse_seq[frame]])

        return (line_pred_up, line_pred_lo, line_gt_up, line_gt_lo,
                lc_up, lc_lo, title1, title2, rmse_line, rmse_dot)

    anim = FuncAnimation(fig, animate, frames=len(pred_seq), interval=200, blit=False)
    anim.save(str(out_path), writer=PillowWriter(fps=fps), dpi=120)
    plt.close(fig)
    print(f"  Saved: {out_path} ({os.path.getsize(out_path)//1024} KB)")


def main():
    print("=" * 60)
    print("Generating PGNNfoil Thesis GIFs")
    print("=" * 60)

    model = PGNNfoilModel()
    if not model.is_trained:
        print("ERROR: PGNNfoil model not loaded!")
        return

    out_dir = Path("results/thesis_figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use amp=4° (case_idx=2) for clearer AoA variation
    case_idx = 2  # amp=4°
    num_steps = 29

    # --- Fig 5-15: Rollout mode (pure NN) ---
    print(f"\n[1/2] Running Rollout mode (case_idx={case_idx}, {num_steps} steps)...")
    result_rollout = run_rollout_with_gt(model, case_idx, num_steps, correction_interval=0)
    print(f"  Avg RMSE: {np.mean([np.sqrt(np.mean((p[0]-g[0])**2)) for p,g in zip(result_rollout['pred_cp_seq'], result_rollout['gt_cp_seq'])]):.4f}")
    make_gif(result_rollout, "Rollout Mode",
             out_dir / "fig5-15_pgnnfoil_rollout.gif", fps=4)

    # --- Fig 5-16: Hybrid mode (OF correction every 5 steps) ---
    print(f"\n[2/2] Running Hybrid mode (correction every 5 steps)...")
    result_hybrid = run_rollout_with_gt(model, case_idx, num_steps, correction_interval=5)
    print(f"  Avg RMSE: {np.mean([np.sqrt(np.mean((p[0]-g[0])**2)) for p,g in zip(result_hybrid['pred_cp_seq'], result_hybrid['gt_cp_seq'])]):.4f}")
    print(f"  Corrections at: {result_hybrid['correction_times']}")
    make_gif(result_hybrid, "Hybrid Mode (OF correction every 5 steps)",
             out_dir / "fig5-16_pgnnfoil_hybrid.gif", fps=4)

    print(f"\nDone! Figures in {out_dir}/")


if __name__ == "__main__":
    main()
