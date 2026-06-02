#!/usr/bin/env python3
"""
DA Validation with Real Wind Tunnel Data
- Ladson (NACA 0012, Re=3M, Ma=0.3, AoA=0°-8°)
- Pinkerton (NACA 4412, Re=3.1M, Ma=0.051, AoA=0°-8°)

Background: DeepONet prediction at matching conditions
Observations: experimental Cp measurements (sparse)
Evaluation: leave-one-out cross-validation + visual comparison
"""
import sys, os, glob
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from scipy.optimize import minimize

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ================================================================
# 1. Shared utilities (same as test_da_latent_3dvar.py)
# ================================================================

def cosine_x(n):
    beta = np.linspace(0, np.pi, n)
    return 0.5 * (1 - np.cos(beta))

N_HALF = 100
X_HALF = cosine_x(N_HALF)

def load_all_cp(cfd_dir="results/cfd", n_half=N_HALF):
    x_half = cosine_x(n_half)
    pattern = os.path.join(cfd_dir, "*", "*", "cp_data.csv")
    files = sorted(glob.glob(pattern))
    cp_list = []
    for f in files:
        try:
            data = np.loadtxt(f, delimiter=",", skiprows=1)
            x, y, cp = data[:, 0], data[:, 1], data[:, 2]
            up = y > 0; lo = y <= 0
            if np.sum(up) < 3 or np.sum(lo) < 3:
                continue
            i_up = np.argsort(x[up]); i_lo = np.argsort(x[lo])
            cp_upper = np.interp(x_half, x[up][i_up], cp[up][i_up])
            cp_lower = np.interp(x_half, x[lo][i_lo], cp[lo][i_lo])
            cp_vec = np.concatenate([cp_upper, cp_lower])
            if not np.any(np.isnan(cp_vec)):
                cp_list.append(cp_vec)
        except:
            continue
    print(f"Loaded {len(cp_list)} CFD Cp samples for VAE training")
    return np.array(cp_list)

# ================================================================
# 2. VAE (identical to test_da_latent_3dvar.py)
# ================================================================

class VAE(nn.Module):
    def __init__(self, input_dim=200, hidden_dim=64, latent_dim=10):
        super().__init__()
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 32), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_logvar = nn.Linear(32, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.ReLU(),
            nn.Linear(32, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

    def encode_mean(self, x):
        mu, _ = self.encode(x)
        return mu


def train_vae(data, latent_dim=10, epochs=300, lr=0.001, batch_size=64, kl_weight=0.001):
    n = len(data)
    n_train = int(0.9 * n)
    idx = np.random.RandomState(42).permutation(n)
    train_data = torch.FloatTensor(data[idx[:n_train]])
    val_data = torch.FloatTensor(data[idx[n_train:]])
    mean = train_data.mean(0)
    std = train_data.std(0) + 1e-8
    train_norm = (train_data - mean) / std
    val_norm = (val_data - mean) / std
    loader = DataLoader(TensorDataset(train_norm), batch_size=batch_size, shuffle=True)

    vae = VAE(input_dim=data.shape[1], latent_dim=latent_dim)
    optimizer = optim.Adam(vae.parameters(), lr=lr)
    best_val_loss = float('inf')
    best_state = None

    for epoch in range(epochs):
        vae.train()
        for (batch,) in loader:
            recon, mu, logvar = vae(batch)
            loss = nn.functional.mse_loss(recon, batch) + kl_weight * (-0.5) * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            optimizer.zero_grad(); loss.backward(); optimizer.step()

        vae.eval()
        with torch.no_grad():
            recon_val, mu_v, lv_v = vae(val_norm)
            val_loss = nn.functional.mse_loss(recon_val, val_norm).item()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in vae.state_dict().items()}
        if (epoch + 1) % 100 == 0:
            print(f"  Epoch {epoch+1}/{epochs}: val_loss={val_loss:.6f}")

    vae.load_state_dict(best_state)
    vae.eval()
    with torch.no_grad():
        recon_val, _, _ = vae(val_norm)
        rmse = torch.sqrt(torch.mean((recon_val * std + mean - val_data)**2)).item()
    print(f"  VAE reconstruction RMSE: {rmse:.4f}")
    return vae, mean, std

# ================================================================
# 3. DA algorithms (identical to test_da_latent_3dvar.py)
# ================================================================

def standard_3dvar(cp_bg, cp_obs, obs_idx, sigma_b=0.2, length_scale=0.1, obs_noise=0.05):
    n = len(cp_bg)
    n_obs = len(obs_idx)
    x_full = np.concatenate([X_HALF, X_HALF])
    B = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            d = abs(x_full[i] - x_full[j])
            B[i, j] = sigma_b**2 * np.exp(-0.5 * (d / length_scale)**2)
    H = np.zeros((n_obs, n))
    for i, j in enumerate(obs_idx):
        H[i, j] = 1.0
    R = np.eye(n_obs) * obs_noise**2
    K = B @ H.T @ np.linalg.solve(H @ B @ H.T + R, np.eye(n_obs))
    return cp_bg + K @ (cp_obs - H @ cp_bg)


def latent_3dvar(cp_bg, cp_obs, obs_idx, vae, data_mean, data_std, obs_noise=0.05):
    R_inv_diag = 1.0 / obs_noise**2
    cp_bg_tensor = torch.FloatTensor(cp_bg).unsqueeze(0)
    cp_bg_norm = (cp_bg_tensor - data_mean) / data_std
    with torch.no_grad():
        z_bg = vae.encode_mean(cp_bg_norm).squeeze(0).numpy()
    latent_dim = len(z_bg)

    def cost_and_grad(z_flat):
        z_tensor = torch.FloatTensor(z_flat).unsqueeze(0).requires_grad_(True)
        cp_decoded = vae.decode(z_tensor) * data_std + data_mean
        dz = z_flat - z_bg
        J_b = 0.5 * np.dot(dz, dz)
        cp_at_obs_tensor = cp_decoded.squeeze(0)[obs_idx]
        obs_tensor = torch.FloatTensor(cp_obs)
        loss_o = 0.5 * R_inv_diag * torch.sum((cp_at_obs_tensor - obs_tensor)**2)
        loss_b = 0.5 * torch.sum((z_tensor.squeeze(0) - torch.FloatTensor(z_bg))**2)
        loss = loss_b + loss_o
        loss.backward()
        J = J_b + 0.5 * R_inv_diag * np.dot(
            cp_decoded.squeeze(0).detach().numpy()[obs_idx] - cp_obs,
            cp_decoded.squeeze(0).detach().numpy()[obs_idx] - cp_obs)
        return J, z_tensor.grad.squeeze(0).numpy()

    result = minimize(cost_and_grad, z_bg, method='L-BFGS-B', jac=True,
                      options={'maxiter': 200, 'ftol': 1e-10})
    z_ana = torch.FloatTensor(result.x).unsqueeze(0)
    with torch.no_grad():
        cp_ana = (vae.decode(z_ana) * data_std + data_mean).squeeze(0).numpy()
    return cp_ana

# ================================================================
# 4. Load experimental data
# ================================================================

def load_experiment(csv_path):
    """Load ASPIRE-format CSV: first row is ',Mach', data is x/c,Cp.
    Returns (x_upper, cp_upper, x_lower, cp_lower)."""
    with open(csv_path) as f:
        lines = f.readlines()

    x_all, cp_all = [], []
    for line in lines[1:]:  # skip header
        parts = line.strip().split(',')
        if len(parts) >= 2:
            x_all.append(float(parts[0]))
            cp_all.append(float(parts[1]))
    x_all = np.array(x_all)
    cp_all = np.array(cp_all)

    # Find LE split: x=0 or minimum x
    le_indices = np.where(x_all <= 0.001)[0]
    if len(le_indices) == 0:
        split = np.argmin(x_all)
    else:
        split = le_indices[-1]

    # Upper: from start to LE (x decreasing), reverse to get x-increasing order
    x_upper = x_all[:split][::-1].copy()
    cp_upper = cp_all[:split][::-1].copy()

    # Lower: from LE+1 to end (x increasing)
    x_lower = x_all[split+1:].copy()
    cp_lower = cp_all[split+1:].copy()

    return x_upper, cp_upper, x_lower, cp_lower


def map_exp_to_grid(x_exp_upper, cp_exp_upper, x_exp_lower, cp_exp_lower, x_grid):
    """Map experimental points to nearest indices on 200-point grid.
    Returns (obs_indices, obs_cp) in the 200-point vector convention."""
    n_half = len(x_grid)
    obs_indices = []
    obs_cp = []

    for x_e, cp_e in zip(x_exp_upper, cp_exp_upper):
        idx = np.argmin(np.abs(x_grid - x_e))
        obs_indices.append(idx)            # upper: 0..99
        obs_cp.append(cp_e)

    for x_e, cp_e in zip(x_exp_lower, cp_exp_lower):
        idx = np.argmin(np.abs(x_grid - x_e))
        obs_indices.append(n_half + idx)   # lower: 100..199
        obs_cp.append(cp_e)

    return np.array(obs_indices), np.array(obs_cp)

# ================================================================
# 5. DeepONet background prediction
# ================================================================

def get_deeponet_background(airfoil, aoa_deg, re, ma):
    """Generate 200-point Cp background using DeepONet."""
    from core.prediction.deeponet import DeepONetModel
    from core.geometry import load_airfoil

    model = DeepONetModel()
    af = load_airfoil(airfoil)
    af = af.interpolate(200)
    result = model.predict(af.x, af.y, aoa_deg=aoa_deg, re=re, ma=ma)

    x_pred = np.array(result.x)
    cp_pred = np.array(result.cp)

    # Result is TE→LE (upper) + LE→TE (lower), total 200 points
    n = len(x_pred)
    n_half = n // 2

    # Upper: first half reversed (TE→LE → LE→TE)
    x_up = x_pred[:n_half][::-1]
    cp_up = cp_pred[:n_half][::-1]
    # Lower: second half (LE→TE)
    x_lo = x_pred[n_half:]
    cp_lo = cp_pred[n_half:]

    cp_upper = np.interp(X_HALF, x_up, cp_up)
    cp_lower = np.interp(X_HALF, x_lo, cp_lo)
    return np.concatenate([cp_upper, cp_lower])


# ================================================================
# 6. Cross-validation evaluation
# ================================================================

def leave_fraction_out_cv(cp_bg, obs_idx, obs_cp, vae, data_mean, data_std,
                          hold_out_frac=0.2, n_folds=5, obs_noise=0.05):
    """Leave-fraction-out cross-validation.
    Returns dict with mean errors at held-out points for bg, std3dvar, latent3dvar."""
    rng = np.random.RandomState(42)
    n_obs = len(obs_idx)
    n_hold = max(3, int(n_obs * hold_out_frac))

    errors = {"bg": [], "std": [], "latent": []}

    for fold in range(n_folds):
        perm = rng.permutation(n_obs)
        hold_mask = np.zeros(n_obs, dtype=bool)
        hold_mask[perm[:n_hold]] = True

        train_idx = obs_idx[~hold_mask]
        train_cp = obs_cp[~hold_mask]
        test_idx = obs_idx[hold_mask]
        test_cp = obs_cp[hold_mask]

        # Background error at held-out points
        err_bg = np.sqrt(np.mean((cp_bg[test_idx] - test_cp)**2))
        errors["bg"].append(err_bg)

        # Standard 3DVar
        cp_std = standard_3dvar(cp_bg, train_cp, train_idx, obs_noise=obs_noise)
        err_std = np.sqrt(np.mean((cp_std[test_idx] - test_cp)**2))
        errors["std"].append(err_std)

        # Latent 3DVar
        cp_lat = latent_3dvar(cp_bg, train_cp, train_idx, vae, data_mean, data_std, obs_noise=obs_noise)
        err_lat = np.sqrt(np.mean((cp_lat[test_idx] - test_cp)**2))
        errors["latent"].append(err_lat)

    return {k: (np.mean(v), np.std(v)) for k, v in errors.items()}


# ================================================================
# 7. Main
# ================================================================

def main():
    print("=" * 65)
    print("DA Validation with Real Wind Tunnel Experiments")
    print("=" * 65)

    # Define experiments
    experiments = [
        {
            "airfoil": "naca0012",
            "name": "Ladson (NASA TM 100526)",
            "dir": "data/experiments/naca0012_ladson",
            "aoa_list": [0.0, 4.0],
            "re": 3e6,
            "ma": 0.3,
        },
        {
            "airfoil": "naca4412",
            "name": "Pinkerton (NACA TR-563)",
            "dir": "data/experiments/naca4412_pinkerton",
            "aoa_list": [0.0, 4.0],
            "re": 3.1e6,
            "ma": 0.051,
        },
    ]

    # Load CFD data and train VAE
    print("\nLoading CFD data for VAE training...")
    cp_data = load_all_cp()
    print(f"Training VAE (latent_dim=10, epochs=300)...")
    vae, data_mean, data_std = train_vae(cp_data, latent_dim=10, epochs=300)

    all_results = []

    for exp_info in experiments:
        airfoil = exp_info["airfoil"]
        for aoa in exp_info["aoa_list"]:
            csv_path = os.path.join(exp_info["dir"], f"A{aoa}.csv")
            if not os.path.exists(csv_path):
                print(f"\n  [SKIP] {airfoil} AoA={aoa}° — file not found")
                continue

            print(f"\n{'='*50}")
            print(f"  {airfoil.upper()} AoA={aoa}°  ({exp_info['name']})")
            print(f"  Re={exp_info['re']:.0e}, Ma={exp_info['ma']}")
            print(f"{'='*50}")

            # Load experiment
            x_up, cp_up, x_lo, cp_lo = load_experiment(csv_path)
            print(f"  Experimental points: {len(x_up)} upper + {len(x_lo)} lower = {len(x_up)+len(x_lo)} total")

            # Map to grid
            obs_idx, obs_cp = map_exp_to_grid(x_up, cp_up, x_lo, cp_lo, X_HALF)
            print(f"  Mapped to grid: {len(obs_idx)} observation points")

            # DeepONet background
            print(f"  Generating DeepONet background...")
            cp_bg = get_deeponet_background(airfoil, aoa, exp_info["re"], exp_info["ma"])

            # Background error at observation points
            rmse_bg_obs = np.sqrt(np.mean((cp_bg[obs_idx] - obs_cp)**2))
            print(f"  Background RMSE at obs points: {rmse_bg_obs:.4f}")

            # Standard 3DVar (all observations)
            print(f"  Running standard 3DVar...")
            cp_std = standard_3dvar(cp_bg, obs_cp, obs_idx, obs_noise=0.03)

            # Latent 3DVar (all observations)
            print(f"  Running latent-space 3DVar...")
            cp_lat = latent_3dvar(cp_bg, obs_cp, obs_idx, vae, data_mean, data_std, obs_noise=0.03)

            # RMSE at observation points (in-sample — shows fit quality)
            rmse_std_obs = np.sqrt(np.mean((cp_std[obs_idx] - obs_cp)**2))
            rmse_lat_obs = np.sqrt(np.mean((cp_lat[obs_idx] - obs_cp)**2))

            impr_std = (rmse_bg_obs - rmse_std_obs) / rmse_bg_obs * 100
            impr_lat = (rmse_bg_obs - rmse_lat_obs) / rmse_bg_obs * 100

            print(f"  In-sample RMSE: Std={rmse_std_obs:.4f} ({impr_std:+.1f}%), Latent={rmse_lat_obs:.4f} ({impr_lat:+.1f}%)")

            # Cross-validation (held-out evaluation)
            print(f"  Running 5-fold cross-validation...")
            cv = leave_fraction_out_cv(cp_bg, obs_idx, obs_cp, vae, data_mean, data_std, obs_noise=0.03)
            print(f"  CV RMSE: BG={cv['bg'][0]:.4f}±{cv['bg'][1]:.4f}, "
                  f"Std={cv['std'][0]:.4f}±{cv['std'][1]:.4f}, "
                  f"Latent={cv['latent'][0]:.4f}±{cv['latent'][1]:.4f}")
            cv_impr_std = (cv['bg'][0] - cv['std'][0]) / cv['bg'][0] * 100
            cv_impr_lat = (cv['bg'][0] - cv['latent'][0]) / cv['bg'][0] * 100
            print(f"  CV improvement: Std={cv_impr_std:+.1f}%, Latent={cv_impr_lat:+.1f}%")

            all_results.append({
                "airfoil": airfoil, "aoa": aoa,
                "name": exp_info["name"],
                "x_up": x_up, "cp_up": cp_up,
                "x_lo": x_lo, "cp_lo": cp_lo,
                "obs_idx": obs_idx, "obs_cp": obs_cp,
                "cp_bg": cp_bg, "cp_std": cp_std, "cp_lat": cp_lat,
                "rmse_bg": rmse_bg_obs, "rmse_std": rmse_std_obs, "rmse_lat": rmse_lat_obs,
                "impr_std": impr_std, "impr_lat": impr_lat,
                "cv": cv, "cv_impr_std": cv_impr_std, "cv_impr_lat": cv_impr_lat,
            })

    # ================================================================
    # 8. Summary table
    # ================================================================
    print("\n" + "=" * 80)
    print("SUMMARY — Wind Tunnel DA Validation")
    print("=" * 80)
    print(f"{'Case':<22} {'BG RMSE':>9} {'Std3DVar':>10} {'Lat3DVar':>10} {'CV Std%':>9} {'CV Lat%':>9}")
    print("-" * 80)
    for r in all_results:
        label = f"{r['airfoil'].upper()} AoA={r['aoa']}°"
        print(f"{label:<22} {r['rmse_bg']:>9.4f} {r['rmse_std']:>10.4f} {r['rmse_lat']:>10.4f} "
              f"{r['cv_impr_std']:>+8.1f}% {r['cv_impr_lat']:>+8.1f}%")

    if len(all_results) > 1:
        avg_cv_std = np.mean([r['cv_impr_std'] for r in all_results])
        avg_cv_lat = np.mean([r['cv_impr_lat'] for r in all_results])
        print(f"\n{'Average':<22} {'':>9} {'':>10} {'':>10} {avg_cv_std:>+8.1f}% {avg_cv_lat:>+8.1f}%")

    # ================================================================
    # 9. Visualization
    # ================================================================
    out_dir = Path("results/thesis_figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    n_cases = len(all_results)
    fig, axes = plt.subplots(n_cases, 2, figsize=(16, 4.5 * n_cases))
    if n_cases == 1:
        axes = axes.reshape(1, -1)

    for i, r in enumerate(all_results):
        # Left: Cp distribution comparison
        ax = axes[i, 0]
        # Background (DeepONet)
        ax.plot(X_HALF, r['cp_bg'][:N_HALF], '--', color='gray', lw=1.5, label='DeepONet background', alpha=0.7)
        ax.plot(X_HALF, r['cp_bg'][N_HALF:], '--', color='gray', lw=1.5, alpha=0.7)
        # Standard 3DVar
        ax.plot(X_HALF, r['cp_std'][:N_HALF], 'b-', lw=1.5, label=f'Standard 3DVar')
        ax.plot(X_HALF, r['cp_std'][N_HALF:], 'b-', lw=1.5)
        # Latent 3DVar
        ax.plot(X_HALF, r['cp_lat'][:N_HALF], 'r-', lw=2, label=f'Latent 3DVar (VAE)')
        ax.plot(X_HALF, r['cp_lat'][N_HALF:], 'r-', lw=2)
        # Experimental points
        ax.scatter(r['x_up'], r['cp_up'], c='green', s=30, zorder=5, marker='o', edgecolors='k', linewidths=0.5, label='Wind tunnel data')
        ax.scatter(r['x_lo'], r['cp_lo'], c='green', s=30, zorder=5, marker='o', edgecolors='k', linewidths=0.5)

        ax.invert_yaxis()
        ax.set_xlabel('x/c', fontsize=11)
        ax.set_ylabel('Cp', fontsize=11)
        ax.set_title(f"{r['airfoil'].upper()} AoA={r['aoa']}° — {r['name']}", fontsize=12)
        ax.legend(fontsize=9, loc='lower right')
        ax.grid(True, alpha=0.3)

        # Right: Residual at observation points
        ax = axes[i, 1]
        obs_upper = r['obs_idx'] < N_HALF
        obs_lower = ~obs_upper

        x_obs_up = X_HALF[r['obs_idx'][obs_upper]]
        x_obs_lo = X_HALF[r['obs_idx'][obs_lower] - N_HALF]

        # Background residual
        res_bg = r['cp_bg'][r['obs_idx']] - r['obs_cp']
        # Std 3DVar residual
        res_std = r['cp_std'][r['obs_idx']] - r['obs_cp']
        # Latent 3DVar residual
        res_lat = r['cp_lat'][r['obs_idx']] - r['obs_cp']

        x_obs_all = np.concatenate([x_obs_up, x_obs_lo])
        sort_idx = np.argsort(x_obs_all)

        ax.plot(x_obs_all[sort_idx], np.abs(res_bg)[sort_idx], 'o--', color='gray', ms=4, lw=1,
                label=f'Background (RMSE={r["rmse_bg"]:.3f})', alpha=0.6)
        ax.plot(x_obs_all[sort_idx], np.abs(res_std)[sort_idx], 's-', color='blue', ms=4, lw=1,
                label=f'Std 3DVar (RMSE={r["rmse_std"]:.3f})')
        ax.plot(x_obs_all[sort_idx], np.abs(res_lat)[sort_idx], 'D-', color='red', ms=4, lw=1,
                label=f'Latent 3DVar (RMSE={r["rmse_lat"]:.3f})')

        ax.set_xlabel('x/c', fontsize=11)
        ax.set_ylabel('|Residual| at obs points', fontsize=11)
        ax.set_title(f"{r['airfoil'].upper()} AoA={r['aoa']}° — Observation Residual", fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Data Assimilation Validation with Wind Tunnel Experiments', fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(out_dir / "fig_da_windtunnel_validation.png", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\nFigure saved: {out_dir / 'fig_da_windtunnel_validation.png'}")

    # ================================================================
    # 10. CV bar chart
    # ================================================================
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [f"{r['airfoil'].upper()}\nAoA={r['aoa']}°" for r in all_results]
    x_pos = np.arange(len(all_results))
    w = 0.35
    bars1 = ax.bar(x_pos - w/2, [r['cv_impr_std'] for r in all_results], w,
                   label='Standard 3DVar', color='steelblue')
    bars2 = ax.bar(x_pos + w/2, [r['cv_impr_lat'] for r in all_results], w,
                   label='Latent 3DVar (VAE)', color='tomato')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('Cross-Validation RMSE Improvement (%)', fontsize=11)
    ax.set_title('Wind Tunnel Validation: DA Improvement (Leave-20%-Out CV)', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=0, color='black', lw=0.5)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.5, f'{h:+.1f}%',
                    ha='center', va='bottom', fontsize=9)

    fig.savefig(out_dir / "fig_da_windtunnel_cv_bars.png", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Figure saved: {out_dir / 'fig_da_windtunnel_cv_bars.png'}")


if __name__ == "__main__":
    main()
