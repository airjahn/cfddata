#!/usr/bin/env python3
"""
DA Innovation: Latent-Space 3D-Var via VAE

Train VAE on 911 CFD Cp distributions (200 points).
Compress to 10-dim latent space.
Optimize 3DVar cost function in latent space.
Compare with standard 3DVar.
"""

import sys, os, glob
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ================================================================
# 1. Data Loading
# ================================================================

def cosine_x(n):
    beta = np.linspace(0, np.pi, n)
    return 0.5 * (1 - np.cos(beta))

def load_all_cp(cfd_dir="results/cfd", n_half=100):
    """Load all CFD Cp data as 200-point vectors (100 upper + 100 lower)."""
    x_half = cosine_x(n_half)
    pattern = os.path.join(cfd_dir, "*", "*", "cp_data.csv")
    files = sorted(glob.glob(pattern))

    cp_list = []
    meta_list = []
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
                parts = f.split(os.sep)
                meta_list.append({"airfoil": parts[-3], "condition": parts[-2]})
        except:
            continue

    print(f"Loaded {len(cp_list)} Cp samples from {len(set(m['airfoil'] for m in meta_list))} airfoils")
    return np.array(cp_list), meta_list

# ================================================================
# 2. VAE Model
# ================================================================

class VAE(nn.Module):
    def __init__(self, input_dim=200, hidden_dim=64, latent_dim=10):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder
        self.enc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 32), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_logvar = nn.Linear(32, latent_dim)

        # Decoder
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
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

    def encode_mean(self, x):
        """Encode to mean (no sampling)."""
        mu, _ = self.encode(x)
        return mu


def train_vae(data, latent_dim=10, epochs=300, lr=0.001, batch_size=64, kl_weight=0.001):
    """Train VAE on Cp data."""
    n = len(data)
    n_train = int(0.9 * n)
    idx = np.random.RandomState(42).permutation(n)

    train_data = torch.FloatTensor(data[idx[:n_train]])
    val_data = torch.FloatTensor(data[idx[n_train:]])

    # Normalize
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
        total_loss = 0
        for (batch,) in loader:
            recon, mu, logvar = vae(batch)
            recon_loss = nn.functional.mse_loss(recon, batch)
            kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + kl_weight * kl_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Validation
        vae.eval()
        with torch.no_grad():
            recon_val, mu_v, lv_v = vae(val_norm)
            val_loss = nn.functional.mse_loss(recon_val, val_norm).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in vae.state_dict().items()}

        if (epoch + 1) % 50 == 0:
            recon_rmse = np.sqrt(val_loss) * std.mean().item()
            print(f"  Epoch {epoch+1}: train={total_loss/len(loader):.6f}, val_RMSE≈{recon_rmse:.4f}")

    vae.load_state_dict(best_state)
    vae.eval()

    # Final reconstruction RMSE
    with torch.no_grad():
        recon_val, _, _ = vae(val_norm)
        recon_real = recon_val * std + mean
        val_real = val_data
        rmse = torch.sqrt(torch.mean((recon_real - val_real)**2)).item()
    print(f"  Final reconstruction RMSE: {rmse:.4f}")

    return vae, mean, std

# ================================================================
# 3. Standard 3DVar
# ================================================================

def standard_3dvar(cp_bg, cp_obs, obs_idx, sigma_b=0.2, length_scale=0.1, obs_noise=0.05):
    """Standard 3DVar with fixed Gaussian B."""
    n = len(cp_bg)
    n_obs = len(obs_idx)

    x_half = cosine_x(n // 2)
    x_full = np.concatenate([x_half, x_half])

    # Build B
    B = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            d = abs(x_full[i] - x_full[j])
            B[i, j] = sigma_b**2 * np.exp(-0.5 * (d / length_scale)**2)

    # H, R
    H = np.zeros((n_obs, n))
    for i, j in enumerate(obs_idx):
        H[i, j] = 1.0
    R = np.eye(n_obs) * obs_noise**2

    # Kalman gain
    K = B @ H.T @ np.linalg.solve(H @ B @ H.T + R, np.eye(n_obs))
    cp_ana = cp_bg + K @ (cp_obs - H @ cp_bg)
    return cp_ana

# ================================================================
# 4. Latent-Space 3DVar
# ================================================================

def latent_3dvar(cp_bg, cp_obs, obs_idx, vae, data_mean, data_std, obs_noise=0.05):
    """3DVar in VAE latent space using scipy optimization."""
    from scipy.optimize import minimize

    n_obs = len(obs_idx)
    R_inv_diag = 1.0 / obs_noise**2

    # Encode background to latent space
    cp_bg_tensor = torch.FloatTensor(cp_bg).unsqueeze(0)
    cp_bg_norm = (cp_bg_tensor - data_mean) / data_std

    with torch.no_grad():
        z_bg = vae.encode_mean(cp_bg_norm).squeeze(0).numpy()

    latent_dim = len(z_bg)
    B_latent_inv = np.eye(latent_dim)  # Unit covariance in latent space

    def cost_and_grad(z_flat):
        z_tensor = torch.FloatTensor(z_flat).unsqueeze(0).requires_grad_(True)

        # Decode
        cp_decoded_norm = vae.decode(z_tensor)
        cp_decoded = cp_decoded_norm * data_std + data_mean
        cp_decoded_np = cp_decoded.squeeze(0).detach().numpy()

        # Background cost: ||z - z_bg||^2
        dz = z_flat - z_bg
        J_b = 0.5 * np.dot(dz, dz)

        # Observation cost: ||H*decode(z) - y_obs||^2 / R
        cp_at_obs = cp_decoded_np[obs_idx]
        innovation = cp_at_obs - cp_obs
        J_o = 0.5 * R_inv_diag * np.dot(innovation, innovation)

        J = J_b + J_o

        # Gradient via autograd
        cp_at_obs_tensor = cp_decoded.squeeze(0)[obs_idx]
        obs_tensor = torch.FloatTensor(cp_obs)
        loss_o = 0.5 * R_inv_diag * torch.sum((cp_at_obs_tensor - obs_tensor)**2)
        loss_b = 0.5 * torch.sum((z_tensor.squeeze(0) - torch.FloatTensor(z_bg))**2)
        loss = loss_b + loss_o
        loss.backward()
        grad = z_tensor.grad.squeeze(0).numpy()

        return J, grad

    # Optimize
    result = minimize(cost_and_grad, z_bg, method='L-BFGS-B', jac=True,
                      options={'maxiter': 200, 'ftol': 1e-10})

    # Decode analysis
    z_ana = torch.FloatTensor(result.x).unsqueeze(0)
    with torch.no_grad():
        cp_ana_norm = vae.decode(z_ana)
        cp_ana = (cp_ana_norm * data_std + data_mean).squeeze(0).numpy()

    return cp_ana

# ================================================================
# 5. OSSE Experiment
# ================================================================

def load_cfd_truth(airfoil, aoa_target=4.0, n_half=100):
    """Load CFD truth for an airfoil."""
    cfd_dir = Path("results/cfd") / airfoil
    if not cfd_dir.exists():
        return None

    x_half = cosine_x(n_half)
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
    up = y > 0; lo = y <= 0

    if np.sum(up) >= 3 and np.sum(lo) >= 3:
        i_up = np.argsort(x[up]); i_lo = np.argsort(x[lo])
        cp_upper = np.interp(x_half, x[up][i_up], cp[up][i_up])
        cp_lower = np.interp(x_half, x[lo][i_lo], cp[lo][i_lo])
    else:
        return None

    return np.concatenate([cp_upper, cp_lower])


def main():
    print("=" * 60)
    print("DA Innovation: Latent-Space 3D-Var via VAE")
    print("=" * 60)

    # Load data
    cp_data, meta = load_all_cp()

    # Train VAE
    print("\nTraining VAE (latent_dim=10)...")
    vae, data_mean, data_std = train_vae(cp_data, latent_dim=10, epochs=300)

    # OSSE experiments
    airfoils = ["naca0012", "naca2412", "naca4412", "rae2822", "e205"]
    results = []

    for airfoil in airfoils:
        print(f"\n--- {airfoil} ---")
        cp_truth = load_cfd_truth(airfoil, aoa_target=4.0)
        if cp_truth is None:
            print("  No CFD data, skipping")
            continue

        n = len(cp_truth)
        seed = hash(airfoil) % 10000
        rng = np.random.RandomState(seed)

        # Background
        cp_bg = cp_truth + 0.05 + rng.normal(0, 0.15, n)

        # Observations
        n_obs = int(0.3 * n)
        obs_idx = np.sort(rng.choice(n, n_obs, replace=False))
        cp_obs = cp_truth[obs_idx] + rng.normal(0, 0.05, n_obs)

        rmse_bg = np.sqrt(np.mean((cp_bg - cp_truth)**2))

        # Standard 3DVar
        cp_std = standard_3dvar(cp_bg, cp_obs, obs_idx)
        rmse_std = np.sqrt(np.mean((cp_std - cp_truth)**2))

        # Latent 3DVar
        cp_lat = latent_3dvar(cp_bg, cp_obs, obs_idx, vae, data_mean, data_std)
        rmse_lat = np.sqrt(np.mean((cp_lat - cp_truth)**2))

        impr_std = (rmse_bg - rmse_std) / rmse_bg * 100
        impr_lat = (rmse_bg - rmse_lat) / rmse_bg * 100

        print(f"  Background RMSE: {rmse_bg:.4f}")
        print(f"  Standard 3DVar:  {rmse_std:.4f} ({impr_std:+.1f}%)")
        print(f"  Latent 3DVar:    {rmse_lat:.4f} ({impr_lat:+.1f}%)")

        results.append({
            "airfoil": airfoil, "rmse_bg": rmse_bg,
            "rmse_std": rmse_std, "rmse_lat": rmse_lat,
            "impr_std": impr_std, "impr_lat": impr_lat,
            "cp_truth": cp_truth, "cp_bg": cp_bg,
            "cp_std": cp_std, "cp_lat": cp_lat,
            "obs_idx": obs_idx, "cp_obs": cp_obs,
        })

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Airfoil':<12} {'BG':>8} {'Std3DVar':>10} {'Latent3DVar':>12} {'Std%':>8} {'Lat%':>8}")
    print("-" * 60)
    for r in results:
        print(f"{r['airfoil']:<12} {r['rmse_bg']:>8.4f} {r['rmse_std']:>10.4f} {r['rmse_lat']:>12.4f} {r['impr_std']:>+7.1f}% {r['impr_lat']:>+7.1f}%")

    avg_std = np.mean([r['impr_std'] for r in results])
    avg_lat = np.mean([r['impr_lat'] for r in results])
    print(f"\n{'Average':<12} {'':>8} {'':>10} {'':>12} {avg_std:>+7.1f}% {avg_lat:>+7.1f}%")

    # Plots
    out_dir = Path("results/validation")
    out_dir.mkdir(parents=True, exist_ok=True)

    x_half = cosine_x(100)
    n_af = len(results)

    fig, axes = plt.subplots(n_af, 2, figsize=(16, 4 * n_af))
    if n_af == 1: axes = axes.reshape(1, -1)

    for i, r in enumerate(results):
        n_half = len(r['cp_truth']) // 2

        # Cp comparison (upper surface)
        ax = axes[i, 0]
        ax.plot(x_half, r['cp_truth'][:n_half], 'k-', lw=2, label='Truth')
        ax.plot(x_half, r['cp_bg'][:n_half], 'gray', lw=1, alpha=0.5, label='Background')
        ax.plot(x_half, r['cp_std'][:n_half], 'b-', lw=1.5, label=f'Std 3DVar ({r["impr_std"]:+.1f}%)')
        ax.plot(x_half, r['cp_lat'][:n_half], 'r-', lw=1.5, label=f'Latent 3DVar ({r["impr_lat"]:+.1f}%)')
        obs_up = r['obs_idx'][r['obs_idx'] < n_half]
        ax.scatter(x_half[obs_up], r['cp_obs'][r['obs_idx'] < n_half], c='green', s=15, zorder=5, label='Obs')
        ax.invert_yaxis(); ax.set_xlabel('x/c'); ax.set_ylabel('Cp')
        ax.set_title(f'{r["airfoil"].upper()} — Upper Surface Cp')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

        # Error comparison
        ax = axes[i, 1]
        ax.plot(x_half, np.abs(r['cp_std'] - r['cp_truth'])[:n_half], 'b-', label=f'Std (RMSE={r["rmse_std"]:.4f})')
        ax.plot(x_half, np.abs(r['cp_lat'] - r['cp_truth'])[:n_half], 'r-', label=f'Latent (RMSE={r["rmse_lat"]:.4f})')
        ax.set_xlabel('x/c'); ax.set_ylabel('|Error|')
        ax.set_title(f'{r["airfoil"].upper()} — Absolute Error')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.suptitle('Standard 3DVar vs Latent-Space 3DVar (VAE)', fontsize=16, y=1.01)
    plt.tight_layout()
    fig.savefig(out_dir / "da_latent_3dvar_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()

    # Bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    x_pos = np.arange(len(results))
    w = 0.35
    ax.bar(x_pos - w/2, [r['impr_std'] for r in results], w, label='Standard 3DVar', color='steelblue')
    ax.bar(x_pos + w/2, [r['impr_lat'] for r in results], w, label='Latent 3DVar (VAE)', color='tomato')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([r['airfoil'].upper() for r in results])
    ax.set_ylabel('RMSE Improvement (%)')
    ax.set_title('3DVar RMSE Improvement: Standard vs Latent-Space (VAE)')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=0, color='black', lw=0.5)
    fig.savefig(out_dir / "da_latent_3dvar_summary.png", dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nPlots saved to {out_dir}/")


if __name__ == "__main__":
    main()
