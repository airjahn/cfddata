#!/usr/bin/env python3
"""
Ablation study: VAE-DA coupling dependency analysis.

Experiments:
1. Latent dimension ablation: dim = {5, 10, 20, 32} → DA improvement
2. VAE training epoch ablation: epoch = {30, 100, 300, 1000} → DA improvement

Addresses Expert 2(2): "隐空间3D-Var与VAE训练的耦合依赖分析缺失"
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

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Microsoft YaHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'font.size': 10,
    'figure.dpi': 200,
})

OUTPUT_DIR = Path("results/thesis_supplement")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ================================================================
# Data Loading (same as test_da_latent_3dvar.py)
# ================================================================

def cosine_x(n):
    beta = np.linspace(0, np.pi, n)
    return 0.5 * (1 - np.cos(beta))

def load_all_cp(cfd_dir="results/cfd", n_half=100):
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
# VAE Model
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
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

    def encode_mean(self, x):
        mu, _ = self.encode(x)
        return mu


def train_vae(data, latent_dim=10, epochs=300, lr=0.001, batch_size=64, kl_weight=0.001, verbose=True):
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
    history = []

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

        vae.eval()
        with torch.no_grad():
            recon_val, _, _ = vae(val_norm)
            val_loss = nn.functional.mse_loss(recon_val, val_norm).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in vae.state_dict().items()}

        history.append(val_loss)

    vae.load_state_dict(best_state)
    vae.eval()

    with torch.no_grad():
        recon_val, _, _ = vae(val_norm)
        recon_real = recon_val * std + mean
        val_real = val_data
        rmse = torch.sqrt(torch.mean((recon_real - val_real)**2)).item()

    if verbose:
        print(f"    VAE(dim={latent_dim}, epochs={epochs}): recon RMSE={rmse:.4f}")

    return vae, mean, std, rmse


# ================================================================
# 3DVar functions
# ================================================================

def standard_3dvar(cp_bg, cp_obs, obs_idx, sigma_b=0.2, length_scale=0.1, obs_noise=0.05):
    n = len(cp_bg)
    n_obs = len(obs_idx)
    x_half = cosine_x(n // 2)
    x_full = np.concatenate([x_half, x_half])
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
    cp_ana = cp_bg + K @ (cp_obs - H @ cp_bg)
    return cp_ana


def latent_3dvar(cp_bg, cp_obs, obs_idx, vae, data_mean, data_std, obs_noise=0.05):
    from scipy.optimize import minimize
    R_inv_diag = 1.0 / obs_noise**2
    cp_bg_tensor = torch.FloatTensor(cp_bg).unsqueeze(0)
    cp_bg_norm = (cp_bg_tensor - data_mean) / data_std
    with torch.no_grad():
        z_bg = vae.encode_mean(cp_bg_norm).squeeze(0).numpy()
    latent_dim = len(z_bg)

    def cost_and_grad(z_flat):
        z_tensor = torch.FloatTensor(z_flat).unsqueeze(0).requires_grad_(True)
        cp_decoded_norm = vae.decode(z_tensor)
        cp_decoded = cp_decoded_norm * data_std + data_mean
        cp_decoded_np = cp_decoded.squeeze(0).detach().numpy()
        dz = z_flat - z_bg
        J_b = 0.5 * np.dot(dz, dz)
        cp_at_obs = cp_decoded_np[obs_idx]
        innovation = cp_at_obs - cp_obs
        J_o = 0.5 * R_inv_diag * np.dot(innovation, innovation)
        J = J_b + J_o
        cp_at_obs_tensor = cp_decoded.squeeze(0)[obs_idx]
        obs_tensor = torch.FloatTensor(cp_obs)
        loss_o = 0.5 * R_inv_diag * torch.sum((cp_at_obs_tensor - obs_tensor)**2)
        loss_b = 0.5 * torch.sum((z_tensor.squeeze(0) - torch.FloatTensor(z_bg))**2)
        loss = loss_b + loss_o
        loss.backward()
        grad = z_tensor.grad.squeeze(0).numpy()
        return J, grad

    result = minimize(cost_and_grad, z_bg, method='L-BFGS-B', jac=True,
                      options={'maxiter': 200, 'ftol': 1e-10})
    z_ana = torch.FloatTensor(result.x).unsqueeze(0)
    with torch.no_grad():
        cp_ana_norm = vae.decode(z_ana)
        cp_ana = (cp_ana_norm * data_std + data_mean).squeeze(0).numpy()
    return cp_ana


def load_cfd_truth(airfoil, aoa_target=4.0, n_half=100):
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


# ================================================================
# OSSE evaluation on fixed test airfoils
# ================================================================

def run_osse(vae, data_mean, data_std, airfoils=None):
    if airfoils is None:
        airfoils = ["naca0012", "naca2412", "naca4412", "rae2822", "e205"]

    results = []
    for airfoil in airfoils:
        cp_truth = load_cfd_truth(airfoil, aoa_target=4.0)
        if cp_truth is None:
            continue
        n = len(cp_truth)
        rng = np.random.RandomState(hash(airfoil) % 10000)
        cp_bg = cp_truth + 0.05 + rng.normal(0, 0.15, n)
        n_obs = int(0.3 * n)
        obs_idx = np.sort(rng.choice(n, n_obs, replace=False))
        cp_obs = cp_truth[obs_idx] + rng.normal(0, 0.05, n_obs)

        rmse_bg = np.sqrt(np.mean((cp_bg - cp_truth)**2))

        cp_std = standard_3dvar(cp_bg, cp_obs, obs_idx)
        rmse_std = np.sqrt(np.mean((cp_std - cp_truth)**2))

        cp_lat = latent_3dvar(cp_bg, cp_obs, obs_idx, vae, data_mean, data_std)
        rmse_lat = np.sqrt(np.mean((cp_lat - cp_truth)**2))

        impr_std = (rmse_bg - rmse_std) / rmse_bg * 100
        impr_lat = (rmse_bg - rmse_lat) / rmse_bg * 100

        results.append({
            "airfoil": airfoil, "rmse_bg": rmse_bg,
            "impr_std": impr_std, "impr_lat": impr_lat,
        })

    avg_impr = np.mean([r['impr_lat'] for r in results]) if results else 0
    avg_std = np.mean([r['impr_std'] for r in results]) if results else 0
    return avg_impr, avg_std, results


# ================================================================
# Ablation 1: Latent Dimension
# ================================================================

def ablation_latent_dim(cp_data):
    print("\n" + "=" * 60)
    print("Ablation 1: Latent Dimension")
    print("=" * 60)

    dims = [5, 10, 20, 32]
    dim_results = []

    for dim in dims:
        print(f"\n  [latent_dim={dim}]")
        vae, mean, std, recon_rmse = train_vae(cp_data, latent_dim=dim, epochs=300)
        avg_impr, avg_std, details = run_osse(vae, mean, std)
        print(f"    Recon RMSE: {recon_rmse:.4f}")
        print(f"    DA improvement (latent): {avg_impr:.1f}%")
        print(f"    DA improvement (std):    {avg_std:.1f}%")
        dim_results.append({
            "dim": dim, "recon_rmse": recon_rmse,
            "avg_impr_lat": avg_impr, "avg_impr_std": avg_std,
            "details": details,
        })

    return dim_results


# ================================================================
# Ablation 2: Training Epochs
# ================================================================

def ablation_epochs(cp_data):
    print("\n" + "=" * 60)
    print("Ablation 2: VAE Training Epochs")
    print("=" * 60)

    epoch_list = [30, 100, 300, 1000]
    epoch_results = []

    for epochs in epoch_list:
        print(f"\n  [epochs={epochs}]")
        vae, mean, std, recon_rmse = train_vae(cp_data, latent_dim=10, epochs=epochs)
        avg_impr, avg_std, details = run_osse(vae, mean, std)
        print(f"    Recon RMSE: {recon_rmse:.4f}")
        print(f"    DA improvement (latent): {avg_impr:.1f}%")
        epoch_results.append({
            "epochs": epochs, "recon_rmse": recon_rmse,
            "avg_impr_lat": avg_impr, "avg_impr_std": avg_std,
            "details": details,
        })

    return epoch_results


# ================================================================
# Plotting
# ================================================================

def plot_ablation_results(dim_results, epoch_results):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # (a) Latent dim vs Reconstruction RMSE
    ax = axes[0, 0]
    dims = [r['dim'] for r in dim_results]
    recon_rmses = [r['recon_rmse'] for r in dim_results]
    ax.plot(dims, recon_rmses, 'bo-', lw=2, markersize=8)
    ax.set_xlabel('隐空间维度')
    ax.set_ylabel('重构RMSE')
    ax.set_title('(a) 隐空间维度 vs VAE重构精度')
    ax.set_xticks(dims)
    ax.grid(True, alpha=0.3)

    # (b) Latent dim vs DA improvement
    ax = axes[0, 1]
    imprs = [r['avg_impr_lat'] for r in dim_results]
    ax.bar(range(len(dims)), imprs, color=['#4472C4', '#ED7D31', '#A5A5A5', '#FFC000'],
           edgecolor='black', linewidth=0.5)
    for i, (d, v) in enumerate(zip(dims, imprs)):
        ax.text(i, v + 1, f'{v:.1f}%', ha='center', fontsize=10)
    ax.set_xticks(range(len(dims)))
    ax.set_xticklabels([f'dim={d}' for d in dims])
    ax.set_ylabel('平均RMSE改进率 (%)')
    ax.set_title('(b) 隐空间维度 vs 同化改进率')
    ax.grid(True, axis='y', alpha=0.3)

    # (c) Epochs vs Reconstruction RMSE
    ax = axes[1, 0]
    epochs = [r['epochs'] for r in epoch_results]
    recon_rmses_e = [r['recon_rmse'] for r in epoch_results]
    ax.semilogx(epochs, recon_rmses_e, 'rs-', lw=2, markersize=8)
    ax.set_xlabel('训练轮数 (epochs)')
    ax.set_ylabel('重构RMSE')
    ax.set_title('(c) 训练轮数 vs VAE重构精度')
    ax.set_xticks(epochs)
    ax.set_xticklabels([str(e) for e in epochs])
    ax.grid(True, alpha=0.3)

    # (d) Epochs vs DA improvement
    ax = axes[1, 1]
    imprs_e = [r['avg_impr_lat'] for r in epoch_results]
    ax.bar(range(len(epochs)), imprs_e, color=['#C00000', '#ED7D31', '#70AD47', '#4472C4'],
           edgecolor='black', linewidth=0.5)
    for i, (e, v) in enumerate(zip(epochs, imprs_e)):
        ax.text(i, v + 1, f'{v:.1f}%', ha='center', fontsize=10)
    ax.set_xticks(range(len(epochs)))
    ax.set_xticklabels([f'{e} epochs' for e in epochs])
    ax.set_ylabel('平均RMSE改进率 (%)')
    ax.set_title('(d) 训练轮数 vs 同化改进率')
    ax.grid(True, axis='y', alpha=0.3)

    fig.suptitle('VAE-DA耦合依赖性消融实验', fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig_ablation_vae_da.png", bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {OUTPUT_DIR / 'fig_ablation_vae_da.png'}")

    # Summary table figure
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axis('off')

    col_labels = ['实验条件', '重构RMSE', '隐空间3D-Var改进率', '标准3D-Var改进率']
    cell_text = []
    for r in dim_results:
        cell_text.append([
            f"latent_dim = {r['dim']}",
            f"{r['recon_rmse']:.4f}",
            f"{r['avg_impr_lat']:.1f}%",
            f"{r['avg_impr_std']:.1f}%",
        ])
    cell_text.append(['', '', '', ''])  # separator
    for r in epoch_results:
        cell_text.append([
            f"epochs = {r['epochs']}",
            f"{r['recon_rmse']:.4f}",
            f"{r['avg_impr_lat']:.1f}%",
            f"{r['avg_impr_std']:.1f}%",
        ])

    table = ax.table(cellText=cell_text, colLabels=col_labels, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.8)

    for j in range(len(col_labels)):
        table[0, j].set_facecolor('#4472C4')
        table[0, j].set_text_props(color='white', fontweight='bold')
    for i in range(len(cell_text)):
        color = '#D9E2F3' if i < len(dim_results) else ('#F2F2F2' if i == len(dim_results) else '#E2EFDA')
        for j in range(len(col_labels)):
            table[i + 1, j].set_facecolor(color)

    ax.set_title('VAE-DA耦合依赖性消融实验结果汇总\n(5个测试翼型平均, obs_fraction=0.3, obs_noise=0.05)',
                 fontsize=12, pad=20)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig_ablation_vae_da_table.png", bbox_inches='tight')
    plt.close()
    print(f"Saved: {OUTPUT_DIR / 'fig_ablation_vae_da_table.png'}")


# ================================================================
# Main
# ================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("VAE-DA Coupling Dependency Ablation Study")
    print("Addresses: Expert 2(2)")
    print("=" * 60)

    cp_data, meta = load_all_cp()

    dim_results = ablation_latent_dim(cp_data)
    epoch_results = ablation_epochs(cp_data)

    plot_ablation_results(dim_results, epoch_results)

    # Print final summary
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print("\nLatent Dimension Ablation:")
    print(f"  {'dim':<6} {'Recon RMSE':<12} {'DA Improvement':<15}")
    for r in dim_results:
        print(f"  {r['dim']:<6} {r['recon_rmse']:<12.4f} {r['avg_impr_lat']:<15.1f}%")

    print("\nTraining Epochs Ablation:")
    print(f"  {'epochs':<8} {'Recon RMSE':<12} {'DA Improvement':<15}")
    for r in epoch_results:
        print(f"  {r['epochs']:<8} {r['recon_rmse']:<12.4f} {r['avg_impr_lat']:<15.1f}%")
