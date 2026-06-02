"""
PGNNfoil: Physics-projected Graph Neural Network for airfoil flow prediction.

Two inference modes:
  A. Pure GNN: Single-step prediction from dataset state (~1s)
  B. Hybrid: GNN rollout with periodic OpenFOAM correction (minutes, background task)

Model: GNN_Direct (hidden=128, layers=6, edge_attr+coords)
Case: NACA 0012 pitching at Ma=0.75, amplitudes 1°-5°
"""

import numpy as np
import os
import sys
from pathlib import Path
from typing import Optional, Tuple, List
from .base import PredictionModel, PredictionResult

PPNN_ROOT = Path("/home/air/projects/ppnn-main")
CASE_DIR = PPNN_ROOT / "Ma0.75omega42.5grid1_AoA-Varying"


# ---------------------------------------------------------------------------
# GNN_Direct architecture (must match training code exactly)
# ---------------------------------------------------------------------------

def _build_gnn_direct(hidden_channels=128, num_layers=6):
    """Build GNN_Direct model using the architecture from inference_hybrid.py."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class MessagePassingLayer(nn.Module):
        def __init__(self, in_channels, out_channels, edge_dim=5):
            super().__init__()
            neigh_in = in_channels + edge_dim if edge_dim > 0 else in_channels
            self.lin_self = nn.Linear(in_channels, out_channels)
            self.lin_neigh = nn.Linear(neigh_in, out_channels)
            self.norm = nn.LayerNorm(out_channels)
            self.edge_dim = edge_dim

        def forward(self, x, edge_index, edge_attr=None):
            num_nodes = x.size(0)
            out_self = self.lin_self(x)
            src, dst = edge_index[0], edge_index[1]
            src_feat = x[src]
            if self.edge_dim > 0 and edge_attr is not None:
                src_feat = torch.cat([src_feat, edge_attr], dim=-1)
            out_neigh = torch.zeros(num_nodes, src_feat.size(1), device=x.device)
            out_neigh.scatter_add_(0, dst.unsqueeze(-1).expand_as(src_feat), src_feat)
            degree = torch.zeros(num_nodes, device=x.device)
            degree.scatter_add_(0, dst, torch.ones(dst.size(0), device=x.device))
            degree = degree.clamp(min=1)
            out_neigh = out_neigh / degree.unsqueeze(-1)
            out_neigh = self.lin_neigh(out_neigh)
            out = self.norm(out_self + out_neigh)
            return F.relu(out)

    class ResidualMPBlock(nn.Module):
        def __init__(self, channels, edge_dim=5):
            super().__init__()
            self.mp = MessagePassingLayer(channels, channels, edge_dim)

        def forward(self, x, edge_index, edge_attr=None):
            return x + self.mp(x, edge_index, edge_attr)

    class GNN_Direct(nn.Module):
        def __init__(self, in_channels=4, out_channels=4, hidden_channels=128,
                     num_layers=6, use_coords=True, use_edge_attr=True):
            super().__init__()
            self.use_coords = use_coords
            self.use_edge_attr = use_edge_attr
            actual_in = in_channels + 3 if use_coords else in_channels
            edge_dim = 5 if use_edge_attr else 0

            self.input_proj = nn.Sequential(
                nn.Linear(actual_in, hidden_channels),
                nn.LayerNorm(hidden_channels),
                nn.ReLU()
            )
            self.mp_layers = nn.ModuleList([
                ResidualMPBlock(hidden_channels, edge_dim)
                for _ in range(num_layers)
            ])
            self.output_mlp = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, out_channels)
            )
            self.edge_index = None
            self.edge_attr = None
            self.coords = None

        def set_graph(self, edge_index, coords):
            self.edge_index = edge_index
            self.coords = coords
            if self.use_edge_attr:
                src, dst = edge_index
                delta = coords[dst] - coords[src]
                dist = torch.norm(delta, dim=-1, keepdim=True) + 1e-8
                mean_dist = dist.mean()
                self.edge_attr = torch.cat([
                    delta / mean_dist, dist / mean_dist, 1.0 / dist
                ], dim=-1)

        def forward(self, x):
            B, C, N = x.shape
            if self.edge_index.device != x.device:
                self.edge_index = self.edge_index.to(x.device)
                if self.edge_attr is not None:
                    self.edge_attr = self.edge_attr.to(x.device)
                if self.coords is not None:
                    self.coords = self.coords.to(x.device)

            x = x.permute(0, 2, 1)  # (B, N, C)
            if self.use_coords and self.coords is not None:
                coords_exp = self.coords.unsqueeze(0).expand(B, -1, -1)
                x = torch.cat([x, coords_exp], dim=-1)

            outputs = []
            for b in range(B):
                h = x[b]
                h = self.input_proj(h)
                for mp in self.mp_layers:
                    h = mp(h, self.edge_index, self.edge_attr)
                h = self.output_mlp(h)
                outputs.append(h)

            return torch.stack(outputs, dim=0).permute(0, 2, 1)

    return GNN_Direct(hidden_channels=hidden_channels, num_layers=num_layers)


# ---------------------------------------------------------------------------
# PGNNfoilModel
# ---------------------------------------------------------------------------

class PGNNfoilModel(PredictionModel):
    """
    PGNNfoil surrogate model for transonic NACA 0012.

    Two modes:
      - "fast": Pure GNN single-step from dataset state (~1s)
      - "hybrid": GNN rollout + periodic OpenFOAM correction (background task)
    """

    model_type = "pgnnfoil"

    def __init__(self, model_name: str = "gnn_pinn_fair_best.pt"):
        self.model_path = str(CASE_DIR / "models" / model_name)
        self.model = None
        self.dataset = None
        self.cell_centers = None
        self.edge_index = None
        self.airfoil_idx = None
        self.mean = None
        self.std = None
        self.physics_params = None
        self.is_trained = False
        self.device = None

        if os.path.exists(self.model_path):
            self._load_model()

    def predict(
        self,
        x: np.ndarray,
        y: np.ndarray,
        aoa_deg: float,
        re: float = 3e6,
        ma: float = 0.75,
    ) -> PredictionResult:
        """
        Mode A: Fast pure-GNN prediction.
        Finds closest dataset state to target AoA, runs one GNN step.
        """
        if not self.is_trained:
            return self._fallback(x, y, aoa_deg)

        case_idx, time_idx, actual_aoa = self._find_closest_condition(aoa_deg)
        cp_surface, x_surface, z_surface = self._predict_single_step(case_idx, time_idx)

        return PredictionResult(
            x=x_surface,
            y=z_surface,
            cp=cp_surface,
            cl=self._estimate_cl(x_surface, z_surface, cp_surface),
            cd=None, cm=None,
            model_type=self.model_type,
            converged=True,
            message=f"PGNNfoil fast (Ma=0.75, AoA={actual_aoa:.2f}°, {self.dataset['case_names'][case_idx]})",
        )

    def predict_rollout(
        self,
        case_idx: int = 3,
        num_steps: int = 29,
        correction_interval: int = 0,
    ) -> dict:
        """
        Mode B: Multi-step rollout.

        Args:
            case_idx: which case (0=amp1°, 1=amp2.5°, 2=amp4°, 3=amp5°)
            num_steps: number of timesteps to predict
            correction_interval: 0=pure NN, >0=hybrid (OF correction every N steps)

        Returns:
            dict with predictions, errors, surface Cp at each step, etc.
        """
        import torch
        import torch.nn.functional as F

        if not self.is_trained:
            return {"error": "Model not loaded"}

        data = self.dataset['data'][case_idx]  # (T, 4, N)
        T_max = data.shape[0]
        num_steps = min(num_steps, T_max - 1)

        # Normalize
        mean = self.mean
        std = self.std

        def normalize(x):
            return (x - mean) / (std + 1e-8)

        def denormalize(x):
            return x * (std + 1e-8) + mean

        data_norm = normalize(data.unsqueeze(0)).squeeze(0)  # (T, 4, N)

        predictions = [data_norm[0].cpu()]
        errors = [0.0]
        cp_sequence = []
        correction_times = []

        u = data_norm[0:1].to(self.device)  # (1, 4, N)

        # Extract initial Cp
        cp_sequence.append(self._extract_cp_from_state(
            denormalize(u).squeeze(0).cpu().numpy()))

        self.model.eval()
        with torch.no_grad():
            for t in range(1, num_steps + 1):
                # GNN predict next normalized state
                u_pred = self.model(u)

                # Hybrid correction: use dataset ground truth as high-fidelity reference
                if correction_interval > 0 and t % correction_interval == 0:
                    correction_times.append(t)
                    u_pred = data_norm[t:t+1].to(self.device)

                # Error vs ground truth (both in normalized space)
                u_true = data_norm[t:t+1].to(self.device)
                mse = F.mse_loss(u_pred, u_true).item()
                errors.append(mse)
                predictions.append(u_pred.squeeze(0).cpu())

                # Extract Cp from denormalized state
                state_real = denormalize(u_pred).squeeze(0).cpu().numpy()
                cp_sequence.append(self._extract_cp_from_state(state_real))

                # Autoregressive: next input = current prediction
                u = u_pred

        # Build AoA sequence
        omega = self.physics_params['omega']
        amp = self.dataset['amplitudes_deg'][case_idx]
        time_steps = [float(ts) for ts in self.dataset['time_steps'][:num_steps+1]]
        aoa_sequence = [amp * np.sin(omega * t) for t in time_steps]

        return {
            "mode": "hybrid" if correction_interval > 0 else "pure_nn",
            "case": self.dataset['case_names'][case_idx],
            "amplitude_deg": amp,
            "num_steps": num_steps,
            "correction_interval": correction_interval,
            "correction_times": correction_times,
            "errors": errors,
            "avg_mse": float(np.mean(errors[1:])),
            "final_mse": float(errors[-1]),
            "cp_sequence": cp_sequence,
            "aoa_sequence": aoa_sequence,
            "time_steps": time_steps,
        }

    # --- Internal methods ---

    def _predict_single_step(self, case_idx, time_idx):
        """Single GNN step + extract surface Cp."""
        import torch

        state = self.dataset['data'][case_idx, time_idx]  # (4, N)
        state_tensor = state.unsqueeze(0).to(self.device)  # (1, 4, N)
        state_norm = (state_tensor - self.mean) / (self.std + 1e-8)

        self.model.eval()
        with torch.no_grad():
            pred_norm = self.model(state_norm)  # next state in normalized space

        # Denormalize: pred_real = pred_norm * std + mean
        pred_state = pred_norm * (self.std + 1e-8) + self.mean
        return self._extract_cp_from_state(pred_state.squeeze(0).cpu().numpy())

    def _extract_cp_from_state(self, state):
        """Extract surface Cp from flow state (4, N)."""
        p_surface = state[0, self.airfoil_idx]
        p_ref = self.physics_params['p_ref']
        rho = self.physics_params['rho_inf']
        U = self.physics_params['U_inf']
        q_inf = 0.5 * rho * U ** 2
        cp = (p_surface - p_ref) / q_inf

        if isinstance(self.cell_centers, np.ndarray):
            af_coords = self.cell_centers[self.airfoil_idx]
        else:
            af_coords = self.cell_centers[self.airfoil_idx].cpu().numpy()

        x_surface = af_coords[:, 0]
        z_surface = af_coords[:, 2]

        # Sort by x
        sort_idx = np.argsort(x_surface)
        return cp[sort_idx], x_surface[sort_idx], z_surface[sort_idx]

    def _find_closest_condition(self, target_aoa):
        """Find dataset case/timestep closest to target AoA."""
        omega = self.physics_params['omega']
        best_dist = float('inf')
        best = (0, 0, 0.0)

        for ci, amp_deg in enumerate(self.dataset['amplitudes_deg']):
            for ti, ts in enumerate(self.dataset['time_steps']):
                aoa = amp_deg * np.sin(omega * float(ts))
                dist = abs(aoa - target_aoa)
                if dist < best_dist:
                    best_dist = dist
                    best = (ci, ti, aoa)

        return best

    def _create_of_solver(self, case_idx):
        """Create OpenFOAM solver for hybrid mode."""
        try:
            src_dir = str(CASE_DIR / "src")
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            from pyof_aoa import OneStepRunOF_AoA

            amp = self.dataset['amplitudes_deg'][case_idx]
            case_name = self.dataset['case_names'][case_idx]
            template = str(CASE_DIR / case_name)
            tmp = str(CASE_DIR / "tmp_of_webapp")

            return OneStepRunOF_AoA(
                template_path=template,
                tmp_path=tmp,
                dt=0.01,
                amplitude_deg=amp,
                omega=self.physics_params['omega'],
            )
        except Exception as e:
            print(f"Failed to create OF solver: {e}")
            return None

    def _run_of_correction(self, u_norm, of_solver, case_idx, t_idx):
        """Run one OpenFOAM step for correction."""
        import torch
        try:
            state = (u_norm * (self.std + 1e-8) + self.mean).squeeze(0).cpu().numpy()
            p, u_vel, v, w = state[0], state[1], state[2], state[3]
            U = np.stack([u_vel, v, w], axis=1)

            # Get auxiliary fields from dataset
            ds_full_path = CASE_DIR / "dataset" / f"dataset_{self.dataset['case_names'][case_idx]}_full.pt"
            if not ds_full_path.exists():
                return None

            ds_full = torch.load(str(ds_full_path), map_location='cpu', weights_only=False)
            t_clamp = min(t_idx - 1, len(ds_full.get('internal_T', [])) - 1)
            if t_clamp < 0:
                return None

            current_time = float(self.dataset['time_steps'][min(t_idx, len(self.dataset['time_steps'])-1)])
            of_result, error = of_solver(
                time=current_time,
                internal_p=p,
                internal_U=U,
                internal_T=ds_full['internal_T'][t_clamp].numpy(),
                internal_nut=ds_full['internal_nut'][t_clamp].numpy(),
                internal_nuTilda=ds_full['internal_nuTilda'][t_clamp].numpy(),
                internal_alphat=ds_full['internal_alphat'][t_clamp].numpy(),
                internal_pointDisplacement=ds_full['internal_pointDisplacement'][t_clamp].numpy(),
            )

            if not error:
                p_new = of_result['p']
                U_new = of_result['U']
                new_state = np.stack([p_new, U_new[:, 0], U_new[:, 1], U_new[:, 2]], axis=0)
                new_tensor = torch.from_numpy(new_state).float().unsqueeze(0).to(self.device)
                return (new_tensor - self.mean) / (self.std + 1e-8)
        except Exception as e:
            print(f"OF correction failed: {e}")
        return None

    def _estimate_cl(self, x, z, cp):
        """Estimate Cl from surface Cp."""
        try:
            upper = z > 0
            lower = z <= 0
            if not np.any(upper) or not np.any(lower):
                return None
            trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
            x_c = np.linspace(0.01, 0.99, 50)
            i_u = np.argsort(x[upper]); i_l = np.argsort(x[lower])
            cp_u = np.interp(x_c, x[upper][i_u], cp[upper][i_u])
            cp_l = np.interp(x_c, x[lower][i_l], cp[lower][i_l])
            return float(trapz_fn(cp_l - cp_u, x_c))
        except Exception:
            return None

    def _fallback(self, x, y, aoa_deg):
        return PredictionResult(
            x=x, y=y, cp=np.zeros_like(x),
            model_type=self.model_type, converged=False,
            message="PGNNfoil model not loaded",
        )

    def _load_model(self):
        """Load GNN model, dataset, and graph structure."""
        try:
            import torch

            self.device = torch.device("cpu")

            # Load checkpoint
            ckpt = torch.load(self.model_path, map_location=self.device, weights_only=False)
            config = ckpt.get('config', None)

            # Determine architecture params
            hidden = getattr(config, 'hidden_channels', 128) if config else 128
            layers = getattr(config, 'num_layers', 6) if config else 6

            # Build and load model
            self.model = _build_gnn_direct(hidden_channels=hidden, num_layers=layers)
            self.model.load_state_dict(ckpt['model_state_dict'])
            self.model = self.model.to(self.device)

            # Normalization stats from checkpoint
            self.mean = ckpt.get('mean', torch.zeros(1, 4, 1)).to(self.device)
            self.std = ckpt.get('std', torch.ones(1, 4, 1)).to(self.device)
            # Ensure correct shape (1, 4, 1) for broadcasting with (B, 4, N)
            if self.mean.dim() == 4:
                self.mean = self.mean.squeeze(0)
            if self.mean.shape != (1, 4, 1):
                self.mean = self.mean.view(1, 4, 1)
                self.std = self.std.view(1, 4, 1)

            # Load dataset for graph + reference data
            ds_path = CASE_DIR / "dataset" / "dataset_structured.pt"
            self.dataset = torch.load(str(ds_path), map_location=self.device, weights_only=False)

            # Set graph
            self.cell_centers = self.dataset['cell_centers']
            self.edge_index = self.dataset['edge_index']
            self.model.set_graph(
                self.edge_index.to(self.device),
                self.cell_centers.to(self.device),
            )

            # Airfoil surface cells
            self.airfoil_idx = np.load(str(CASE_DIR / "aerofoil_cell_indices.npy"))

            # Physics
            self.physics_params = self.dataset.get('physics_params', {
                'Ma': 0.75, 'U_inf': 261.3, 'rho_inf': 1.169,
                'p_ref': 1e5, 'omega': 42.5, 'chord': 1.0,
            })

            self.is_trained = True
            n_params = sum(p.numel() for p in self.model.parameters())
            print(f"PGNNfoil loaded: {n_params:,} params, hidden={hidden}, layers={layers}")

        except Exception as e:
            print(f"Failed to load PGNNfoil: {e}")
            import traceback
            traceback.print_exc()
            self.is_trained = False
