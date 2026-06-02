"""
File-based storage for observation data.
"""

import json
import uuid
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from .models import ObservationData, ObservationMetadata


class ObservationStorage:
    """File-based observation data storage."""

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(self, obs: ObservationData) -> str:
        """
        Save observation data to disk.

        Returns:
            obs_id: unique identifier for the observation
        """
        meta = obs.metadata
        if not meta.obs_id:
            meta.obs_id = uuid.uuid4().hex[:8]
        if not meta.timestamp:
            meta.timestamp = datetime.now().isoformat()
        if not meta.created_at:
            meta.created_at = datetime.now().isoformat()

        meta.n_points = len(obs.x)
        meta.cp_min = float(np.min(obs.cp))
        meta.cp_max = float(np.max(obs.cp))

        # Create directory
        obs_dir = self.base_dir / meta.airfoil / meta.obs_id
        obs_dir.mkdir(parents=True, exist_ok=True)

        # Save CSV
        if obs.cp_error is not None:
            header = "x,cp,cp_error"
            data = np.column_stack([obs.x, obs.cp, obs.cp_error])
        else:
            header = "x,cp"
            data = np.column_stack([obs.x, obs.cp])

        np.savetxt(
            obs_dir / "obs_data.csv",
            data,
            header=header,
            delimiter=",",
            comments="",
        )

        # Save metadata
        meta_dict = {
            "obs_id": meta.obs_id,
            "airfoil": meta.airfoil,
            "aoa_deg": meta.aoa_deg,
            "re": meta.re,
            "ma": meta.ma,
            "source": meta.source,
            "timestamp": meta.timestamp,
            "n_points": meta.n_points,
            "cp_min": meta.cp_min,
            "cp_max": meta.cp_max,
            "created_at": meta.created_at,
            "extra": meta.extra,
        }
        with open(obs_dir / "metadata.json", "w") as f:
            json.dump(meta_dict, f, indent=2)

        return meta.obs_id

    def load(self, airfoil: str, obs_id: str) -> Optional[ObservationData]:
        """Load observation data from disk."""
        obs_dir = self.base_dir / airfoil / obs_id
        csv_path = obs_dir / "obs_data.csv"
        meta_path = obs_dir / "metadata.json"

        if not csv_path.exists():
            return None

        # Load CSV
        data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
        x = data[:, 0]
        cp = data[:, 1]
        cp_error = data[:, 2] if data.shape[1] > 2 else None

        # Load metadata
        if meta_path.exists():
            with open(meta_path) as f:
                meta_dict = json.load(f)
            meta = ObservationMetadata(
                obs_id=meta_dict.get("obs_id", obs_id),
                airfoil=meta_dict.get("airfoil", airfoil),
                aoa_deg=meta_dict.get("aoa_deg", 0.0),
                re=meta_dict.get("re", 3e6),
                ma=meta_dict.get("ma", 0.5),
                source=meta_dict.get("source", "unknown"),
                timestamp=meta_dict.get("timestamp", ""),
                n_points=meta_dict.get("n_points", len(x)),
                cp_min=meta_dict.get("cp_min", float(np.min(cp))),
                cp_max=meta_dict.get("cp_max", float(np.max(cp))),
                created_at=meta_dict.get("created_at", ""),
                extra=meta_dict.get("extra", {}),
            )
        else:
            meta = ObservationMetadata(
                obs_id=obs_id, airfoil=airfoil,
                n_points=len(x), cp_min=float(np.min(cp)), cp_max=float(np.max(cp)),
            )

        return ObservationData(metadata=meta, x=x, cp=cp, cp_error=cp_error)

    def list_all(self) -> Dict[str, List[dict]]:
        """List all observations grouped by airfoil."""
        result = {}
        if not self.base_dir.exists():
            return result

        for airfoil_dir in sorted(self.base_dir.iterdir()):
            if not airfoil_dir.is_dir() or airfoil_dir.name.startswith(('.', '_')):
                continue

            obs_list = []
            for obs_dir in sorted(airfoil_dir.iterdir()):
                if not obs_dir.is_dir():
                    continue
                meta_path = obs_dir / "metadata.json"
                if meta_path.exists():
                    with open(meta_path) as f:
                        obs_list.append(json.load(f))
                elif (obs_dir / "obs_data.csv").exists():
                    obs_list.append({
                        "obs_id": obs_dir.name,
                        "airfoil": airfoil_dir.name,
                        "n_points": 0,
                    })

            if obs_list:
                result[airfoil_dir.name] = obs_list

        return result

    def list_by_airfoil(self, airfoil: str) -> List[dict]:
        """List observations for a specific airfoil."""
        all_obs = self.list_all()
        return all_obs.get(airfoil, [])

    def delete(self, airfoil: str, obs_id: str) -> bool:
        """Delete an observation."""
        import shutil
        obs_dir = self.base_dir / airfoil / obs_id
        if obs_dir.exists():
            shutil.rmtree(obs_dir)
            # Clean up empty airfoil directory
            airfoil_dir = self.base_dir / airfoil
            if airfoil_dir.exists() and not list(airfoil_dir.iterdir()):
                airfoil_dir.rmdir()
            return True
        return False

    def get_for_da(self, airfoil: str, obs_id: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        Get observation data ready for DA algorithms.

        Returns:
            (x_obs, cp_obs) tuple or None
        """
        obs = self.load(airfoil, obs_id)
        if obs is None:
            return None
        return obs.x, obs.cp
