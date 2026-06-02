"""
Data models for observation data.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import numpy as np


@dataclass
class ObservationMetadata:
    """Metadata for an observation record."""
    obs_id: str
    airfoil: str
    aoa_deg: float
    re: float = 3e6
    ma: float = 0.5
    source: str = "wind_tunnel"
    timestamp: str = ""
    n_points: int = 0
    cp_min: float = 0.0
    cp_max: float = 0.0
    created_at: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ObservationData:
    """Full observation data with metadata."""
    metadata: ObservationMetadata
    x: np.ndarray          # x/c coordinates of measurement points
    cp: np.ndarray          # measured Cp values
    cp_error: Optional[np.ndarray] = None  # measurement error per point

    @property
    def n_points(self) -> int:
        return len(self.x)
