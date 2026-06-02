"""Airfoil geometry loading and processing.

Supports UIUC Selig and Lednicer formats.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Optional

import numpy as np

# Default search path for airfoil .dat files
_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "airfoils"


@dataclass
class Airfoil:
    """Airfoil geometry container."""
    name: str
    x: np.ndarray  # x coordinates (normalized by chord)
    y: np.ndarray  # y coordinates (normalized by chord)

    @property
    def n_points(self) -> int:
        return len(self.x)

    @property
    def chord(self) -> float:
        return float(self.x.max() - self.x.min())

    def normalize(self) -> "Airfoil":
        """Normalize coordinates so chord = 1.0 and LE at origin."""
        x_min, x_max = self.x.min(), self.x.max()
        chord = x_max - x_min
        x_norm = (self.x - x_min) / chord
        y_norm = self.y / chord
        return Airfoil(self.name, x_norm, y_norm)

    def split_surfaces(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split into upper and lower surfaces.

        Returns:
            x_upper, y_upper, x_lower, y_lower
        """
        # Find leading edge (minimum x)
        le_idx = np.argmin(self.x)

        # Selig format: TE -> upper surface -> LE -> lower surface -> TE
        # Points before LE are upper surface (reversed order)
        # Points after LE are lower surface
        x_upper = self.x[:le_idx + 1][::-1]
        y_upper = self.y[:le_idx + 1][::-1]
        x_lower = self.x[le_idx:]
        y_lower = self.y[le_idx:]

        return x_upper, y_upper, x_lower, y_lower

    def compute_arc_length(self) -> np.ndarray:
        """Compute arc length coordinate s along the surface.

        Returns normalized arc length from 0 (LE lower) to 1 (LE upper),
        with 0.5 at trailing edge.
        """
        dx = np.diff(self.x)
        dy = np.diff(self.y)
        ds = np.sqrt(dx**2 + dy**2)
        s = np.concatenate([[0], np.cumsum(ds)])
        return s / s[-1]  # Normalize to [0, 1]

    def interpolate(self, n_points: int = 200) -> "Airfoil":
        """Interpolate airfoil to specified number of points.

        Uses cosine spacing for better LE/TE resolution.
        """
        from scipy.interpolate import interp1d

        x_up, y_up, x_lo, y_lo = self.split_surfaces()

        # Cosine spacing for each surface
        n_half = n_points // 2
        beta = np.linspace(0, np.pi, n_half)
        x_new = 0.5 * (1 - np.cos(beta))  # 0 to 1 with clustering at ends

        # Interpolate upper surface
        f_up = interp1d(x_up, y_up, kind='cubic', fill_value='extrapolate')
        y_up_new = f_up(x_new)

        # Interpolate lower surface
        f_lo = interp1d(x_lo, y_lo, kind='cubic', fill_value='extrapolate')
        y_lo_new = f_lo(x_new)

        # Combine: upper (TE->LE) + lower (LE->TE), skip duplicate LE
        x_combined = np.concatenate([x_new[::-1], x_new[1:]])
        y_combined = np.concatenate([y_up_new[::-1], y_lo_new[1:]])

        return Airfoil(self.name, x_combined, y_combined)

    def to_dat(self, path: Path | str) -> None:
        """Export to Selig format .dat file."""
        path = Path(path)
        with open(path, 'w') as f:
            f.write(f"{self.name}\n")
            for xi, yi in zip(self.x, self.y):
                f.write(f"{xi:.6f}  {yi:.6f}\n")

    def to_points_3d(self, z: float = 0.0) -> np.ndarray:
        """Convert to 3D points array for mesh generation.

        Args:
            z: z-coordinate for the 2D slice

        Returns:
            Array of shape (n_points, 3)
        """
        return np.column_stack([self.x, self.y, np.full_like(self.x, z)])


def load_selig(path: Path | str) -> Airfoil:
    """Load airfoil in Selig format.

    Selig format:
        - First line: airfoil name
        - Following lines: x y coordinates
        - Starts at TE upper, goes to LE, then to TE lower
    """
    path = Path(path)
    lines = path.read_text().strip().split('\n')

    name = lines[0].strip()
    coords = []

    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
        parts = re.split(r'\s+', line)
        if len(parts) >= 2:
            try:
                x, y = float(parts[0]), float(parts[1])
                coords.append((x, y))
            except ValueError:
                continue

    coords = np.array(coords)
    return Airfoil(name, coords[:, 0], coords[:, 1])


def load_lednicer(path: Path | str) -> Airfoil:
    """Load airfoil in Lednicer format.

    Lednicer format:
        - First line: airfoil name
        - Second line: number of upper/lower points
        - Blank line
        - Upper surface coordinates (LE to TE)
        - Blank line
        - Lower surface coordinates (LE to TE)
    """
    path = Path(path)
    lines = path.read_text().strip().split('\n')

    name = lines[0].strip()

    # Find blank line indices to separate sections
    upper_coords = []
    lower_coords = []
    section = 0  # 0=header, 1=upper, 2=lower

    for line in lines[2:]:  # Skip name and count line
        line = line.strip()
        if not line:
            section += 1
            continue

        parts = re.split(r'\s+', line)
        if len(parts) >= 2:
            try:
                x, y = float(parts[0]), float(parts[1])
                if section == 1:
                    upper_coords.append((x, y))
                elif section == 2:
                    lower_coords.append((x, y))
            except ValueError:
                continue

    # Convert to Selig order: TE upper -> LE -> TE lower
    upper = np.array(upper_coords)[::-1]  # Reverse upper to go TE->LE
    lower = np.array(lower_coords)[1:]     # Skip duplicate LE point

    coords = np.vstack([upper, lower])
    return Airfoil(name, coords[:, 0], coords[:, 1])


def _detect_format(path: Path) -> str:
    """Detect whether a .dat file is Selig or Lednicer format.

    Lednicer: second line contains two numbers (upper/lower point counts).
    Selig: second line is a coordinate pair or continuation of coords.
    """
    lines = path.read_text().strip().split('\n')
    if len(lines) < 3:
        return "selig"

    second = lines[1].strip()
    parts = re.split(r'\s+', second)

    # Lednicer second line looks like "33.  33." or "33 33"
    if len(parts) == 2:
        try:
            a, b = float(parts[0]), float(parts[1])
            # Point counts are integers > 1 and roughly equal; coords have y near 0
            if a == int(a) and b == int(b) and a > 1 and b > 1:
                # Check if line 3 is blank (Lednicer has blank between header and data)
                if len(lines) > 2 and lines[2].strip() == "":
                    return "lednicer"
        except ValueError:
            pass

    return "selig"


def close_trailing_edge(af: Airfoil, tol: float = 1e-6) -> Airfoil:
    """Ensure the airfoil has a closed trailing edge.

    If the first and last points don't coincide, average them to close.
    """
    dx = af.x[0] - af.x[-1]
    dy = af.y[0] - af.y[-1]
    gap = np.sqrt(dx**2 + dy**2)

    if gap < tol:
        return af

    # Average the TE upper/lower to get a single TE point
    x_te = 0.5 * (af.x[0] + af.x[-1])
    y_te = 0.5 * (af.y[0] + af.y[-1])
    x_new = af.x.copy()
    y_new = af.y.copy()
    x_new[0] = x_new[-1] = x_te
    y_new[0] = y_new[-1] = y_te
    return Airfoil(af.name, x_new, y_new)


def validate(af: Airfoil) -> list[str]:
    """Check airfoil data for common issues. Returns list of warnings."""
    warnings = []

    if af.n_points < 10:
        warnings.append(f"Too few points ({af.n_points}), need >= 10")

    if af.chord < 0.5 or af.chord > 2.0:
        warnings.append(f"Unusual chord length {af.chord:.4f}, expected ~1.0")

    # Check x range
    if af.x.min() < -0.01 or af.x.max() > 1.01:
        warnings.append(f"x range [{af.x.min():.4f}, {af.x.max():.4f}] outside [0,1]")

    # Check TE gap
    te_gap = np.sqrt((af.x[0] - af.x[-1])**2 + (af.y[0] - af.y[-1])**2)
    if te_gap > 0.02:
        warnings.append(f"Large trailing edge gap: {te_gap:.4f}")

    # Check for duplicate consecutive points
    dx = np.diff(af.x)
    dy = np.diff(af.y)
    ds = np.sqrt(dx**2 + dy**2)
    n_dup = np.sum(ds < 1e-10)
    if n_dup > 0:
        warnings.append(f"{n_dup} duplicate consecutive point(s)")

    return warnings


def load_airfoil(name_or_path: str | Path) -> Airfoil:
    """Load an airfoil from a file path or by name from data/airfoils/.

    Auto-detects Selig vs Lednicer format.

    Args:
        name_or_path: Either a file path (absolute or relative) or an airfoil
            name like "naca4412" which resolves to data/airfoils/naca4412.dat.
    """
    path = Path(name_or_path)

    # If not a direct file, try data/airfoils/<name>.dat
    if not path.exists():
        candidate = _DATA_DIR / f"{path.stem}.dat"
        if candidate.exists():
            path = candidate
        else:
            raise FileNotFoundError(
                f"Airfoil not found: {name_or_path} "
                f"(also checked {candidate})"
            )

    fmt = _detect_format(path)
    if fmt == "lednicer":
        return load_lednicer(path)
    return load_selig(path)
