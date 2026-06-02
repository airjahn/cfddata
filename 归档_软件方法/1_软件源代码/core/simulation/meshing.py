"""Generate Gmsh .geo from Airfoil, run gmsh, convert to OpenFOAM polyMesh."""
from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

import numpy as np

from core.geometry.airfoil import Airfoil


def generate_geo(
    airfoil: Airfoil,
    geo_path: Path,
    *,
    far_distance: float = 20.0,
    lc_airfoil: float = 0.005,
    lc_far: float = 1.0,
    extrude_z: float = 0.01,
) -> None:
    """Write a Gmsh .geo file for a 2D airfoil in a rectangular farfield.

    Uses 2 BSplines (upper/lower surface) so that after Extrude the
    surface indices are predictable:
        out[2..5]  = farfield sides  (4 lines of outer box)
        out[6]     = airfoil upper surface
        out[7]     = airfoil lower surface

    Args:
        airfoil: Airfoil object (Selig order, normalised chord ~1).
        geo_path: Output .geo file path.
        far_distance: Distance from airfoil to farfield boundary.
        lc_airfoil: Mesh characteristic length on the airfoil.
        lc_far: Mesh characteristic length at the farfield.
        extrude_z: Extrusion thickness in z (single layer for 2D).
    """
    x_up, y_up, x_lo, y_lo = airfoil.split_surfaces()
    # upper: LE→TE, lower: LE→TE  (split_surfaces returns this order)

    lines: list[str] = []
    w = lines.append

    w("// Auto-generated Gmsh geo — BSpline airfoil in rectangular farfield")
    w(f"lc_af  = {lc_airfoil};")
    w(f"lc_far = {lc_far};")
    w("")

    # --- Farfield box (points 1-4, lines 1-4) ---
    fd = far_distance
    w(f"Point(1) = {{-{fd}, -{fd}, 0, lc_far}};")
    w(f"Point(2) = {{ {fd + 1}, -{fd}, 0, lc_far}};")  # +1 for wake
    w(f"Point(3) = {{ {fd + 1},  {fd}, 0, lc_far}};")
    w(f"Point(4) = {{-{fd},  {fd}, 0, lc_far}};")
    w("Line(1) = {1,2};")
    w("Line(2) = {2,3};")
    w("Line(3) = {3,4};")
    w("Line(4) = {4,1};")
    w("Line Loop(1) = {1,2,3,4};")
    w("")

    # --- Airfoil points ---
    # Upper surface: LE (index 0) → TE (index -1)
    # Lower surface: LE (index 0) → TE (index -1)
    pid = 5  # starting point id (1-4 used by box)

    upper_ids: list[int] = []
    for xi, yi in zip(x_up, y_up):
        w(f"Point({pid}) = {{{xi:.8f}, {yi:.8f}, 0, lc_af}};")
        upper_ids.append(pid)
        pid += 1

    # Lower surface: skip LE (same as upper[0]) and TE (same as upper[-1])
    lower_ids: list[int] = [upper_ids[0]]  # start at shared LE point
    for xi, yi in zip(x_lo[1:-1], y_lo[1:-1]):
        w(f"Point({pid}) = {{{xi:.8f}, {yi:.8f}, 0, lc_af}};")
        lower_ids.append(pid)
        pid += 1
    lower_ids.append(upper_ids[-1])  # end at shared TE point

    w("")

    # --- BSplines ---
    # BSpline 5: upper surface  LE → TE
    upper_str = ", ".join(str(i) for i in upper_ids)
    w(f"BSpline(5) = {{{upper_str}}};")

    # BSpline 6: lower surface  LE → TE
    lower_str = ", ".join(str(i) for i in lower_ids)
    w(f"BSpline(6) = {{{lower_str}}};")

    # Airfoil loop: upper (LE→TE) then -lower (TE→LE) = clockwise
    w("Line Loop(2) = {5, -6};")
    w("")

    # --- Surface (farfield with airfoil hole) ---
    w("Plane Surface(1) = {1, 2};")
    w("")

    # --- Extrude ---
    w(f"out[] = Extrude {{0, 0, {extrude_z}}} {{")
    w("  Surface{1};")
    w("  Layers{1};")
    w("  Recombine;")
    w("};")
    w("")

    # --- Physical groups ---
    # After Extrude of Surface(1) which has Line Loop(1)={1,2,3,4}
    # and Line Loop(2)={5,-6}:
    #   out[0] = back surface (extruded copy)
    #   out[1] = volume
    #   out[2] = side from Line(1)  — farfield bottom
    #   out[3] = side from Line(2)  — farfield right
    #   out[4] = side from Line(3)  — farfield top
    #   out[5] = side from Line(4)  — farfield left
    #   out[6] = side from BSpline(5) — airfoil upper
    #   out[7] = side from BSpline(6) — airfoil lower (reversed)
    w("Physical Volume(\"fluid\") = {out[1]};")
    w("Physical Surface(\"front\") = {1};")
    w("Physical Surface(\"back\")  = {out[0]};")
    w("Physical Surface(\"farfield\") = {out[2], out[3], out[4], out[5]};")
    w("Physical Surface(\"airfoil\")  = {out[6], out[7]};")
    w("")

    # --- Mesh settings ---
    w("Mesh.Algorithm = 6;          // Frontal-Delaunay")
    w("Mesh.RecombineAll = 0;       // keep triangles on 2D face")
    w("Mesh.CharacteristicLengthMin = lc_af * 0.5;")
    w("Mesh.CharacteristicLengthMax = lc_far * 2;")
    w("Mesh.Smoothing = 10;")

    geo_path.write_text("\n".join(lines) + "\n")


def run_gmsh(geo_path: Path, msh_path: Path | None = None) -> Path:
    """Run gmsh to produce a .msh file from a .geo file.

    Returns the path to the generated .msh file.
    """
    if msh_path is None:
        msh_path = geo_path.with_suffix(".msh")
    subprocess.run(
        ["gmsh", str(geo_path), "-3", "-o", str(msh_path), "-format", "msh2"],
        check=True,
        capture_output=True,
        text=True,
    )
    return msh_path


def _foam_env_cmd(cmd: str) -> str:
    """Wrap a command so that the OpenFOAM environment is sourced first."""
    return f"source /home/air/OpenFOAM/OpenFOAM-8/etc/bashrc 2>/dev/null; {cmd}"


def msh_to_foam(case_dir: Path, msh_path: Path) -> None:
    """Convert Gmsh .msh to OpenFOAM polyMesh using gmshToFoam."""
    subprocess.run(
        _foam_env_cmd(f"gmshToFoam {msh_path.resolve()}"),
        shell=True,
        executable="/bin/bash",
        cwd=case_dir,
        check=True,
        capture_output=True,
        text=True,
    )


def fix_boundary_types(case_dir: Path) -> None:
    """Patch constant/polyMesh/boundary so OpenFOAM sees correct types.

    gmshToFoam writes everything as 'patch'; we need:
      - airfoil  → wall
      - front/back → empty  (2D simulation)
      - farfield → patch  (already correct)
    """
    bnd_path = case_dir / "constant" / "polyMesh" / "boundary"
    text = bnd_path.read_text()

    # airfoil → wall
    text = text.replace(
        '    airfoil\n    {\n        type            patch;',
        '    airfoil\n    {\n        type            wall;',
    )

    # front/back → empty for 2D
    for name in ("front", "back"):
        text = text.replace(
            f'    {name}\n    {{\n        type            patch;',
            f'    {name}\n    {{\n        type            empty;',
        )

    bnd_path.write_text(text)


def generate_mesh(
    airfoil: Airfoil,
    case_dir: Path,
    **geo_kwargs,
) -> None:
    """Full pipeline: Airfoil → .geo → .msh → polyMesh with correct boundary types."""
    geo_path = case_dir / "airfoil.geo"
    msh_path = case_dir / "airfoil.msh"

    generate_geo(airfoil, geo_path, **geo_kwargs)
    run_gmsh(geo_path, msh_path)
    msh_to_foam(case_dir, msh_path)
    fix_boundary_types(case_dir)
