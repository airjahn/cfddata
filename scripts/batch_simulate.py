#!/usr/bin/env python3
"""Batch CFD simulation script for multiple airfoils.

Directory Structure:
    runs/
      {airfoil}/
        {condition_id}/     # OpenFOAM case directory
    results/
      {airfoil}/
        {condition_id}/     # Cp data and plots

Usage:
    python scripts/batch_simulate.py                    # Run all airfoils
    python scripts/batch_simulate.py --airfoils naca0012,rae2822  # Specific airfoils
    python scripts/batch_simulate.py --dry-run          # Preview without running
    python scripts/batch_simulate.py --aoa 5.0 --re 2e6 # Custom condition
    python scripts/batch_simulate.py --timeout 600      # 10 min timeout per case
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add project root to path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from core.geometry import load_airfoil, validate
from core.simulation.build_case import build_case
from core.simulation.run_solver import run_solver

# Directories
DATA_DIR = REPO_ROOT / "data" / "airfoils"
RUNS_DIR = REPO_ROOT / "runs"
RESULTS_DIR = REPO_ROOT / "results"
CFD_RESULTS_DIR = RESULTS_DIR / "cfd"

# Default simulation parameters
DEFAULT_CONDITION = {
    "aoa_deg": 3.86,
    "re": 3_000_000,
    "ma": 0.5,
    "solver": "simpleFoam",
}


def make_condition_id(condition: dict) -> str:
    """Generate a condition ID from parameters.

    Format: aoa{aoa}_re{re}_ma{ma}
    Examples: aoa3.86_re3.0e6_ma0.5, aoa5.0_re2.0e6_ma0.3
    """
    aoa = condition["aoa_deg"]
    re = condition["re"]
    ma = condition["ma"]

    # Format Re in scientific notation (compact)
    if re >= 1e6:
        re_str = f"{re/1e6:.1f}e6"
    elif re >= 1e3:
        re_str = f"{re/1e3:.0f}e3"
    else:
        re_str = f"{re:.0f}"

    return f"aoa{aoa}_re{re_str}_ma{ma}"


def get_available_airfoils() -> list[str]:
    """List all available airfoil names."""
    return sorted([f.stem for f in DATA_DIR.glob("*.dat")])


def run_single_simulation(airfoil_name: str, condition: dict, dry_run: bool = False) -> dict:
    """Run CFD simulation for a single airfoil.

    Directory structure:
        runs/{airfoil}/{condition_id}/     - OpenFOAM case
        results/{airfoil}/{condition_id}/  - Output files

    Returns:
        dict with keys: airfoil, condition_id, status, message, cp_min, cp_max, n_points, time_sec
    """
    condition_id = make_condition_id(condition)

    result = {
        "airfoil": airfoil_name,
        "condition_id": condition_id,
        "condition": {
            "aoa_deg": condition["aoa_deg"],
            "re": condition["re"],
            "ma": condition["ma"],
        },
        "status": "pending",
        "message": "",
        "cp_min": None,
        "cp_max": None,
        "n_points": None,
        "time_sec": None,
    }

    start_time = time.time()

    try:
        # Validate airfoil
        print(f"\n{'='*60}")
        print(f"Processing: {airfoil_name} @ {condition_id}")
        print(f"{'='*60}")

        af = load_airfoil(airfoil_name)
        warnings = validate(af)
        if warnings:
            print(f"  Warnings: {', '.join(warnings)}")
        print(f"  Points: {af.n_points}")

        if dry_run:
            result["status"] = "dry_run"
            result["message"] = "Dry run - skipped actual simulation"
            print(f"  [DRY RUN] Would simulate with AoA={condition['aoa_deg']}°, Re={condition['re']:.0e}")
            return result

        # Create airfoil-specific directories
        airfoil_runs_dir = RUNS_DIR / airfoil_name
        airfoil_results_dir = CFD_RESULTS_DIR / airfoil_name
        airfoil_runs_dir.mkdir(parents=True, exist_ok=True)
        airfoil_results_dir.mkdir(parents=True, exist_ok=True)

        # Build config with new structure
        cfg = {
            "case": {
                "case_id": condition_id,
                "airfoil": airfoil_name,
                "aoa_deg": condition["aoa_deg"],
                "re": condition["re"],
                "ma": condition["ma"],
                "solver": condition["solver"],
            },
            "simulation": {"run_root": str(airfoil_runs_dir)},
            "output": {"save_dir": str(airfoil_results_dir / condition_id)},
        }

        # Build case (mesh + BCs)
        print(f"  Building case...")
        case_dir = build_case(cfg)
        print(f"  Case directory: {case_dir}")

        # Run solver
        print(f"  Running solver ({condition['solver']})...")
        run_solver(cfg, case_dir)
        print(f"  Solver completed.")

        # Post-process
        print(f"  Post-processing...")
        cp_data = postprocess_case(case_dir, airfoil_name, condition, cfg)

        result["status"] = "completed"
        result["message"] = "Simulation completed successfully"
        result["cp_min"] = cp_data["cp_min"]
        result["cp_max"] = cp_data["cp_max"]
        result["n_points"] = cp_data["n_points"]

    except Exception as e:
        result["status"] = "failed"
        result["message"] = str(e)
        print(f"  ERROR: {e}")
        traceback.print_exc()

    result["time_sec"] = round(time.time() - start_time, 1)
    print(f"  Time: {result['time_sec']}s")
    print(f"  Status: {result['status']}")

    return result


def postprocess_case(case_dir: str, airfoil_name: str, condition: dict, cfg: dict) -> dict:
    """Extract Cp and generate plots."""
    import re as regex

    case_path = Path(case_dir)
    out_dir = Path(cfg["output"]["save_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write sampleDict
    sample_dict = case_path / "system" / "sampleDict"
    sample_dict.write_text("""\
FoamFile { version 2.0; format ascii; class dictionary; object sampleDict; }
type            surfaces;
libs            ("libsampling.so");
writeControl    writeTime;
interpolationScheme cellPoint;
surfaceFormat   raw;
fields          ( p U );
surfaces
(
    airfoilPatch
    {
        type            patch;
        patches         ( airfoil );
        interpolate     true;
    }
);
""")

    # Run postProcess
    subprocess.run(
        "source /home/air/OpenFOAM/OpenFOAM-8/etc/bashrc 2>/dev/null; postProcess -func sampleDict -latestTime",
        shell=True, executable="/bin/bash", cwd=case_dir,
        capture_output=True, text=True
    )

    # Find latest time directory
    time_dirs = [d for d in case_path.iterdir() if d.is_dir() and d.name.replace('.', '').isdigit()]
    if not time_dirs:
        raise RuntimeError("No time directories found")
    latest_time = max(time_dirs, key=lambda d: float(d.name)).name

    # Load Cp data
    raw_file = case_path / "postProcessing" / "sampleDict" / latest_time / "p_airfoilPatch.raw"
    if not raw_file.exists():
        raise RuntimeError(f"Sample output not found: {raw_file}")

    raw = np.loadtxt(raw_file)
    x_cfd, y_cfd, z_cfd, p_cfd = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]

    # Filter z=0 plane
    mask = np.abs(z_cfd) < 0.01
    x_cfd, y_cfd, p_cfd = x_cfd[mask], y_cfd[mask], p_cfd[mask]

    # Compute Cp
    U_inf = condition["re"] * 1e-5  # nu=1e-5
    q_inf = 0.5 * U_inf ** 2
    cp_cfd = p_cfd / q_inf

    # Save CSV
    np.savetxt(
        out_dir / "cp_data.csv",
        np.column_stack([x_cfd, y_cfd, cp_cfd]),
        header="x,y,cp", delimiter=",", comments=""
    )

    # Plot Cp distribution
    upper = y_cfd > 0.001
    lower = y_cfd < -0.001

    fig1, ax1 = plt.subplots(figsize=(10, 6))
    if np.any(upper):
        idx_up = np.argsort(x_cfd[upper])
        ax1.plot(x_cfd[upper][idx_up], cp_cfd[upper][idx_up], 'b-o', markersize=2, label='Upper')
    if np.any(lower):
        idx_lo = np.argsort(x_cfd[lower])
        ax1.plot(x_cfd[lower][idx_lo], cp_cfd[lower][idx_lo], 'r-s', markersize=2, label='Lower')
    ax1.set_xlabel('x/c')
    ax1.set_ylabel('Cp')
    ax1.set_title(f'{airfoil_name.upper()} — Cp (AoA={condition["aoa_deg"]}°, Re={condition["re"]:.0e})')
    ax1.invert_yaxis()
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    fig1.savefig(out_dir / "cp_distribution.png", dpi=120, bbox_inches='tight')
    plt.close(fig1)

    # Try to generate pressure field plot
    try:
        generate_pressure_field(case_path, latest_time, airfoil_name, q_inf, out_dir)
    except Exception as e:
        print(f"    Warning: Could not generate pressure field: {e}")

    return {
        "cp_min": float(cp_cfd.min()),
        "cp_max": float(cp_cfd.max()),
        "n_points": len(cp_cfd),
    }


def generate_pressure_field(case_path: Path, latest_time: str, airfoil_name: str, q_inf: float, out_dir: Path):
    """Generate pressure field contour plot."""
    import re as regex

    # Run writeCellCentres
    subprocess.run(
        "source /home/air/OpenFOAM/OpenFOAM-8/etc/bashrc 2>/dev/null; postProcess -func writeCellCentres -latestTime",
        shell=True, executable="/bin/bash", cwd=str(case_path),
        capture_output=True, text=True
    )

    # Read pressure field
    p_file = case_path / latest_time / "p"
    p_text = p_file.read_text()
    m = regex.search(r'internalField\s+nonuniform\s+List<scalar>\s*\n\s*(\d+)\s*\n\s*\(', p_text)
    if not m:
        return

    start = m.end()
    end = p_text.index(')', start)
    p_internal = np.array([float(v) for v in p_text[start:end].strip().split('\n')])

    # Read cell centres
    cc_file = case_path / latest_time / "C"
    cc_text = cc_file.read_text()
    m2 = regex.search(r'internalField\s+nonuniform\s+List<vector>\s*\n\s*(\d+)\s*\n\s*\(', cc_text)
    if not m2:
        return

    start2 = m2.end()
    end2 = cc_text.index('\n)', start2)
    cc_lines = cc_text[start2:end2].strip().split('\n')
    cx = np.array([float(line.strip().strip('()').split()[0]) for line in cc_lines])
    cy = np.array([float(line.strip().strip('()').split()[1]) for line in cc_lines])

    cp_field = p_internal / q_inf

    fig2, ax2 = plt.subplots(figsize=(12, 5))
    sc = ax2.tricontourf(cx, cy, cp_field, levels=60, cmap='RdBu_r', vmin=-2, vmax=1)
    plt.colorbar(sc, ax=ax2, label='Cp')

    af = load_airfoil(airfoil_name).interpolate(200)
    ax2.fill(af.x, af.y, 'k')
    ax2.set_xlim(-0.3, 1.5)
    ax2.set_ylim(-0.5, 0.5)
    ax2.set_aspect('equal')
    ax2.set_xlabel('x/c')
    ax2.set_ylabel('y/c')
    ax2.set_title(f'{airfoil_name.upper()} — Pressure Field')
    fig2.savefig(out_dir / "pressure_field.png", dpi=120, bbox_inches='tight')
    plt.close(fig2)


def save_summary(results: list[dict], condition: dict, output_path: Path):
    """Save batch summary to JSON."""
    completed = sum(1 for r in results if r["status"] == "completed")
    failed = sum(1 for r in results if r["status"] == "failed")
    timedout = sum(1 for r in results if r["status"] == "timeout")

    # Group results by airfoil
    by_airfoil = {}
    for r in results:
        af = r["airfoil"]
        if af not in by_airfoil:
            by_airfoil[af] = []
        by_airfoil[af].append(r)

    summary = {
        "timestamp": datetime.now().isoformat(),
        "condition": condition,
        "results": results,
        "by_airfoil": by_airfoil,
        "summary": {
            "total": len(results),
            "completed": completed,
            "failed": failed,
            "timeout": timedout,
            "airfoils": list(by_airfoil.keys()),
        }
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary saved to: {output_path}")


def list_available_results() -> dict:
    """List all available CFD simulation results organized by airfoil."""
    results = {}

    if not CFD_RESULTS_DIR.exists():
        return results

    for airfoil_dir in sorted(CFD_RESULTS_DIR.iterdir()):
        if not airfoil_dir.is_dir():
            continue
        if airfoil_dir.name.startswith('_'):
            continue

        airfoil_name = airfoil_dir.name
        results[airfoil_name] = []

        for condition_dir in sorted(airfoil_dir.iterdir()):
            if not condition_dir.is_dir():
                continue

            cp_file = condition_dir / "cp_data.csv"
            if cp_file.exists():
                try:
                    import numpy as np
                    data = np.loadtxt(cp_file, delimiter=",", skiprows=1)
                    cp = data[:, 2]
                    results[airfoil_name].append({
                        "condition_id": condition_dir.name,
                        "cp_min": float(cp.min()),
                        "cp_max": float(cp.max()),
                        "n_points": len(cp),
                    })
                except Exception:
                    results[airfoil_name].append({
                        "condition_id": condition_dir.name,
                        "cp_min": None,
                        "cp_max": None,
                        "n_points": None,
                    })

    return results


def _worker(airfoil_name: str, condition: dict, result_queue: multiprocessing.Queue):
    """Worker function that runs in a separate process."""
    try:
        result = run_single_simulation(airfoil_name, condition, dry_run=False)
        result_queue.put(result)
    except Exception as e:
        result_queue.put({
            "airfoil": airfoil_name,
            "condition_id": make_condition_id(condition),
            "status": "failed",
            "message": str(e),
        })


def run_with_timeout(airfoil_name: str, condition: dict, timeout: int) -> dict:
    """Run simulation with timeout using multiprocessing.

    Uses process group to ensure all child processes (gmsh, OpenFOAM) are killed on timeout.
    """
    result_queue = multiprocessing.Queue()
    proc = multiprocessing.Process(
        target=_worker,
        args=(airfoil_name, condition, result_queue)
    )
    proc.start()
    proc.join(timeout=timeout)

    if proc.is_alive():
        print(f"\n  TIMEOUT: {airfoil_name} exceeded {timeout}s limit, killing process...")
        # Terminate the process and all its children
        proc.terminate()
        proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)

        # Also kill any orphaned gmsh/OpenFOAM processes for this airfoil
        try:
            subprocess.run(
                f"pkill -f 'gmsh.*{airfoil_name}|simpleFoam.*{airfoil_name}' 2>/dev/null || true",
                shell=True, timeout=5
            )
        except Exception:
            pass

        return {
            "airfoil": airfoil_name,
            "condition_id": make_condition_id(condition),
            "condition": {
                "aoa_deg": condition["aoa_deg"],
                "re": condition["re"],
                "ma": condition["ma"],
            },
            "status": "timeout",
            "message": f"Exceeded {timeout}s timeout",
            "cp_min": None,
            "cp_max": None,
            "n_points": None,
            "time_sec": timeout,
        }

    # Get result from queue
    if not result_queue.empty():
        return result_queue.get()
    else:
        return {
            "airfoil": airfoil_name,
            "condition_id": make_condition_id(condition),
            "status": "failed",
            "message": "No result returned from worker",
        }


def main():
    parser = argparse.ArgumentParser(description="Batch CFD simulation for airfoils")
    parser.add_argument("--airfoils", type=str, help="Comma-separated list of airfoil names")
    parser.add_argument("--aoa", type=float, default=DEFAULT_CONDITION["aoa_deg"], help="Angle of attack (deg)")
    parser.add_argument("--re", type=float, default=DEFAULT_CONDITION["re"], help="Reynolds number")
    parser.add_argument("--timeout", type=int, default=900, help="Timeout per case in seconds (default: 900 = 15min)")
    parser.add_argument("--dry-run", action="store_true", help="Preview without running simulations")
    parser.add_argument("--output", type=str, default="results/batch_summary.json", help="Summary output path")
    args = parser.parse_args()

    # Get airfoils to process
    if args.airfoils:
        airfoils = [a.strip() for a in args.airfoils.split(",") if a.strip()]
    else:
        airfoils = get_available_airfoils()

    # Build condition
    condition = DEFAULT_CONDITION.copy()
    condition["aoa_deg"] = args.aoa
    condition["re"] = args.re

    print("=" * 60)
    print("BATCH CFD SIMULATION")
    print("=" * 60)
    print(f"Airfoils: {len(airfoils)} ({', '.join(airfoils)})")
    print(f"Condition: AoA={condition['aoa_deg']}°, Re={condition['re']:.2e}, Ma={condition['ma']}")
    print(f"Solver: {condition['solver']}")
    print(f"Timeout: {args.timeout}s ({args.timeout//60} min) per case")
    print(f"Dry run: {args.dry_run}")
    print("=" * 60)

    # Run simulations
    results = []
    total_start = time.time()

    for i, airfoil_name in enumerate(airfoils):
        print(f"\n[{i+1}/{len(airfoils)}] {airfoil_name}")
        if args.dry_run:
            result = run_single_simulation(airfoil_name, condition, dry_run=True)
        else:
            result = run_with_timeout(airfoil_name, condition, args.timeout)
        results.append(result)

    total_time = round(time.time() - total_start, 1)

    # Save summary
    save_summary(results, condition, Path(args.output))

    # Print final summary
    completed = sum(1 for r in results if r["status"] == "completed")
    failed = sum(1 for r in results if r["status"] == "failed")
    timedout = sum(1 for r in results if r["status"] == "timeout")

    print("\n" + "=" * 60)
    print("BATCH SIMULATION COMPLETE")
    print("=" * 60)
    print(f"Total: {len(results)}, Completed: {completed}, Failed: {failed}, Timeout: {timedout}")
    print(f"Total time: {total_time}s ({total_time/60:.1f} min)")

    if failed > 0:
        print("\nFailed airfoils:")
        for r in results:
            if r["status"] == "failed":
                print(f"  - {r['airfoil']}: {r['message']}")

    if timedout > 0:
        print("\nTimeout airfoils:")
        for r in results:
            if r["status"] == "timeout":
                print(f"  - {r['airfoil']}: {r['message']}")


if __name__ == "__main__":
    main()
