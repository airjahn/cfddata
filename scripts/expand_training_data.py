#!/usr/bin/env python3
"""
Expand CFD training data with multiple AoA conditions.

Runs CFD simulations for multiple angles of attack to create
a richer training dataset for the neural network surrogate.

Usage:
    python scripts/expand_training_data.py --dry-run       # Preview
    python scripts/expand_training_data.py --airfoils 10   # First 10 airfoils
    python scripts/expand_training_data.py                 # All airfoils
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# AoA conditions to simulate (in addition to existing 3.86°)
AOA_CONDITIONS = [-2.0, 0.0, 2.0, 4.0, 6.0, 8.0]

# Fixed Re and Ma for now
RE = 3_000_000
MA = 0.5

# Timeout per simulation (seconds)
TIMEOUT = 300


def get_existing_conditions(airfoil: str) -> set:
    """Get list of already simulated conditions for an airfoil."""
    results_dir = REPO_ROOT / "results" / "cfd" / airfoil
    if not results_dir.exists():
        return set()

    conditions = set()
    for cond_dir in results_dir.iterdir():
        if cond_dir.is_dir() and (cond_dir / "cp_data.csv").exists():
            # Parse AoA from condition_id like "aoa3.86_re3.0e6_ma0.5"
            parts = cond_dir.name.split("_")
            if parts[0].startswith("aoa"):
                try:
                    aoa = float(parts[0].replace("aoa", ""))
                    conditions.add(aoa)
                except ValueError:
                    pass
    return conditions


def get_airfoils_with_cfd() -> list:
    """Get list of airfoils that have at least one CFD result."""
    cfd_dir = REPO_ROOT / "results" / "cfd"
    if not cfd_dir.exists():
        return []

    airfoils = []
    for airfoil_dir in sorted(cfd_dir.iterdir()):
        if airfoil_dir.is_dir() and not airfoil_dir.name.startswith(('_', '.')):
            # Check if it has any cp_data.csv
            if list(airfoil_dir.glob("*/cp_data.csv")):
                airfoils.append(airfoil_dir.name)
    return airfoils


def run_simulation(airfoil: str, aoa: float, dry_run: bool = False) -> dict:
    """Run a single CFD simulation."""
    cmd = [
        "python3", "scripts/batch_simulate.py",
        "--airfoils", airfoil,
        "--aoa", str(aoa),
        "--re", str(RE),
        "--timeout", str(TIMEOUT),
    ]

    if dry_run:
        print(f"  [DRY-RUN] Would run: {' '.join(cmd)}")
        return {"status": "skipped", "message": "dry-run"}

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=TIMEOUT + 60,  # Extra buffer
            cwd=REPO_ROOT
        )

        if result.returncode == 0:
            return {"status": "success", "message": "completed"}
        else:
            return {"status": "failed", "message": result.stderr[:200]}

    except subprocess.TimeoutExpired:
        return {"status": "timeout", "message": f"exceeded {TIMEOUT}s"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def main():
    parser = argparse.ArgumentParser(description="Expand CFD training data")
    parser.add_argument("--airfoils", type=int, default=0,
                        help="Number of airfoils to process (0=all)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview without running")
    parser.add_argument("--aoa-list", type=str, default=None,
                        help="Custom AoA list, e.g. '-2,0,4,8'")
    args = parser.parse_args()

    # Get AoA conditions
    if args.aoa_list:
        aoa_conditions = [float(x) for x in args.aoa_list.split(",")]
    else:
        aoa_conditions = AOA_CONDITIONS

    # Get airfoils
    all_airfoils = get_airfoils_with_cfd()
    if args.airfoils > 0:
        airfoils = all_airfoils[:args.airfoils]
    else:
        airfoils = all_airfoils

    print("=" * 60)
    print("CFD Training Data Expansion")
    print("=" * 60)
    print(f"Airfoils: {len(airfoils)}")
    print(f"AoA conditions: {aoa_conditions}")
    print(f"Re = {RE:.0e}, Ma = {MA}")
    print(f"Timeout: {TIMEOUT}s per case")
    print("=" * 60)

    # Count work to do
    total_new = 0
    work_plan = []

    for airfoil in airfoils:
        existing = get_existing_conditions(airfoil)
        new_conditions = [aoa for aoa in aoa_conditions if aoa not in existing]

        if new_conditions:
            work_plan.append((airfoil, new_conditions))
            total_new += len(new_conditions)

    print(f"\nNew simulations needed: {total_new}")
    print(f"Estimated time: {total_new * 3:.0f} - {total_new * 5:.0f} minutes")
    print()

    if args.dry_run:
        print("[DRY-RUN MODE]")
        for airfoil, conditions in work_plan[:10]:  # Show first 10
            print(f"  {airfoil}: AoA = {conditions}")
        if len(work_plan) > 10:
            print(f"  ... and {len(work_plan) - 10} more airfoils")
        return 0

    # Run simulations
    start_time = time.time()
    completed = 0
    failed = 0

    for i, (airfoil, conditions) in enumerate(work_plan):
        print(f"\n[{i+1}/{len(work_plan)}] {airfoil}")

        for aoa in conditions:
            print(f"  AoA = {aoa}°...", end=" ", flush=True)
            result = run_simulation(airfoil, aoa, dry_run=False)

            if result["status"] == "success":
                print("OK")
                completed += 1
            else:
                print(f"FAILED ({result['status']})")
                failed += 1

    # Summary
    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Completed: {completed}")
    print(f"Failed: {failed}")
    print(f"Time: {elapsed/60:.1f} minutes")
    print(f"Avg per case: {elapsed/(completed+failed):.1f}s" if (completed+failed) > 0 else "")

    # Count total training data now
    total_data = 0
    for airfoil in airfoils:
        cfd_dir = REPO_ROOT / "results" / "cfd" / airfoil
        if cfd_dir.exists():
            total_data += len(list(cfd_dir.glob("*/cp_data.csv")))

    print(f"\nTotal training samples: {total_data}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
