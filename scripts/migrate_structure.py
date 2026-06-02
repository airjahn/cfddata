#!/usr/bin/env python3
"""Migrate existing cases to new hierarchical directory structure.

Old structure:
    runs/batch_{airfoil}/
    results/batch_{airfoil}/
    results/web_{id}/
    results/da_{id}/
    results/pred_{id}/

New structure:
    runs/{airfoil}/{condition_id}/
    results/cfd/{airfoil}/{condition_id}/
    results/pred/{airfoil}/{condition_id}_{model}/
    results/da/{airfoil}/{condition_id}_{algorithm}/
"""
from pathlib import Path
import shutil
import json

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
RESULTS_DIR = REPO_ROOT / "results"

# Default condition used in batch simulations
DEFAULT_CONDITION_ID = "aoa3.86_re3.0e6_ma0.5"


def migrate_runs():
    """Migrate runs/batch_* to runs/{airfoil}/{condition}/"""
    print("\n=== Migrating runs/ ===")

    for old_dir in sorted(RUNS_DIR.iterdir()):
        if not old_dir.is_dir():
            continue

        name = old_dir.name

        # Handle batch_* directories
        if name.startswith("batch_"):
            airfoil = name.replace("batch_", "")
            new_dir = RUNS_DIR / airfoil / DEFAULT_CONDITION_ID

            if new_dir.exists():
                print(f"  SKIP: {name} -> {airfoil}/{DEFAULT_CONDITION_ID} (already exists)")
                continue

            new_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old_dir), str(new_dir))
            print(f"  MOVE: {name} -> {airfoil}/{DEFAULT_CONDITION_ID}")

        # Handle web_* directories (old web simulations)
        elif name.startswith("web_"):
            # Try to identify airfoil from case files
            airfoil = identify_airfoil_from_case(old_dir)
            if airfoil:
                condition_id = f"web_{name.split('_')[1][:8]}"
                new_dir = RUNS_DIR / airfoil / condition_id

                if new_dir.exists():
                    print(f"  SKIP: {name} -> {airfoil}/{condition_id} (already exists)")
                    continue

                new_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(old_dir), str(new_dir))
                print(f"  MOVE: {name} -> {airfoil}/{condition_id}")
            else:
                print(f"  SKIP: {name} (cannot identify airfoil)")

        # Handle case001 (old test case)
        elif name == "case001":
            # Move to _archive
            archive_dir = RUNS_DIR / "_archive" / name
            archive_dir.parent.mkdir(parents=True, exist_ok=True)
            if not archive_dir.exists():
                shutil.move(str(old_dir), str(archive_dir))
                print(f"  ARCHIVE: {name} -> _archive/{name}")
            else:
                print(f"  SKIP: {name} (already archived)")


def migrate_results():
    """Migrate results/ to new structure with cfd/, pred/, da/ subdirs"""
    print("\n=== Migrating results/ ===")

    # Create new directories
    cfd_dir = RESULTS_DIR / "cfd"
    pred_dir = RESULTS_DIR / "pred"
    da_dir = RESULTS_DIR / "da"
    archive_dir = RESULTS_DIR / "_archive"

    cfd_dir.mkdir(exist_ok=True)
    pred_dir.mkdir(exist_ok=True)
    da_dir.mkdir(exist_ok=True)
    archive_dir.mkdir(exist_ok=True)

    for old_dir in sorted(RESULTS_DIR.iterdir()):
        if not old_dir.is_dir():
            continue

        name = old_dir.name

        # Skip already migrated or new structure dirs
        if name in ("cfd", "pred", "da", "_archive"):
            continue

        # Handle batch_* (CFD results)
        if name.startswith("batch_"):
            airfoil = name.replace("batch_", "")
            new_dir = cfd_dir / airfoil / DEFAULT_CONDITION_ID

            if new_dir.exists():
                print(f"  SKIP: {name} -> cfd/{airfoil}/{DEFAULT_CONDITION_ID} (already exists)")
                continue

            new_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old_dir), str(new_dir))
            print(f"  MOVE: {name} -> cfd/{airfoil}/{DEFAULT_CONDITION_ID}")

        # Handle existing hierarchical structure (already migrated airfoils)
        elif (old_dir / next(old_dir.iterdir(), Path("dummy"))).is_dir() if any(old_dir.iterdir()) else False:
            # This looks like an airfoil dir with condition subdirs
            airfoil = name
            for cond_dir in old_dir.iterdir():
                if cond_dir.is_dir():
                    new_dir = cfd_dir / airfoil / cond_dir.name
                    if new_dir.exists():
                        print(f"  SKIP: {airfoil}/{cond_dir.name} (already exists)")
                        continue
                    new_dir.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(cond_dir), str(new_dir))
                    print(f"  MOVE: {airfoil}/{cond_dir.name} -> cfd/{airfoil}/{cond_dir.name}")
            # Remove empty parent
            if not any(old_dir.iterdir()):
                old_dir.rmdir()
                print(f"  REMOVE: empty dir {airfoil}/")

        # Handle pred_* (prediction results)
        elif name.startswith("pred_"):
            job_id = name.split("_")[1][:8]
            # Try to identify airfoil from files
            airfoil = identify_airfoil_from_results(old_dir)
            if airfoil:
                new_name = f"unknown_pred_{job_id}"
                new_dir = pred_dir / airfoil / new_name
                new_dir.parent.mkdir(parents=True, exist_ok=True)
                if not new_dir.exists():
                    shutil.move(str(old_dir), str(new_dir))
                    print(f"  MOVE: {name} -> pred/{airfoil}/{new_name}")
                else:
                    print(f"  SKIP: {name} (already exists)")
            else:
                # Archive unknown
                new_dir = archive_dir / name
                if not new_dir.exists():
                    shutil.move(str(old_dir), str(new_dir))
                    print(f"  ARCHIVE: {name}")

        # Handle da_* (data assimilation results)
        elif name.startswith("da_"):
            job_id = name.split("_")[1][:8]
            airfoil = identify_airfoil_from_results(old_dir)
            if airfoil:
                new_name = f"unknown_da_{job_id}"
                new_dir = da_dir / airfoil / new_name
                new_dir.parent.mkdir(parents=True, exist_ok=True)
                if not new_dir.exists():
                    shutil.move(str(old_dir), str(new_dir))
                    print(f"  MOVE: {name} -> da/{airfoil}/{new_name}")
                else:
                    print(f"  SKIP: {name} (already exists)")
            else:
                new_dir = archive_dir / name
                if not new_dir.exists():
                    shutil.move(str(old_dir), str(new_dir))
                    print(f"  ARCHIVE: {name}")

        # Handle web_* (old web simulations - treat as CFD)
        elif name.startswith("web_"):
            job_id = name.split("_")[1][:8]
            airfoil = identify_airfoil_from_results(old_dir)
            if airfoil:
                new_name = f"web_{job_id}"
                new_dir = cfd_dir / airfoil / new_name
                new_dir.parent.mkdir(parents=True, exist_ok=True)
                if not new_dir.exists():
                    shutil.move(str(old_dir), str(new_dir))
                    print(f"  MOVE: {name} -> cfd/{airfoil}/{new_name}")
                else:
                    print(f"  SKIP: {name} (already exists)")
            else:
                new_dir = archive_dir / name
                if not new_dir.exists():
                    shutil.move(str(old_dir), str(new_dir))
                    print(f"  ARCHIVE: {name}")

        # Handle case001 (old test)
        elif name == "case001":
            new_dir = archive_dir / name
            if not new_dir.exists():
                shutil.move(str(old_dir), str(new_dir))
                print(f"  ARCHIVE: {name}")


def identify_airfoil_from_case(case_dir: Path) -> str | None:
    """Try to identify airfoil name from OpenFOAM case files."""
    # Check constant/polyMesh or other indicators
    # For now, return None - these will be archived
    return None


def identify_airfoil_from_results(results_dir: Path) -> str | None:
    """Try to identify airfoil from result files or plots."""
    # Check PNG files for airfoil name in title
    for png in results_dir.glob("*.png"):
        # Could parse image title, but for simplicity just check filename patterns
        pass

    # Check CSV header or data patterns
    cp_file = results_dir / "cp_data.csv"
    if cp_file.exists():
        # For now, we can't easily determine - return None
        pass

    return None


def print_final_structure():
    """Print the final directory structure."""
    print("\n=== Final Structure ===")

    print("\nruns/")
    for airfoil_dir in sorted(RUNS_DIR.iterdir()):
        if airfoil_dir.is_dir() and not airfoil_dir.name.startswith("_"):
            print(f"  {airfoil_dir.name}/")
            for cond_dir in sorted(airfoil_dir.iterdir()):
                if cond_dir.is_dir():
                    print(f"    {cond_dir.name}/")

    print("\nresults/")
    for type_dir in ["cfd", "pred", "da"]:
        type_path = RESULTS_DIR / type_dir
        if type_path.exists():
            print(f"  {type_dir}/")
            for airfoil_dir in sorted(type_path.iterdir()):
                if airfoil_dir.is_dir():
                    print(f"    {airfoil_dir.name}/")
                    for cond_dir in sorted(airfoil_dir.iterdir()):
                        if cond_dir.is_dir():
                            print(f"      {cond_dir.name}/")


def main():
    print("=" * 60)
    print("DIRECTORY STRUCTURE MIGRATION")
    print("=" * 60)

    migrate_runs()
    migrate_results()
    print_final_structure()

    print("\n" + "=" * 60)
    print("MIGRATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
