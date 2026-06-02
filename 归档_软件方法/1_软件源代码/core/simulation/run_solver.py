from __future__ import annotations

import subprocess
from pathlib import Path


def run_solver(cfg: dict, case_dir: str) -> None:
    """Run OpenFOAM solver (and optional Allrun) for a case."""
    case_path = Path(case_dir)
    solver = cfg["case"]["solver"]

    allrun = cfg["simulation"].get("use_allrun", True)
    if allrun and (case_path / "Allrun").exists():
        subprocess.run(["/bin/sh", "-c", "./Allrun"], cwd=case_path, check=True)
        return

    # Fallback: run the solver directly if Allrun is missing
    subprocess.run([solver], cwd=case_path, check=True)
