# Repository Guidelines

## Project Overview
This repository targets airfoil pressure-field reconstruction via data assimilation. The core runs in WSL/Linux (OpenFOAM + Python), with optional Web/CLI UI. Outputs include Cp curves and surface pressure maps.

## Project Structure & Module Organization
- `core/` houses domain logic:
  - `geometry/`: UIUC airfoil loading and normalization.
  - `simulation/`: OpenFOAM case generation, solver execution, Cp extraction.
  - `obs/`: public/real pressure data loading and alignment.
  - `assimilation/`: 3DVAR, EnKF, and physics‑constrained ML methods.
  - `visualization/`: Cp curves and pressure-map plotting.
- `pipeline/` provides the end‑to‑end runner (`run_pipeline.py`).
- `runs/` is the working directory where case templates are copied and executed.
- `data/` stores airfoil inputs and observation datasets.
- `results/` stores run outputs (CSV/NPY/plots).
- `webapp/` (optional) contains FastAPI backend + minimal UI.

## Build, Test, and Development Commands
- Run pipeline (WSL):
  - `python pipeline/run_pipeline.py --config configs/case001.yaml` (runs `./Allrun` if present)
  - Long solver runs are expected; the command returns when the OpenFOAM case finishes.
- Start web API (WSL):
  - `python -m uvicorn webapp.backend.app:app --host 0.0.0.0 --port 8000 --reload`
- OpenFOAM case entrypoints (example):
  - `testcase/<case>/Allrun`, `testcase/<case>/Allclean`

## Coding Style & Naming Conventions
- Python: 4‑space indentation; prefer small, composable functions.
- Keep OpenFOAM directory naming (`0/`, `constant/`, `system/`).
- Output files follow `surface_cp.csv`, `assim_cp.csv`, `metadata.json`.

## Data & Output Formats
- CSV columns: `x,y,s,cp` (surface coordinate and Cp).
- NPY: dict with `x`, `y`, `s`, `cp` arrays.
- `metadata.json` records airfoil, solver, AoA, Re, Ma, time, and obs source.

## Testing Guidelines
- No unit test suite yet; validation is case‑based:
  - Ensure `checkMesh` passes for each case.
  - Compare Cp curves against public wind‑tunnel data when available.

## Commit & Pull Request Guidelines
- No Git history in this checkout. When adding VCS, use concise, descriptive commits (e.g., `assim: add enkf baseline`).
- PRs should include: affected airfoils/cases, solver settings, and before/after plots.

## Environment & Dependencies
- Requires OpenFOAM in WSL/Linux (`WM_PROJECT_DIR` set).
- Python deps: `numpy`, `matplotlib`, `fluidfoam`, `fastapi`, `uvicorn`.

## Agent-Specific Notes
- Prefer CSV/NPY as the canonical interface; `fluidfoam` direct reads are optional for visualization.
- Default solver is `simpleFoam`, but config must allow switching to other solvers.
