"""FastAPI backend for CFD simulation web interface."""
from __future__ import annotations

import sys
import uuid
import traceback
from pathlib import Path
from typing import Dict, Any, Optional

from fastapi import FastAPI, BackgroundTasks, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Add project root to path for imports
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from core.geometry import load_airfoil, validate
from core.simulation.build_case import build_case
from core.simulation.run_solver import run_solver
from core.assimilation import (
    run_3dvar, run_enkf, run_etkf, run_letkf,
    generate_synthetic_obs, ObservationStrategy,
    evaluate_analysis, evaluate_at_observations,
    compute_rmse, compute_correlation,
)
from core.obs import ObservationStorage, ObservationData, ObservationMetadata, validate_observation

app = FastAPI(title="CFD Airfoil Simulation")

# ---------------------------------------------------------------------------
# In-memory job store
# ---------------------------------------------------------------------------
jobs: Dict[str, Dict[str, Any]] = {}

# Paths
DATA_DIR = REPO_ROOT / "data" / "airfoils"
RUNS_DIR = REPO_ROOT / "runs"
RESULTS_DIR = REPO_ROOT / "results"

# Sub-directories for different result types
CFD_RESULTS_DIR = RESULTS_DIR / "cfd"
PRED_RESULTS_DIR = RESULTS_DIR / "pred"
DA_RESULTS_DIR = RESULTS_DIR / "da"
OBS_DIR = REPO_ROOT / "data" / "observations"
obs_storage = ObservationStorage(OBS_DIR)

# ---------------------------------------------------------------------------
# Static files & index
# ---------------------------------------------------------------------------
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# API: List airfoils
# ---------------------------------------------------------------------------
@app.get("/api/airfoils")
def list_airfoils() -> JSONResponse:
    """Return list of available airfoil names."""
    airfoils = []
    for f in sorted(DATA_DIR.glob("*.dat")):
        name = f.stem
        try:
            af = load_airfoil(f)
            airfoils.append({
                "name": name,
                "display": af.name,
                "points": af.n_points,
            })
        except Exception:
            pass
    return JSONResponse({"airfoils": airfoils})


# ---------------------------------------------------------------------------
# API: Submit simulation
# ---------------------------------------------------------------------------
class SimulationRequest(BaseModel):
    airfoil: str
    aoa_deg: float = 4.0
    re: float = 3_000_000
    ma: float = 0.15


def make_condition_id(aoa_deg: float, re: float, ma: float) -> str:
    """Generate a condition ID from parameters."""
    if re >= 1e6:
        re_str = f"{re/1e6:.1f}e6"
    elif re >= 1e3:
        re_str = f"{re/1e3:.0f}e3"
    else:
        re_str = f"{re:.0f}"
    return f"aoa{aoa_deg}_re{re_str}_ma{ma}"


def _run_simulation(job_id: str, params: SimulationRequest) -> None:
    """Background task: run CFD simulation and generate plots."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import subprocess
    import re as regex

    jobs[job_id]["status"] = "building"
    jobs[job_id]["message"] = "Generating mesh and case files..."

    try:
        # Build config with new hierarchical structure
        condition_id = make_condition_id(params.aoa_deg, params.re, params.ma)
        airfoil_runs_dir = RUNS_DIR / params.airfoil
        airfoil_results_dir = CFD_RESULTS_DIR / params.airfoil
        airfoil_runs_dir.mkdir(parents=True, exist_ok=True)
        airfoil_results_dir.mkdir(parents=True, exist_ok=True)

        cfg = {
            "case": {
                "case_id": condition_id,
                "airfoil": params.airfoil,
                "aoa_deg": params.aoa_deg,
                "re": params.re,
                "ma": params.ma,
                "solver": "simpleFoam",
            },
            "simulation": {"run_root": str(airfoil_runs_dir)},
            "output": {"save_dir": str(airfoil_results_dir / condition_id)},
        }

        # Store for results - format: airfoil/condition_id
        case_id = f"{params.airfoil}/{condition_id}"

        # Build case
        case_dir = build_case(cfg)
        jobs[job_id]["case_dir"] = case_dir
        jobs[job_id]["status"] = "running"
        jobs[job_id]["message"] = "Running simpleFoam solver..."

        # Run solver
        run_solver(cfg, case_dir)

        jobs[job_id]["status"] = "postprocessing"
        jobs[job_id]["message"] = "Extracting results..."

        # Post-process: sample Cp
        case_path = Path(case_dir)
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
        subprocess.run(
            "source /home/air/OpenFOAM/OpenFOAM-8/etc/bashrc 2>/dev/null; postProcess -func sampleDict -latestTime",
            shell=True, executable="/bin/bash", cwd=case_dir,
            capture_output=True, text=True
        )

        # Find latest time directory
        time_dirs = [d for d in case_path.iterdir() if d.is_dir() and d.name.isdigit()]
        if not time_dirs:
            raise RuntimeError("No time directories found")
        latest_time = max(time_dirs, key=lambda d: int(d.name)).name

        # Load Cp data
        raw_file = case_path / "postProcessing" / "sampleDict" / latest_time / "p_airfoilPatch.raw"
        if not raw_file.exists():
            raise RuntimeError(f"Sample output not found: {raw_file}")

        raw = np.loadtxt(raw_file)
        x_cfd, y_cfd, z_cfd, p_cfd = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]

        # Filter z=0 plane
        mask = z_cfd < 0.005
        x_cfd, y_cfd, p_cfd = x_cfd[mask], y_cfd[mask], p_cfd[mask]

        # Compute Cp
        U_inf = params.re * 1e-5  # nu=1e-5
        q_inf = 0.5 * U_inf ** 2
        cp_cfd = p_cfd / q_inf

        # Separate upper/lower
        upper = y_cfd > 0.005
        lower = y_cfd < -0.001

        # Create output directory
        out_dir = RESULTS_DIR / case_id
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save CSV
        np.savetxt(
            out_dir / "cp_data.csv",
            np.column_stack([x_cfd, y_cfd, cp_cfd]),
            header="x,y,cp", delimiter=",", comments=""
        )

        # Plot 1: Cp distribution
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        idx_up = np.argsort(x_cfd[upper])
        idx_lo = np.argsort(x_cfd[lower])
        ax1.plot(x_cfd[upper][idx_up], cp_cfd[upper][idx_up], 'b-o', markersize=2, label='Upper')
        ax1.plot(x_cfd[lower][idx_lo], cp_cfd[lower][idx_lo], 'r-s', markersize=2, label='Lower')
        ax1.set_xlabel('x/c')
        ax1.set_ylabel('Cp')
        ax1.set_title(f'{params.airfoil.upper()} — Cp (AoA={params.aoa_deg}°, Re={params.re:.0e})')
        ax1.invert_yaxis()
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        fig1.savefig(out_dir / "cp_distribution.png", dpi=120, bbox_inches='tight')
        plt.close(fig1)

        # Plot 2: Pressure field
        # Read internal field
        p_file = case_path / latest_time / "p"
        p_text = p_file.read_text()
        m = regex.search(r'internalField\s+nonuniform\s+List<scalar>\s*\n\s*(\d+)\s*\n\s*\(', p_text)
        if m:
            start = m.end()
            end = p_text.index(')', start)
            p_internal = np.array([float(v) for v in p_text[start:end].strip().split('\n')])

            # Read cell centres
            subprocess.run(
                "source /home/air/OpenFOAM/OpenFOAM-8/etc/bashrc 2>/dev/null; postProcess -func writeCellCentres -latestTime",
                shell=True, executable="/bin/bash", cwd=case_dir,
                capture_output=True, text=True
            )
            cc_file = case_path / latest_time / "C"
            cc_text = cc_file.read_text()
            m2 = regex.search(r'internalField\s+nonuniform\s+List<vector>\s*\n\s*(\d+)\s*\n\s*\(', cc_text)
            if m2:
                start2 = m2.end()
                end2 = cc_text.index('\n)', start2)
                cc_lines = cc_text[start2:end2].strip().split('\n')
                cx = np.array([float(line.strip().strip('()').split()[0]) for line in cc_lines])
                cy = np.array([float(line.strip().strip('()').split()[1]) for line in cc_lines])

                cp_field = p_internal / q_inf

                fig2, ax2 = plt.subplots(figsize=(12, 5))
                sc = ax2.tricontourf(cx, cy, cp_field, levels=60, cmap='RdBu_r', vmin=-2, vmax=1)
                plt.colorbar(sc, ax=ax2, label='Cp')

                af = load_airfoil(params.airfoil).interpolate(200)
                ax2.fill(af.x, af.y, 'k')
                ax2.set_xlim(-0.3, 1.5)
                ax2.set_ylim(-0.5, 0.5)
                ax2.set_aspect('equal')
                ax2.set_xlabel('x/c')
                ax2.set_ylabel('y/c')
                ax2.set_title(f'{params.airfoil.upper()} — Pressure Field')
                fig2.savefig(out_dir / "pressure_field.png", dpi=120, bbox_inches='tight')
                plt.close(fig2)

        jobs[job_id]["status"] = "completed"
        jobs[job_id]["message"] = "Simulation completed successfully"
        jobs[job_id]["results"] = {
            "case_id": case_id,  # Format: airfoil/condition_id
            "airfoil": params.airfoil,
            "condition_id": condition_id,
            "aoa_deg": params.aoa_deg,
            "re": params.re,
            "ma": params.ma,
            "cp_min": float(cp_cfd.min()),
            "cp_max": float(cp_cfd.max()),
            "n_points": len(cp_cfd),
        }

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["message"] = str(e)
        jobs[job_id]["traceback"] = traceback.format_exc()


@app.post("/api/simulate")
def submit_simulation(params: SimulationRequest, background: BackgroundTasks) -> JSONResponse:
    """Submit a new CFD simulation job."""
    # Validate airfoil exists
    try:
        af = load_airfoil(params.airfoil)
        warnings = validate(af)
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail=f"Airfoil not found: {params.airfoil}")

    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "queued",
        "message": "Job queued",
        "params": params.dict(),
    }
    background.add_task(_run_simulation, job_id, params)
    return JSONResponse({"job_id": job_id, "status": "queued"})


# ---------------------------------------------------------------------------
# API: Job status
# ---------------------------------------------------------------------------
@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> JSONResponse:
    """Get status of a simulation job."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse(job)


# ---------------------------------------------------------------------------
# API: List historical results (supports both old and new structure)
# ---------------------------------------------------------------------------
@app.get("/api/results")
def list_results() -> JSONResponse:
    """Return list of available result cases (flat list for backwards compat)."""
    cases = []
    if RESULTS_DIR.exists():
        for d in sorted(RESULTS_DIR.iterdir(), reverse=True):
            if d.is_dir():
                # Check for result files (support both naming conventions)
                cp_file = d / "cp_data.csv"
                if not cp_file.exists():
                    cp_file = d / "cp_cfd.csv"

                cp_img = d / "cp_distribution.png"
                field_img = d / "pressure_field.png"

                if cp_file.exists() and cp_img.exists():
                    # Try to extract stats from CSV
                    try:
                        import numpy as np
                        data = np.loadtxt(cp_file, delimiter=",", skiprows=1)
                        cp_col = data[:, 2] if data.shape[1] >= 3 else data[:, -1]
                        cases.append({
                            "case_id": d.name,
                            "cp_min": float(cp_col.min()),
                            "cp_max": float(cp_col.max()),
                            "n_points": len(cp_col),
                            "has_field": field_img.exists(),
                        })
                    except Exception:
                        cases.append({
                            "case_id": d.name,
                            "cp_min": None,
                            "cp_max": None,
                            "n_points": None,
                            "has_field": field_img.exists(),
                        })
    return JSONResponse({"cases": cases})


@app.get("/api/simulations")
def list_simulations() -> JSONResponse:
    """Return hierarchical list of CFD simulations organized by airfoil."""
    import numpy as np

    airfoils = {}
    if CFD_RESULTS_DIR.exists():
        for airfoil_dir in sorted(CFD_RESULTS_DIR.iterdir()):
            if not airfoil_dir.is_dir():
                continue
            if airfoil_dir.name.startswith('_'):
                continue

            airfoil_name = airfoil_dir.name
            conditions = []

            for cond_dir in sorted(airfoil_dir.iterdir()):
                if not cond_dir.is_dir():
                    continue

                cp_file = cond_dir / "cp_data.csv"
                if cp_file.exists():
                    try:
                        data = np.loadtxt(cp_file, delimiter=",", skiprows=1)
                        cp = data[:, 2]
                        conditions.append({
                            "condition_id": cond_dir.name,
                            "cp_min": float(cp.min()),
                            "cp_max": float(cp.max()),
                            "n_points": len(cp),
                            "has_field": (cond_dir / "pressure_field.png").exists(),
                        })
                    except Exception:
                        conditions.append({
                            "condition_id": cond_dir.name,
                            "cp_min": None,
                            "cp_max": None,
                            "n_points": None,
                            "has_field": False,
                        })

            if conditions:
                airfoils[airfoil_name] = conditions

    return JSONResponse({"airfoils": airfoils})


@app.get("/api/simulations/{airfoil}")
def list_airfoil_simulations(airfoil: str) -> JSONResponse:
    """Return list of simulation conditions for a specific airfoil."""
    import numpy as np

    airfoil_dir = CFD_RESULTS_DIR / airfoil
    if not airfoil_dir.exists():
        raise HTTPException(status_code=404, detail=f"No simulations found for {airfoil}")

    conditions = []
    for cond_dir in sorted(airfoil_dir.iterdir()):
        if not cond_dir.is_dir():
            continue

        cp_file = cond_dir / "cp_data.csv"
        if cp_file.exists():
            # Parse condition from directory name
            cond_id = cond_dir.name
            aoa_deg, re, ma = None, None, None
            try:
                import re as regex
                m = regex.match(r'aoa([\d.-]+)_re([\d.e]+)_ma([\d.]+)', cond_id)
                if m:
                    aoa_deg = float(m.group(1))
                    re_str = m.group(2)
                    if 'e6' in re_str:
                        re = float(re_str.replace('e6', '')) * 1e6
                    elif 'e3' in re_str:
                        re = float(re_str.replace('e3', '')) * 1e3
                    else:
                        re = float(re_str)
                    ma = float(m.group(3))
            except Exception:
                pass

            try:
                data = np.loadtxt(cp_file, delimiter=",", skiprows=1)
                cp = data[:, 2]
                conditions.append({
                    "condition_id": cond_id,
                    "aoa_deg": aoa_deg,
                    "re": re,
                    "ma": ma,
                    "cp_min": float(cp.min()),
                    "cp_max": float(cp.max()),
                    "n_points": len(cp),
                    "has_field": (cond_dir / "pressure_field.png").exists(),
                })
            except Exception:
                conditions.append({
                    "condition_id": cond_id,
                    "aoa_deg": aoa_deg,
                    "re": re,
                    "ma": ma,
                    "cp_min": None,
                    "cp_max": None,
                    "n_points": None,
                    "has_field": False,
                })

    return JSONResponse({"airfoil": airfoil, "conditions": conditions})


@app.get("/api/simulations/{airfoil}/{condition_id}/cp")
def get_simulation_cp(airfoil: str, condition_id: str) -> FileResponse:
    """Download Cp CSV data for a specific CFD simulation."""
    path = CFD_RESULTS_DIR / airfoil / condition_id / "cp_data.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Cp data not found")
    return FileResponse(path, media_type="text/csv", filename=f"{airfoil}_{condition_id}_cp.csv")


@app.get("/api/simulations/{airfoil}/{condition_id}/images/{name}")
def get_simulation_image(airfoil: str, condition_id: str, name: str) -> FileResponse:
    """Get CFD simulation image."""
    if name not in ("cp_distribution.png", "pressure_field.png"):
        raise HTTPException(status_code=400, detail="Invalid image name")
    path = CFD_RESULTS_DIR / airfoil / condition_id / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path, media_type="image/png")


# ---------------------------------------------------------------------------
# API: Get result files
# ---------------------------------------------------------------------------
@app.get("/api/results/{case_id}/cp")
def get_cp_data(case_id: str) -> FileResponse:
    """Download Cp CSV data."""
    path = RESULTS_DIR / case_id / "cp_data.csv"
    if not path.exists():
        path = RESULTS_DIR / case_id / "cp_cfd.csv"  # fallback to old naming
    if not path.exists():
        raise HTTPException(status_code=404, detail="Cp data not found")
    return FileResponse(path, media_type="text/csv", filename="cp_data.csv")


@app.get("/api/results/{case_id}/images/{name}")
def get_result_image(case_id: str, name: str) -> FileResponse:
    """Get result image (cp_distribution.png or pressure_field.png)."""
    if name not in ("cp_distribution.png", "pressure_field.png"):
        raise HTTPException(status_code=400, detail="Invalid image name")
    path = RESULTS_DIR / case_id / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path, media_type="image/png")


# ===========================================================================
# API: Real Data (Experimental)
# ===========================================================================
EXPERIMENTS_DIR = REPO_ROOT / "data" / "experiments"


@app.get("/api/experiments")
def list_experiments() -> JSONResponse:
    """List all available experimental datasets."""
    experiments = []
    if EXPERIMENTS_DIR.exists():
        for f in sorted(EXPERIMENTS_DIR.glob("*.dat")):
            try:
                # Parse header to extract metadata
                with open(f, 'r') as fp:
                    lines = fp.readlines()
                meta = {"file": f.stem, "airfoil": "", "aoa_deg": None, "re": None}
                for line in lines[:5]:
                    if line.startswith('#'):
                        line_lower = line.lower()
                        if 'alpha' in line_lower or 'aoa' in line_lower:
                            import re
                            m = re.search(r'alpha\s*=?\s*([\d.-]+)', line_lower)
                            if m:
                                meta["aoa_deg"] = float(m.group(1))
                        if 're' in line_lower:
                            import re
                            m = re.search(r're\s*=?\s*([\d.]+)\s*(million)?', line_lower)
                            if m:
                                val = float(m.group(1))
                                if m.group(2):
                                    val *= 1e6
                                meta["re"] = val
                        # Extract airfoil name
                        if 'naca' in line_lower:
                            import re
                            m = re.search(r'(naca\s*\d+)', line_lower)
                            if m:
                                meta["airfoil"] = m.group(1).replace(' ', '').upper()
                experiments.append(meta)
            except Exception:
                pass
    return JSONResponse({"experiments": experiments})


@app.get("/api/experiments/{airfoil}")
def list_airfoil_experiments(airfoil: str) -> JSONResponse:
    """List experimental cases for a specific airfoil."""
    cases = []
    if EXPERIMENTS_DIR.exists():
        for f in EXPERIMENTS_DIR.glob("*.dat"):
            if airfoil.lower() in f.stem.lower():
                try:
                    with open(f, 'r') as fp:
                        lines = fp.readlines()
                    meta = {"case_id": f.stem, "aoa_deg": None, "re": None, "facility": "Wind Tunnel"}
                    for line in lines[:5]:
                        if line.startswith('#'):
                            line_lower = line.lower()
                            if 'alpha' in line_lower:
                                import re
                                m = re.search(r'alpha\s*=?\s*([\d.-]+)', line_lower)
                                if m:
                                    meta["aoa_deg"] = float(m.group(1))
                            if 're' in line_lower:
                                import re
                                m = re.search(r're\s*=?\s*([\d.]+)\s*(million)?', line_lower)
                                if m:
                                    val = float(m.group(1))
                                    if m.group(2):
                                        val *= 1e6
                                    meta["re"] = val
                    cases.append(meta)
                except Exception:
                    pass
    return JSONResponse({"cases": cases})


@app.get("/api/experiments/{airfoil}/{case_id}")
def get_experiment_data(airfoil: str, case_id: str) -> JSONResponse:
    """Get experimental data for a specific case."""
    import numpy as np

    file_path = EXPERIMENTS_DIR / f"{case_id}.dat"
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Experiment not found")

    # Parse file
    with open(file_path, 'r') as fp:
        lines = fp.readlines()

    # Extract metadata
    meta = {"aoa_deg": None, "re": None, "ma": None, "facility": "Wind Tunnel"}
    data_start = 0
    for i, line in enumerate(lines):
        if line.startswith('#'):
            line_lower = line.lower()
            if 'alpha' in line_lower:
                import re
                m = re.search(r'alpha\s*=?\s*([\d.-]+)', line_lower)
                if m:
                    meta["aoa_deg"] = float(m.group(1))
            if 're' in line_lower:
                import re
                m = re.search(r're\s*=?\s*([\d.]+)\s*(million)?', line_lower)
                if m:
                    val = float(m.group(1))
                    if m.group(2):
                        val *= 1e6
                    meta["re"] = val
        elif line.startswith('variables'):
            data_start = i + 1
            break
        elif not line.strip().startswith('#') and line.strip():
            data_start = i
            break

    # Load data
    try:
        data = np.loadtxt(file_path, skiprows=data_start)
        x, y, cp = data[:, 0], data[:, 1], data[:, 2]

        return JSONResponse({
            "conditions": meta,
            "data": {
                "x": x.tolist(),
                "y": y.tolist(),
                "cp": cp.tolist(),
            },
            "stats": {
                "cp_min": float(cp.min()),
                "cp_max": float(cp.max()),
                "n_points": len(cp),
            }
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to parse data: {e}")


# ===========================================================================
# API: Physical Model (Panel Method, XFOIL, Neural Network)
# ===========================================================================
class PredictionRequest(BaseModel):
    airfoil: str
    model_type: str = "deeponet"  # deeponet, panel, xfoil, neural
    aoa_deg: float = 4.0
    re: float = 3_000_000
    ma: float = 0.5


@app.post("/api/predict")
def run_prediction(params: PredictionRequest, background: BackgroundTasks) -> JSONResponse:
    """Run physical model prediction."""
    try:
        af = load_airfoil(params.airfoil)
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail=f"Airfoil not found: {params.airfoil}")

    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "queued",
        "message": "Prediction job queued",
        "params": params.dict(),
        "type": "prediction",
    }
    background.add_task(_run_prediction, job_id, params)
    return JSONResponse({"job_id": job_id, "status": "queued"})


def _run_prediction(job_id: str, params: PredictionRequest) -> None:
    """Background task: run physical model prediction using core.prediction module."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from core.prediction import PanelMethod, XFOILModel, NeuralNetworkModel, DeepONetModel, PGNNfoilModel

    jobs[job_id]["status"] = "running"
    jobs[job_id]["message"] = f"Running {params.model_type} prediction..."

    try:
        af = load_airfoil(params.airfoil).interpolate(100)

        # Select and run prediction model
        if params.model_type == "panel":
            model = PanelMethod(n_panels=100)
            result = model.predict(af.x, af.y, params.aoa_deg, params.re, params.ma)

        elif params.model_type == "xfoil":
            model = XFOILModel(n_iter=100)
            result = model.predict(af.x, af.y, params.aoa_deg, params.re, params.ma)

        elif params.model_type == "neural":
            model = NeuralNetworkModel()
            result = model.predict(af.x, af.y, params.aoa_deg, params.re, params.ma)

        elif params.model_type == "deeponet":
            model = DeepONetModel()
            result = model.predict(af.x, af.y, params.aoa_deg, params.re, params.ma)

        elif params.model_type == "pgnnfoil":
            model = PGNNfoilModel()
            result = model.predict(af.x, af.y, params.aoa_deg, params.re, params.ma)
            # For PGNNfoil: use dataset ground truth instead of CFD reference
            if model.is_trained:
                case_idx, time_idx, actual_aoa = model._find_closest_condition(params.aoa_deg)
                # Get next timestep ground truth
                gt_time = min(time_idx + 1, model.dataset['data'].shape[1] - 1)
                gt_state = model.dataset['data'][case_idx, gt_time].cpu().numpy()
                gt_cp, gt_x, gt_z = model._extract_cp_from_state(gt_state)
                up = gt_z > 0; lo = gt_z <= 0
                if np.any(up):
                    i = np.argsort(gt_x[up])
                    cfd_upper_x, cfd_upper_cp = gt_x[up][i], gt_cp[up][i]
                if np.any(lo):
                    i = np.argsort(gt_x[lo])
                    cfd_lower_x, cfd_lower_cp = gt_x[lo][i], gt_cp[lo][i]
                cfd_label = f" (GT, AoA≈{actual_aoa:.1f}°)"

        else:
            raise ValueError(f"Unknown model type: {params.model_type}")

        # Extract results
        x_cp = result.x
        y_cp = result.y
        cp = result.cp

        # Split result into upper/lower surfaces using y coordinate
        le_idx = np.argmin(af.x)
        x_upper_af = af.x[:le_idx+1][::-1]
        y_upper_af = af.y[:le_idx+1][::-1]
        x_lower_af = af.x[le_idx:]
        y_lower_af = af.y[le_idx:]

        mask_upper = y_cp > 0
        mask_lower = y_cp <= 0
        if np.any(mask_upper) and np.any(mask_lower):
            idx_up = np.argsort(x_cp[mask_upper])
            idx_lo = np.argsort(x_cp[mask_lower])
            x_upper = x_cp[mask_upper][idx_up]
            cp_upper_pred = cp[mask_upper][idx_up]
            y_upper = y_cp[mask_upper][idx_up]
            x_lower = x_cp[mask_lower][idx_lo]
            cp_lower_pred = cp[mask_lower][idx_lo]
            y_lower = y_cp[mask_lower][idx_lo]
        else:
            # Fallback: interpolate onto airfoil surfaces
            sort_idx = np.argsort(x_cp)
            x_upper = x_upper_af
            y_upper = y_upper_af
            cp_upper_pred = np.interp(x_upper, x_cp[sort_idx], cp[sort_idx])
            x_lower = x_lower_af
            y_lower = y_lower_af
            cp_lower_pred = np.interp(x_lower, x_cp[sort_idx], cp[sort_idx])

        # Create output directory
        condition_id = f"aoa{params.aoa_deg}_re{params.re/1e6:.1f}e6_{params.model_type}"
        out_dir = PRED_RESULTS_DIR / params.airfoil / condition_id
        out_dir.mkdir(parents=True, exist_ok=True)
        case_id = f"{params.airfoil}/{condition_id}"

        # Save data
        np.savetxt(
            out_dir / "cp_data.csv",
            np.column_stack([x_cp, y_cp, cp]),
            header="x,y,cp", delimiter=",", comments=""
        )

        # --- Load reference data for comparison ---
        if params.model_type != "pgnnfoil":
            # For non-PGNNfoil: find matching CFD at closest AoA
            cfd_upper_x, cfd_upper_cp, cfd_lower_x, cfd_lower_cp = None, None, None, None
            cfd_label = ""
            try:
                cfd_dir = CFD_RESULTS_DIR / params.airfoil
                best_file, best_dist = None, float('inf')
                if cfd_dir.exists():
                    for cond_dir in cfd_dir.iterdir():
                        cp_path = cond_dir / "cp_data.csv"
                        if not cp_path.exists():
                            continue
                        try:
                            cfd_aoa = float(cond_dir.name.split("_")[0].replace("aoa", ""))
                            dist = abs(cfd_aoa - params.aoa_deg)
                            if dist < best_dist:
                                best_dist = dist
                                best_file = str(cp_path)
                                cfd_label = f" (AoA={cfd_aoa}°)"
                        except (ValueError, IndexError):
                            pass
                if best_file and best_dist < 3.0:
                    cfd_data = np.loadtxt(best_file, delimiter=",", skiprows=1)
                    cx, cy, ccp = cfd_data[:, 0], cfd_data[:, 1], cfd_data[:, 2]
                    mask_up = cy > 0; mask_lo = cy <= 0
                    if np.any(mask_up):
                        idx = np.argsort(cx[mask_up])
                        cfd_upper_x, cfd_upper_cp = cx[mask_up][idx], ccp[mask_up][idx]
                    if np.any(mask_lo):
                        idx = np.argsort(cx[mask_lo])
                        cfd_lower_x, cfd_lower_cp = cx[mask_lo][idx], ccp[mask_lo][idx]
            except Exception:
                pass
        # else: PGNNfoil already set cfd_upper_x etc. with dataset ground truth above

        # --- Plot 1: Cp distribution (upper + lower) ---
        fig, ax = plt.subplots(figsize=(10, 6))

        # CFD reference (if available)
        if cfd_upper_x is not None:
            ax.plot(cfd_upper_x, cfd_upper_cp, 'b-', linewidth=1.5, alpha=0.35, label=f'CFD Upper{cfd_label}')
        if cfd_lower_x is not None:
            ax.plot(cfd_lower_x, cfd_lower_cp, 'r-', linewidth=1.5, alpha=0.35, label=f'CFD Lower{cfd_label}')

        # Model prediction (upper + lower)
        ax.plot(x_upper, cp_upper_pred, 'b-o', markersize=3, linewidth=2,
                label=f'{params.model_type.upper()} Upper')
        ax.plot(x_lower, cp_lower_pred, 'r-s', markersize=3, linewidth=2,
                label=f'{params.model_type.upper()} Lower')

        ax.set_xlabel('x/c', fontsize=12)
        ax.set_ylabel('Cp', fontsize=12)
        ax.set_title(f'{params.airfoil.upper()} — {params.model_type.upper()} Prediction (AoA={params.aoa_deg}°, Re={params.re:.0e})',
                      fontsize=13)
        ax.invert_yaxis()
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        fig.savefig(out_dir / "cp_distribution.png", dpi=120, bbox_inches='tight')
        plt.close(fig)

        # --- Plot 2: Pressure field on airfoil surface ---
        from matplotlib.collections import LineCollection
        from matplotlib.colors import Normalize
        import matplotlib.cm as cm

        fig, ax = plt.subplots(figsize=(12, 5))

        cp_all = np.concatenate([cp_upper_pred, cp_lower_pred])
        vmin, vmax = cp_all.min(), cp_all.max()
        norm = Normalize(vmin=vmin, vmax=vmax)

        for surf_x, surf_y, surf_cp in [
            (x_upper, y_upper, cp_upper_pred),
            (x_lower, y_lower, cp_lower_pred),
        ]:
            points = np.array([surf_x, surf_y]).T.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            lc = LineCollection(segments, cmap='RdBu', norm=norm, linewidths=8)
            lc.set_array(surf_cp[:-1])
            ax.add_collection(lc)

        sm = cm.ScalarMappable(cmap='RdBu', norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, shrink=0.8, pad=0.02)
        cbar.set_label('Cp', fontsize=12)

        ax.plot(af.x, af.y, 'k-', linewidth=0.5, alpha=0.5)
        ax.fill(af.x, af.y, alpha=0.05, color='gray')

        ax.set_xlim(-0.05, 1.1)
        y_range = max(0.25, (af.y.max() - af.y.min()) * 2)
        y_mid = (af.y.max() + af.y.min()) / 2
        ax.set_ylim(y_mid - y_range/2, y_mid + y_range/2)
        ax.set_aspect('equal')
        ax.set_xlabel('x/c', fontsize=12)
        ax.set_ylabel('y/c', fontsize=12)
        ax.set_title(f'{params.airfoil.upper()} — Pressure Field ({params.model_type.upper()}, AoA={params.aoa_deg}°)',
                      fontsize=13)
        ax.grid(True, alpha=0.2)
        fig.savefig(out_dir / "pressure_field.png", dpi=120, bbox_inches='tight')
        plt.close(fig)

        jobs[job_id]["status"] = "completed"
        jobs[job_id]["message"] = result.message if hasattr(result, 'message') else "Prediction completed"
        jobs[job_id]["results"] = {
            "case_id": case_id,
            "result_type": "pred",
            "airfoil": params.airfoil,
            "condition_id": condition_id,
            "model_type": params.model_type,
            "aoa_deg": params.aoa_deg,
            "re": params.re,
            "ma": params.ma,
            "cp_min": float(cp.min()),
            "cp_max": float(cp.max()),
            "n_points": len(cp),
            "cl": result.cl,
            "cd": result.cd,
            "cm": result.cm,
            "converged": result.converged,
        }

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["message"] = str(e)
        jobs[job_id]["traceback"] = traceback.format_exc()


# ===========================================================================
# API: Prediction results
# ===========================================================================
@app.get("/api/predictions")
def list_predictions() -> JSONResponse:
    """Return hierarchical list of model predictions organized by airfoil."""
    import numpy as np

    airfoils = {}
    if PRED_RESULTS_DIR.exists():
        for airfoil_dir in sorted(PRED_RESULTS_DIR.iterdir()):
            if not airfoil_dir.is_dir() or airfoil_dir.name.startswith('_'):
                continue

            airfoil_name = airfoil_dir.name
            conditions = []

            for cond_dir in sorted(airfoil_dir.iterdir()):
                if not cond_dir.is_dir():
                    continue

                cp_file = cond_dir / "cp_data.csv"
                if cp_file.exists():
                    try:
                        data = np.loadtxt(cp_file, delimiter=",", skiprows=1)
                        cp = data[:, 2]
                        conditions.append({
                            "condition_id": cond_dir.name,
                            "cp_min": float(cp.min()),
                            "cp_max": float(cp.max()),
                            "n_points": len(cp),
                        })
                    except Exception:
                        conditions.append({
                            "condition_id": cond_dir.name,
                            "cp_min": None,
                            "cp_max": None,
                            "n_points": None,
                        })

            if conditions:
                airfoils[airfoil_name] = conditions

    return JSONResponse({"airfoils": airfoils})


@app.get("/api/predictions/{airfoil}/{condition_id}/cp")
def get_prediction_cp(airfoil: str, condition_id: str) -> FileResponse:
    """Download Cp CSV data for a prediction."""
    path = PRED_RESULTS_DIR / airfoil / condition_id / "cp_data.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Prediction data not found")
    return FileResponse(path, media_type="text/csv", filename=f"{airfoil}_{condition_id}_pred.csv")


@app.get("/api/predictions/{airfoil}/{condition_id}/images/{name}")
def get_prediction_image(airfoil: str, condition_id: str, name: str) -> FileResponse:
    """Get prediction result image."""
    allowed = ("cp_distribution.png", "pressure_field.png", "comparison.png",
                "cp_evolution.png", "rollout_error.png", "cp_animation.gif")
    if name not in allowed:
        raise HTTPException(status_code=400, detail="Invalid image name")
    path = PRED_RESULTS_DIR / airfoil / condition_id / name
    if name.endswith(".gif"):
        return FileResponse(path, media_type="image/gif") if path.exists() else HTTPException(404)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path, media_type="image/png")


# ===========================================================================
# API: PGNNfoil Rollout (hybrid inference)
# ===========================================================================

class RolloutRequest(BaseModel):
    case_idx: int = 3           # 0=amp1°, 1=amp2.5°, 2=amp4°, 3=amp5°
    num_steps: int = 29
    correction_interval: int = 0  # 0=pure NN, >0=hybrid
    mode: str = "pure_nn"         # "pure_nn" or "hybrid"


@app.post("/api/pgnnfoil/rollout")
def run_pgnnfoil_rollout(params: RolloutRequest, background: BackgroundTasks) -> JSONResponse:
    """Run PGNNfoil multi-step rollout prediction."""
    job_id = str(uuid.uuid4())
    correction = params.correction_interval if params.mode == "hybrid" else 0
    jobs[job_id] = {
        "status": "queued",
        "message": f"PGNNfoil rollout ({params.mode}, case={params.case_idx})",
        "params": params.dict(),
        "type": "pgnnfoil_rollout",
    }
    background.add_task(_run_pgnnfoil_rollout, job_id, params)
    return JSONResponse({"job_id": job_id, "status": "queued"})


def _run_pgnnfoil_rollout(job_id: str, params: RolloutRequest) -> None:
    """Background task: PGNNfoil rollout."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from core.prediction import PGNNfoilModel

    jobs[job_id]["status"] = "running"
    jobs[job_id]["message"] = f"Running PGNNfoil {params.mode} rollout..."

    try:
        model = PGNNfoilModel()
        if not model.is_trained:
            raise RuntimeError("PGNNfoil model not loaded")

        correction = params.correction_interval if params.mode == "hybrid" else 0
        result = model.predict_rollout(
            case_idx=params.case_idx,
            num_steps=params.num_steps,
            correction_interval=correction,
        )

        # Save results
        out_dir = PRED_RESULTS_DIR / "pgnnfoil" / f"{result['case']}_{params.mode}"
        out_dir.mkdir(parents=True, exist_ok=True)

        cp_seq = result['cp_sequence']
        aoa_seq = result['aoa_sequence']

        # Plot 1: Cp evolution at selected timesteps
        n_show = min(6, len(cp_seq))
        indices = np.linspace(0, len(cp_seq) - 1, n_show, dtype=int)

        fig, axes = plt.subplots(1, n_show, figsize=(5 * n_show, 5))
        if n_show == 1:
            axes = [axes]
        for i, idx in enumerate(indices):
            cp, xs, zs = cp_seq[idx]
            ax = axes[i]
            upper = zs > 0; lower = zs <= 0
            if np.any(upper):
                ax.plot(xs[upper], cp[upper], 'b-o', ms=2, label='Upper')
            if np.any(lower):
                ax.plot(xs[lower], cp[lower], 'r-s', ms=2, label='Lower')
            ax.invert_yaxis()
            ax.set_xlabel('x/c')
            ax.set_ylabel('Cp')
            ax.set_title(f't={idx}, AoA={aoa_seq[idx]:.2f}°')
            ax.grid(True, alpha=0.3)
            if i == 0:
                ax.legend(fontsize=8)
        plt.suptitle(f'PGNNfoil {params.mode}: {result["case"]} — Cp Evolution', fontsize=14)
        plt.tight_layout()
        fig.savefig(out_dir / "cp_evolution.png", dpi=120, bbox_inches='tight')
        plt.close()

        # Plot 2: MSE error over time
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(result['errors'], 'b-', lw=2, label=f'{params.mode} MSE')
        for ct in result.get('correction_times', []):
            ax.axvline(x=ct, color='red', ls='--', alpha=0.5, label='OF correction' if ct == result['correction_times'][0] else '')
        ax.set_xlabel('Timestep')
        ax.set_ylabel('MSE')
        ax.set_title(f'PGNNfoil Rollout Error — {result["case"]}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
        fig.savefig(out_dir / "rollout_error.png", dpi=120, bbox_inches='tight')
        plt.close()

        # Plot 3: Animated GIF — Cp distribution + pressure field
        from matplotlib.animation import FuncAnimation, PillowWriter
        from matplotlib.collections import LineCollection
        from matplotlib.colors import Normalize

        # Determine global Cp range for consistent colorbar
        all_cp = np.concatenate([c[0] for c in cp_seq])
        cp_vmin, cp_vmax = all_cp.min(), all_cp.max()

        fig_anim, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5),
                                             gridspec_kw={'width_ratios': [1.2, 1]})

        # Initial frame
        cp0, xs0, zs0 = cp_seq[0]
        upper0 = zs0 > 0; lower0 = zs0 <= 0

        # Left: Cp curves
        line_up, = ax1.plot([], [], 'b-o', ms=3, lw=1.5, label='Upper')
        line_lo, = ax1.plot([], [], 'r-s', ms=3, lw=1.5, label='Lower')
        ax1.set_xlim(-0.05, 1.05)
        ax1.set_ylim(cp_vmax + 0.2, cp_vmin - 0.2)  # inverted
        ax1.set_xlabel('x/c', fontsize=12)
        ax1.set_ylabel('Cp', fontsize=12)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        title1 = ax1.set_title('', fontsize=13)

        # Right: Pressure field on airfoil surface
        norm_pf = Normalize(vmin=cp_vmin, vmax=cp_vmax)
        # Pre-build line segments for upper and lower
        def build_segments(xs_surf, zs_surf):
            pts = np.array([xs_surf, zs_surf]).T.reshape(-1, 1, 2)
            return np.concatenate([pts[:-1], pts[1:]], axis=1)

        lc_up = LineCollection([], cmap='RdBu', norm=norm_pf, linewidths=6)
        lc_lo = LineCollection([], cmap='RdBu', norm=norm_pf, linewidths=6)
        ax2.add_collection(lc_up)
        ax2.add_collection(lc_lo)

        ax2.set_xlim(-0.1, 1.15)
        ax2.set_ylim(-0.15, 0.15)
        ax2.set_aspect('equal')
        ax2.set_xlabel('x/c', fontsize=12)
        ax2.set_ylabel('z/c', fontsize=12)
        ax2.grid(True, alpha=0.2)
        title2 = ax2.set_title('', fontsize=13)

        sm = plt.cm.ScalarMappable(cmap='RdBu', norm=norm_pf)
        sm.set_array([])
        plt.colorbar(sm, ax=ax2, shrink=0.7, label='Cp')

        def animate(frame):
            cp_f, xs_f, zs_f = cp_seq[frame]
            aoa_f = aoa_seq[frame]
            up = zs_f > 0; lo = zs_f <= 0

            # Update Cp curves
            if np.any(up):
                i_u = np.argsort(xs_f[up])
                line_up.set_data(xs_f[up][i_u], cp_f[up][i_u])
            if np.any(lo):
                i_l = np.argsort(xs_f[lo])
                line_lo.set_data(xs_f[lo][i_l], cp_f[lo][i_l])
            title1.set_text(f'Cp Distribution — AoA = {aoa_f:.2f}° (t={frame})')

            # Update pressure field
            if np.any(up):
                i_u = np.argsort(xs_f[up])
                segs_u = build_segments(xs_f[up][i_u], zs_f[up][i_u])
                lc_up.set_segments(segs_u)
                lc_up.set_array(cp_f[up][i_u][:-1])
            if np.any(lo):
                i_l = np.argsort(xs_f[lo])
                segs_l = build_segments(xs_f[lo][i_l], zs_f[lo][i_l])
                lc_lo.set_segments(segs_l)
                lc_lo.set_array(cp_f[lo][i_l][:-1])
            title2.set_text(f'Pressure Field — AoA = {aoa_f:.2f}°')

            return line_up, line_lo, lc_up, lc_lo, title1, title2

        anim = FuncAnimation(fig_anim, animate, frames=len(cp_seq), interval=200, blit=False)
        anim.save(str(out_dir / "cp_animation.gif"), writer=PillowWriter(fps=5))
        plt.close(fig_anim)

        jobs[job_id]["status"] = "completed"
        jobs[job_id]["message"] = f"PGNNfoil {params.mode}: avg_MSE={result['avg_mse']:.6f}"
        case_mode = f"{result['case']}_{params.mode}"
        jobs[job_id]["results"] = {
            "mode": params.mode,
            "case": result['case'],
            "amplitude_deg": result['amplitude_deg'],
            "num_steps": result['num_steps'],
            "avg_mse": result['avg_mse'],
            "final_mse": result['final_mse'],
            "correction_times": result.get('correction_times', []),
            "image_url": f"/api/predictions/pgnnfoil/{case_mode}/images/cp_evolution.png",
            "error_url": f"/api/predictions/pgnnfoil/{case_mode}/images/rollout_error.png",
            "animation_url": f"/api/predictions/pgnnfoil/{case_mode}/images/cp_animation.gif",
        }

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["message"] = str(e)
        jobs[job_id]["traceback"] = traceback.format_exc()


# ===========================================================================
# API: Model Comparison
# ===========================================================================
class CompareRequest(BaseModel):
    airfoil: str
    aoa_deg: float = 4.0
    re: float = 3_000_000
    ma: float = 0.5
    models: list = ["panel", "xfoil", "neural"]  # Models to compare
    include_cfd: bool = True  # Include CFD reference if available


@app.post("/api/compare")
def run_comparison(params: CompareRequest, background: BackgroundTasks) -> JSONResponse:
    """Run model comparison - execute multiple models and generate comparison."""
    try:
        af = load_airfoil(params.airfoil)
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail=f"Airfoil not found: {params.airfoil}")

    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "queued",
        "message": "Comparison job queued",
        "params": params.dict(),
        "type": "comparison",
    }
    background.add_task(_run_comparison, job_id, params)
    return JSONResponse({"job_id": job_id})


def _run_comparison(job_id: str, params: CompareRequest) -> None:
    """Background task: run multiple models and generate comparison."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from core.prediction import PanelMethod, XFOILModel, NeuralNetworkModel, DeepONetModel

    jobs[job_id]["status"] = "running"
    jobs[job_id]["message"] = "Running model comparison..."

    try:
        af = load_airfoil(params.airfoil).interpolate(100)
        results = {}
        errors = {}

        # Run each model
        model_classes = {
            "panel": (PanelMethod, {"n_panels": 100}),
            "xfoil": (XFOILModel, {"n_iter": 100}),
            "neural": (NeuralNetworkModel, {}),
            "deeponet": (DeepONetModel, {}),
            "pgnnfoil": (PGNNfoilModel, {}),
        }

        for model_name in params.models:
            if model_name not in model_classes:
                errors[model_name] = f"Unknown model: {model_name}"
                continue

            try:
                jobs[job_id]["message"] = f"Running {model_name}..."
                cls, kwargs = model_classes[model_name]
                model = cls(**kwargs)
                result = model.predict(af.x, af.y, params.aoa_deg, params.re, params.ma)
                results[model_name] = {
                    "x": result.x.tolist(),
                    "cp": result.cp.tolist(),
                    "cl": result.cl,
                    "cd": result.cd,
                    "cm": result.cm,
                    "converged": result.converged,
                    "message": result.message,
                }
            except Exception as e:
                errors[model_name] = str(e)

        # Try to load CFD reference if available
        cfd_data = None
        if params.include_cfd:
            # Look for matching CFD result
            cfd_pattern = f"aoa{params.aoa_deg:.2f}_re{params.re/1e6:.1f}e6*"
            import glob
            cfd_matches = glob.glob(str(CFD_RESULTS_DIR / params.airfoil / "*" / "cp_data.csv"))
            if cfd_matches:
                cfd_path = Path(cfd_matches[0])
                try:
                    data = np.loadtxt(cfd_path, delimiter=",", skiprows=1)
                    cfd_data = {
                        "x": data[:, 0].tolist(),
                        "cp": data[:, 2].tolist(),
                        "condition": cfd_path.parent.name,
                    }
                except Exception:
                    pass

        # Create output directory
        condition_id = f"aoa{params.aoa_deg}_re{params.re/1e6:.1f}e6_ma{params.ma}_compare"
        out_dir = PRED_RESULTS_DIR / params.airfoil / condition_id
        out_dir.mkdir(parents=True, exist_ok=True)

        # Generate comparison plot
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Plot 1: Cp distribution comparison
        ax1 = axes[0]
        colors = {'panel': 'b', 'xfoil': 'g', 'neural': 'orange', 'cfd': 'k'}
        markers = {'panel': 'o', 'xfoil': 's', 'neural': '^', 'cfd': ''}

        for model_name, data in results.items():
            x = np.array(data["x"])
            cp = np.array(data["cp"])
            color = colors.get(model_name, "gray")
            marker = markers.get(model_name, "o")
            ax1.plot(x, cp, color=color, marker=marker, markersize=3,
                     label=f'{model_name.upper()}', alpha=0.7, linestyle='-')

        if cfd_data:
            ax1.plot(cfd_data["x"], cfd_data["cp"], 'k-', lw=2, label='CFD (reference)')

        ax1.set_xlabel('x/c')
        ax1.set_ylabel('Cp')
        ax1.invert_yaxis()
        ax1.set_title(f'{params.airfoil.upper()} - Cp Distribution (AoA={params.aoa_deg}°)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: Coefficients comparison
        ax2 = axes[1]
        model_names = list(results.keys())
        x_pos = np.arange(len(model_names))
        width = 0.35

        cl_values = [results[m].get("cl") or 0 for m in model_names]
        cd_values = [(results[m].get("cd") or 0) * 100 for m in model_names]  # Scale Cd for visibility

        bars1 = ax2.bar(x_pos - width/2, cl_values, width, label='Cl', color='steelblue')
        bars2 = ax2.bar(x_pos + width/2, cd_values, width, label='Cd×100', color='coral')

        ax2.set_ylabel('Coefficient')
        ax2.set_title('Aerodynamic Coefficients')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels([m.upper() for m in model_names])
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')

        # Add value labels
        for bar, val in zip(bars1, cl_values):
            if val:
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=8)

        plt.tight_layout()
        plt.savefig(out_dir / "comparison.png", dpi=150)
        plt.close()

        # Store results
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["results"] = {
            "airfoil": params.airfoil,
            "case_id": f"{params.airfoil}/{condition_id}",
            "models": results,
            "cfd": cfd_data,
            "errors": errors,
            "image_url": f"/api/predictions/{params.airfoil}/{condition_id}/images/comparison.png",
        }
        jobs[job_id]["message"] = f"Comparison complete: {len(results)} models"

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["message"] = str(e)
        jobs[job_id]["traceback"] = traceback.format_exc()


# ===========================================================================
# API: Data Assimilation
# ===========================================================================
class AssimilationRequest(BaseModel):
    # 基本配置
    airfoil: str
    algorithm: str = "3dvar"  # 3dvar, enkf, etkf, letkf

    # 背景场配置
    background: str = "cfd"  # cfd, model
    background_case_id: Optional[str] = None

    # 观测配置
    obs_source: str = "synthetic"  # experiment, synthetic
    obs_strategy: str = "random"   # random, uniform, leading_edge, trailing_edge
    obs_fraction: float = 0.3      # 观测点比例 (0.1-0.5)
    obs_error: float = 0.05        # 观测噪声 (0.01-0.2)

    # DA算法参数
    sigma_b: float = 0.2           # 背景误差std
    sigma_o: float = 0.1           # 观测误差std (用于DA算法)

    # 集合方法参数
    ensemble_size: int = 50
    inflation: float = 1.0
    localization_radius: float = 0.15  # LETKF专用

    # 平滑参数 - 结合仿真连续性和观测准确性
    length_scale: float = 0.15         # 空间相关长度
    smooth_sigma: float = 3.0          # 平滑强度 (0=禁用, 推荐2-5)
    smooth_blend: float = 0.7          # 平滑混合系数 (0=无平滑, 1=完全平滑)
    correlated_perturbations: bool = True  # 使用空间相关的集合扰动

    # 控制参数
    seed: int = 42


@app.post("/api/assimilate")
def run_assimilation(params: AssimilationRequest, background: BackgroundTasks) -> JSONResponse:
    """Run data assimilation."""
    try:
        af = load_airfoil(params.airfoil)
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail=f"Airfoil not found: {params.airfoil}")

    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "queued",
        "message": "Assimilation job queued",
        "params": params.dict(),
        "type": "assimilation",
    }
    background.add_task(_run_assimilation, job_id, params)
    return JSONResponse({"job_id": job_id, "status": "queued"})


def _run_assimilation(job_id: str, params: AssimilationRequest) -> None:
    """Background task: run data assimilation using core.assimilation module."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.interpolate import griddata

    jobs[job_id]["status"] = "running"
    jobs[job_id]["message"] = f"Running {params.algorithm.upper()} assimilation..."

    try:
        # =====================================================================
        # 1. Load background field (from CFD or model prediction)
        # =====================================================================
        if params.background_case_id:
            parts = params.background_case_id.split("/")
            if len(parts) == 2:
                bg_file = CFD_RESULTS_DIR / parts[0] / parts[1] / "cp_data.csv"
            else:
                bg_file = CFD_RESULTS_DIR / params.background_case_id / "cp_data.csv"
        else:
            bg_file = None
            airfoil_cfd_dir = CFD_RESULTS_DIR / params.airfoil
            if airfoil_cfd_dir.exists():
                for d in sorted(airfoil_cfd_dir.iterdir(), reverse=True):
                    if d.is_dir() and (d / "cp_data.csv").exists():
                        bg_file = d / "cp_data.csv"
                        break

        if bg_file is None or not bg_file.exists():
            raise ValueError("No background field available. Run CFD simulation first.")

        bg_data = np.loadtxt(bg_file, delimiter=",", skiprows=1)
        x_bg, y_bg, cp_truth = bg_data[:, 0], bg_data[:, 1], bg_data[:, 2]

        jobs[job_id]["message"] = f"Loaded background from {bg_file.parent.name}"

        # =====================================================================
        # 2. Generate observations (synthetic or experimental)
        # =====================================================================
        obs_file = None
        use_synthetic = True

        if params.obs_source == "experiment":
            for f in EXPERIMENTS_DIR.glob(f"*{params.airfoil.lower()}*.dat"):
                obs_file = f
                break

        if obs_file is not None:
            # Load experimental data
            use_synthetic = False
            with open(obs_file, 'r') as fp:
                lines = fp.readlines()
            data_start = 0
            for i, line in enumerate(lines):
                if not line.startswith('#') and not line.startswith('variables'):
                    data_start = i
                    break
            obs_data = np.loadtxt(obs_file, skiprows=data_start)
            x_obs, y_obs, cp_obs = obs_data[:, 0], obs_data[:, 1], obs_data[:, 2]
            # For experimental data, use truth as background (perturbed)
            np.random.seed(params.seed)
            cp_bg = cp_truth + np.random.normal(0, params.sigma_b, len(cp_truth))
        else:
            # Generate synthetic observations using OSSE framework
            use_synthetic = True
            # Map strategy string to enum
            strategy_map = {
                "random": ObservationStrategy.RANDOM,
                "uniform": ObservationStrategy.UNIFORM,
                "leading_edge": ObservationStrategy.LEADING_EDGE,
                "trailing_edge": ObservationStrategy.TRAILING_EDGE,
            }
            obs_strategy = strategy_map.get(params.obs_strategy, ObservationStrategy.RANDOM)

            # Generate synthetic observations from CFD truth
            obs = generate_synthetic_obs(
                x_truth=x_bg,
                y_truth=y_bg,
                cp_truth=cp_truth,
                obs_fraction=params.obs_fraction,
                obs_error=params.obs_error,
                strategy=obs_strategy,
                seed=params.seed,
            )
            x_obs, y_obs, cp_obs = obs.x, obs.y, obs.cp_obs

            # Perturb background field for OSSE
            np.random.seed(params.seed + 1)
            cp_bg = cp_truth + np.random.normal(0, params.sigma_b, len(cp_truth))

        n_observations = len(x_obs)
        jobs[job_id]["message"] = f"Generated {n_observations} observations ({params.obs_strategy})"

        # =====================================================================
        # 3. Run DA algorithm using core.assimilation module
        # =====================================================================
        # 公共平滑参数 - 结合仿真连续性和观测准确性
        smooth_kwargs = {
            "length_scale": params.length_scale,
            "smooth_sigma": params.smooth_sigma,
            "smooth_blend": params.smooth_blend,
        }

        if params.algorithm == "3dvar":
            da_result = run_3dvar(
                x_bg=x_bg, y_bg=y_bg, cp_bg=cp_bg,
                x_obs=x_obs, y_obs=y_obs, cp_obs=cp_obs,
                sigma_b=params.sigma_b,
                sigma_o=params.sigma_o,
                **smooth_kwargs,
            )
        elif params.algorithm == "enkf":
            da_result = run_enkf(
                x_bg=x_bg, y_bg=y_bg, cp_bg=cp_bg,
                x_obs=x_obs, y_obs=y_obs, cp_obs=cp_obs,
                sigma_b=params.sigma_b,
                sigma_o=params.sigma_o,
                n_ensemble=params.ensemble_size,
                seed=params.seed,
                inflation=params.inflation,
                correlated_perturbations=params.correlated_perturbations,
                **smooth_kwargs,
            )
        elif params.algorithm == "etkf":
            da_result = run_etkf(
                x_bg=x_bg, y_bg=y_bg, cp_bg=cp_bg,
                x_obs=x_obs, y_obs=y_obs, cp_obs=cp_obs,
                sigma_b=params.sigma_b,
                sigma_o=params.sigma_o,
                n_ensemble=params.ensemble_size,
                seed=params.seed,
                inflation=params.inflation,
                correlated_perturbations=params.correlated_perturbations,
                **smooth_kwargs,
            )
        elif params.algorithm == "letkf":
            da_result = run_letkf(
                x_bg=x_bg, y_bg=y_bg, cp_bg=cp_bg,
                x_obs=x_obs, y_obs=y_obs, cp_obs=cp_obs,
                sigma_b=params.sigma_b,
                sigma_o=params.sigma_o,
                n_ensemble=params.ensemble_size,
                seed=params.seed,
                inflation=params.inflation,
                localization_radius=params.localization_radius,
                correlated_perturbations=params.correlated_perturbations,
                **smooth_kwargs,
            )
        elif params.algorithm == "latent_3dvar":
            # Latent-Space 3D-Var via VAE (same params as test_da_latent_3dvar.py)
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset
            from scipy.optimize import minimize as scipy_minimize

            jobs[job_id]["message"] = "Training VAE for latent-space DA..."

            # Load all CFD Cp data for VAE training
            import glob as glob_mod
            cp_data_list = []
            for f in sorted(glob_mod.glob(str(CFD_RESULTS_DIR / "*" / "*" / "cp_data.csv"))):
                try:
                    d = np.loadtxt(f, delimiter=",", skiprows=1)
                    cp_data_list.append(d[:, 2])
                except: pass

            n_state = len(cp_bg)
            cp_train = []
            for cp_vec in cp_data_list:
                if len(cp_vec) == n_state:
                    cp_train.append(cp_vec)
                elif len(cp_vec) > n_state:
                    cp_train.append(cp_vec[:n_state])
            cp_train = np.array(cp_train) if cp_train else np.array([cp_bg])

            # VAE: same architecture as test_da_latent_3dvar.py
            class _VAE(nn.Module):
                def __init__(self, dim, h=64, z=10):
                    super().__init__()
                    self.enc = nn.Sequential(
                        nn.Linear(dim, h), nn.ReLU(),
                        nn.Linear(h, 32), nn.ReLU(),
                    )
                    self.fc_mu = nn.Linear(32, z)
                    self.fc_lv = nn.Linear(32, z)
                    self.dec = nn.Sequential(
                        nn.Linear(z, 32), nn.ReLU(),
                        nn.Linear(32, h), nn.ReLU(),
                        nn.Linear(h, dim),
                    )
                def encode(self, x):
                    h = self.enc(x)
                    return self.fc_mu(h), self.fc_lv(h)
                def decode(self, z):
                    return self.dec(z)
                def forward(self, x):
                    mu, lv = self.encode(x)
                    z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
                    return self.decode(z), mu, lv

            # Train/val split + best model selection (same as script)
            n_total = len(cp_train)
            n_train = int(0.9 * n_total)
            perm = np.random.RandomState(42).permutation(n_total)

            train_t = torch.FloatTensor(cp_train[perm[:n_train]])
            val_t = torch.FloatTensor(cp_train[perm[n_train:]])
            dmean = train_t.mean(0); dstd = train_t.std(0) + 1e-8
            train_n = (train_t - dmean) / dstd
            val_n = (val_t - dmean) / dstd

            vae = _VAE(n_state)
            vae_opt = torch.optim.Adam(vae.parameters(), lr=0.001)
            best_val = float('inf')
            best_state = None

            for ep in range(300):
                vae.train()
                for (batch,) in DataLoader(TensorDataset(train_n), batch_size=64, shuffle=True):
                    rec, mu, lv = vae(batch)
                    loss = nn.functional.mse_loss(rec, batch) + 0.001 * (-0.5 * torch.mean(1 + lv - mu**2 - lv.exp()))
                    vae_opt.zero_grad(); loss.backward(); vae_opt.step()
                # Validation
                vae.eval()
                with torch.no_grad():
                    vrec, vmu, vlv = vae(val_n)
                    vloss = nn.functional.mse_loss(vrec, val_n).item()
                if vloss < best_val:
                    best_val = vloss
                    best_state = {k: v.cpu().clone() for k, v in vae.state_dict().items()}

            vae.load_state_dict(best_state)
            vae.eval()

            jobs[job_id]["message"] = "VAE trained, running latent-space optimization..."

            # Encode background
            bg_t = torch.FloatTensor(cp_bg).unsqueeze(0)
            bg_n = (bg_t - dmean) / dstd
            with torch.no_grad():
                z_bg = vae.fc_mu(vae.enc(bg_n)).squeeze(0).numpy()

            # Observation index mapping
            obs_indices = []
            for i in range(len(x_obs)):
                dists = (x_bg - x_obs[i])**2 + (y_bg - y_obs[i])**2
                obs_indices.append(np.argmin(dists))
            obs_indices = np.array(obs_indices)
            R_inv = 1.0 / (params.sigma_o**2)

            # Optimize in latent space (same as script: J_b + J_o only)
            def _latent_cost(z):
                zt = torch.FloatTensor(z).unsqueeze(0).requires_grad_(True)
                dec = vae.decode(zt) * dstd + dmean
                cp_at = dec.squeeze(0)[obs_indices]
                J_o = 0.5 * R_inv * torch.sum((cp_at - torch.FloatTensor(cp_obs))**2)
                J_b = 0.5 * torch.sum((zt.squeeze() - torch.FloatTensor(z_bg))**2)
                loss = J_b + J_o
                loss.backward()
                return float(loss.item()), zt.grad.squeeze(0).numpy().copy()

            result_opt = scipy_minimize(_latent_cost, z_bg, jac=True, method='L-BFGS-B',
                                        options={'maxiter': 200, 'ftol': 1e-10})
            with torch.no_grad():
                cp_analysis = (vae.decode(torch.FloatTensor(result_opt.x).unsqueeze(0)) * dstd + dmean).squeeze(0).numpy()

            cp_increment = cp_analysis - cp_bg

            class _LatentResult:
                pass
            da_result = _LatentResult()
            da_result.cp_analysis = cp_analysis
            da_result.cp_increment = cp_increment

        else:
            raise ValueError(f"Unknown algorithm: {params.algorithm}")

        cp_analysis = da_result.cp_analysis
        cp_increment = da_result.cp_increment

        jobs[job_id]["message"] = f"DA completed, computing statistics..."

        # =====================================================================
        # 4. Save results and generate visualizations
        # =====================================================================
        bg_case = bg_file.parent.name if bg_file else "unknown"
        condition_id = f"{bg_case}_{params.algorithm}"
        out_dir = DA_RESULTS_DIR / params.airfoil / condition_id
        out_dir.mkdir(parents=True, exist_ok=True)
        case_id = f"{params.airfoil}/{condition_id}"

        # Save analysis data
        np.savetxt(
            out_dir / "cp_data.csv",
            np.column_stack([x_bg, y_bg, cp_analysis]),
            header="x,y,cp", delimiter=",", comments=""
        )

        # Plot 1: Analysis field
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        upper = y_bg > 0
        lower = y_bg <= 0
        if np.any(upper):
            idx_up = np.argsort(x_bg[upper])
            ax1.plot(x_bg[upper][idx_up], cp_analysis[upper][idx_up], 'b-', lw=2, label='Analysis (Upper)')
            ax1.plot(x_bg[upper][idx_up], cp_bg[upper][idx_up], 'b--', alpha=0.5, label='Background (Upper)')
        if np.any(lower):
            idx_lo = np.argsort(x_bg[lower])
            ax1.plot(x_bg[lower][idx_lo], cp_analysis[lower][idx_lo], 'r-', lw=2, label='Analysis (Lower)')
            ax1.plot(x_bg[lower][idx_lo], cp_bg[lower][idx_lo], 'r--', alpha=0.5, label='Background (Lower)')
        ax1.scatter(x_obs, cp_obs, c='green', s=20, zorder=5, label='Observations')
        ax1.set_xlabel('x/c')
        ax1.set_ylabel('Cp')
        ax1.set_title(f'{params.algorithm.upper()} Analysis — {params.airfoil.upper()}')
        ax1.invert_yaxis()
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        fig1.savefig(out_dir / "cp_distribution.png", dpi=120, bbox_inches='tight')
        plt.close(fig1)

        # Plot 2: Increment
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        if np.any(upper):
            idx_up = np.argsort(x_bg[upper])
            ax2.plot(x_bg[upper][idx_up], cp_increment[upper][idx_up], 'b-o', markersize=2, label='Upper')
        if np.any(lower):
            idx_lo = np.argsort(x_bg[lower])
            ax2.plot(x_bg[lower][idx_lo], cp_increment[lower][idx_lo], 'r-s', markersize=2, label='Lower')
        ax2.axhline(0, color='k', linestyle='--', alpha=0.5)
        ax2.set_xlabel('x/c')
        ax2.set_ylabel('Cp Increment')
        ax2.set_title(f'Analysis Increment — {params.algorithm.upper()}')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        fig2.savefig(out_dir / "increment.png", dpi=120, bbox_inches='tight')
        plt.close(fig2)

        # Plot 3: Comparison
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        cp_ana_at_obs = griddata(
            np.column_stack([x_bg, y_bg]), cp_analysis,
            np.column_stack([x_obs, y_obs]), method='linear'
        )
        ax3.scatter(cp_obs, cp_ana_at_obs, alpha=0.7, label='Analysis vs Obs')
        ax3.plot([-3, 1], [-3, 1], 'k--', label='1:1 line')
        ax3.set_xlabel('Observed Cp')
        ax3.set_ylabel('Analysis Cp')
        ax3.set_title('Observation vs Analysis')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_aspect('equal')
        fig3.savefig(out_dir / "comparison.png", dpi=120, bbox_inches='tight')
        plt.close(fig3)

        # =====================================================================
        # 5. Compute comprehensive statistics
        # =====================================================================
        # Interpolate to observation locations
        cp_bg_at_obs = griddata(
            np.column_stack([x_bg, y_bg]), cp_bg,
            np.column_stack([x_obs, y_obs]), method='linear'
        )

        # Handle NaN values
        valid_mask = ~np.isnan(cp_bg_at_obs) & ~np.isnan(cp_ana_at_obs)
        if np.any(valid_mask):
            rmse_bg = compute_rmse(cp_bg_at_obs[valid_mask], cp_obs[valid_mask])
            rmse_ana = compute_rmse(cp_ana_at_obs[valid_mask], cp_obs[valid_mask])
            corr_bg = compute_correlation(cp_bg_at_obs[valid_mask], cp_obs[valid_mask])
            corr_ana = compute_correlation(cp_ana_at_obs[valid_mask], cp_obs[valid_mask])
        else:
            rmse_bg, rmse_ana = 0.0, 0.0
            corr_bg, corr_ana = 0.0, 0.0

        improvement = (rmse_bg - rmse_ana) / max(rmse_bg, 1e-10) * 100
        mean_increment = float(np.nanmean(cp_increment))
        std_increment = float(np.nanstd(cp_increment))

        # =====================================================================
        # 6. Return results with extended statistics
        # =====================================================================
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["message"] = "Assimilation completed"
        jobs[job_id]["results"] = {
            # Basic info
            "case_id": case_id,
            "result_type": "da",
            "airfoil": params.airfoil,
            "condition_id": condition_id,
            "algorithm": params.algorithm,

            # Run parameters (for frontend display)
            "params": {
                "obs_source": params.obs_source,
                "obs_strategy": params.obs_strategy,
                "obs_fraction": params.obs_fraction,
                "obs_error": params.obs_error,
                "sigma_b": params.sigma_b,
                "sigma_o": params.sigma_o,
                "ensemble_size": params.ensemble_size if params.algorithm in ("enkf", "etkf", "letkf") else None,
                "localization_radius": params.localization_radius if params.algorithm == "letkf" else None,
                # 平滑参数
                "length_scale": params.length_scale,
                "smooth_sigma": params.smooth_sigma,
                "smooth_blend": params.smooth_blend,
                "correlated_perturbations": params.correlated_perturbations,
            },

            # Data statistics
            "cp_min": float(np.nanmin(cp_analysis)),
            "cp_max": float(np.nanmax(cp_analysis)),
            "n_points": len(cp_analysis),
            "n_observations": n_observations,

            # Performance metrics
            "rmse_background": float(rmse_bg) if not np.isnan(rmse_bg) else 0.0,
            "rmse_analysis": float(rmse_ana) if not np.isnan(rmse_ana) else 0.0,
            "improvement": float(improvement) if not np.isnan(improvement) else 0.0,
            "correlation_bg": float(corr_bg) if not np.isnan(corr_bg) else 0.0,
            "correlation_ana": float(corr_ana) if not np.isnan(corr_ana) else 0.0,

            # Increment statistics
            "mean_increment": mean_increment if not np.isnan(mean_increment) else 0.0,
            "std_increment": std_increment if not np.isnan(std_increment) else 0.0,
        }

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["message"] = str(e)
        jobs[job_id]["traceback"] = traceback.format_exc()


# ===========================================================================
# API: Data Assimilation results
# ===========================================================================
@app.get("/api/assimilations")
def list_assimilations() -> JSONResponse:
    """Return hierarchical list of DA results organized by airfoil."""
    import numpy as np

    airfoils = {}
    if DA_RESULTS_DIR.exists():
        for airfoil_dir in sorted(DA_RESULTS_DIR.iterdir()):
            if not airfoil_dir.is_dir() or airfoil_dir.name.startswith('_'):
                continue

            airfoil_name = airfoil_dir.name
            conditions = []

            for cond_dir in sorted(airfoil_dir.iterdir()):
                if not cond_dir.is_dir():
                    continue

                cp_file = cond_dir / "cp_data.csv"
                if cp_file.exists():
                    try:
                        data = np.loadtxt(cp_file, delimiter=",", skiprows=1)
                        cp = data[:, 2]
                        conditions.append({
                            "condition_id": cond_dir.name,
                            "cp_min": float(cp.min()),
                            "cp_max": float(cp.max()),
                            "n_points": len(cp),
                            "has_increment": (cond_dir / "increment.png").exists(),
                            "has_comparison": (cond_dir / "comparison.png").exists(),
                        })
                    except Exception:
                        conditions.append({
                            "condition_id": cond_dir.name,
                            "cp_min": None,
                            "cp_max": None,
                            "n_points": None,
                            "has_increment": False,
                            "has_comparison": False,
                        })

            if conditions:
                airfoils[airfoil_name] = conditions

    return JSONResponse({"airfoils": airfoils})


@app.get("/api/assimilations/{airfoil}/{condition_id}/cp")
def get_assimilation_cp(airfoil: str, condition_id: str) -> FileResponse:
    """Download Cp CSV data for an assimilation result."""
    path = DA_RESULTS_DIR / airfoil / condition_id / "cp_data.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="DA data not found")
    return FileResponse(path, media_type="text/csv", filename=f"{airfoil}_{condition_id}_da.csv")


@app.get("/api/assimilations/{airfoil}/{condition_id}/images/{name}")
def get_assimilation_image(airfoil: str, condition_id: str, name: str) -> FileResponse:
    """Get DA result image."""
    if name not in ("cp_distribution.png", "increment.png", "comparison.png"):
        raise HTTPException(status_code=400, detail="Invalid image name")
    path = DA_RESULTS_DIR / airfoil / condition_id / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path, media_type="image/png")


# ===========================================================================
# Observation Data API
# ===========================================================================

class ObservationUpload(BaseModel):
    airfoil: str
    aoa_deg: float = 0.0
    re: float = 3e6
    ma: float = 0.5
    source: str = "wind_tunnel"
    timestamp: Optional[str] = None
    x: list
    cp: list
    cp_error: Optional[list] = None
    metadata: Optional[dict] = None


@app.post("/api/observations")
def upload_observation(req: ObservationUpload):
    """Upload observation data."""
    import numpy as np

    x = np.array(req.x, dtype=float)
    cp = np.array(req.cp, dtype=float)
    cp_error = np.array(req.cp_error, dtype=float) if req.cp_error else None

    # Validate
    vr = validate_observation(x, cp, cp_error)
    if not vr.is_valid:
        raise HTTPException(status_code=400, detail={"errors": vr.errors, "warnings": vr.warnings})

    # Check airfoil exists
    airfoil_path = DATA_DIR / f"{req.airfoil}.dat"
    if not airfoil_path.exists():
        raise HTTPException(status_code=404, detail=f"Airfoil '{req.airfoil}' not found")

    # Sort by x
    sort_idx = np.argsort(x)
    x = x[sort_idx]
    cp = cp[sort_idx]
    if cp_error is not None:
        cp_error = cp_error[sort_idx]

    # Build observation data
    meta = ObservationMetadata(
        obs_id="",
        airfoil=req.airfoil,
        aoa_deg=req.aoa_deg,
        re=req.re,
        ma=req.ma,
        source=req.source,
        timestamp=req.timestamp or "",
        extra=req.metadata or {},
    )
    obs = ObservationData(metadata=meta, x=x, cp=cp, cp_error=cp_error)
    obs_id = obs_storage.save(obs)

    return {
        "obs_id": obs_id,
        "airfoil": req.airfoil,
        "n_points": len(x),
        "cp_min": float(np.min(cp)),
        "cp_max": float(np.max(cp)),
        "warnings": vr.warnings,
    }


@app.get("/api/observations")
def list_observations():
    """List all observation records grouped by airfoil."""
    return obs_storage.list_all()


@app.get("/api/observations/{airfoil}")
def list_observations_by_airfoil(airfoil: str):
    """List observations for a specific airfoil."""
    return obs_storage.list_by_airfoil(airfoil)


@app.get("/api/observations/{airfoil}/{obs_id}")
def get_observation(airfoil: str, obs_id: str):
    """Get full observation data."""
    obs = obs_storage.load(airfoil, obs_id)
    if obs is None:
        raise HTTPException(status_code=404, detail="Observation not found")
    result = {
        "obs_id": obs.metadata.obs_id,
        "airfoil": obs.metadata.airfoil,
        "aoa_deg": obs.metadata.aoa_deg,
        "re": obs.metadata.re,
        "ma": obs.metadata.ma,
        "source": obs.metadata.source,
        "timestamp": obs.metadata.timestamp,
        "n_points": obs.n_points,
        "x": obs.x.tolist(),
        "cp": obs.cp.tolist(),
    }
    if obs.cp_error is not None:
        result["cp_error"] = obs.cp_error.tolist()
    return result


@app.get("/api/observations/{airfoil}/{obs_id}/cp")
def download_observation_cp(airfoil: str, obs_id: str):
    """Download observation CSV."""
    path = OBS_DIR / airfoil / obs_id / "obs_data.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Observation data not found")
    return FileResponse(path, media_type="text/csv", filename=f"obs_{airfoil}_{obs_id}.csv")


@app.delete("/api/observations/{airfoil}/{obs_id}")
def delete_observation(airfoil: str, obs_id: str):
    """Delete an observation record."""
    ok = obs_storage.delete(airfoil, obs_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Observation not found")
    return {"deleted": True, "obs_id": obs_id}


# ===========================================================================
# WebSocket: Real-time Observation Stream
# ===========================================================================

_ws_clients: set = set()


@app.websocket("/ws/observations")
async def ws_observations(websocket: WebSocket):
    """
    WebSocket endpoint for real-time observation data.

    Accepts JSON messages with observation data.
    Broadcasts received data to all connected clients.
    """
    import numpy as np
    import json as json_lib

    await websocket.accept()
    _ws_clients.add(websocket)
    try:
        while True:
            raw = await websocket.receive_text()
            data = json_lib.loads(raw)

            # Parse and save
            x = np.array(data["x"], dtype=float)
            cp = np.array(data["cp"], dtype=float)
            cp_error = np.array(data["cp_error"], dtype=float) if data.get("cp_error") else None

            vr = validate_observation(x, cp, cp_error)
            if not vr.is_valid:
                await websocket.send_json({"error": vr.errors})
                continue

            meta = ObservationMetadata(
                obs_id="",
                airfoil=data.get("airfoil", "unknown"),
                aoa_deg=data.get("aoa_deg", 0.0),
                re=data.get("re", 3e6),
                ma=data.get("ma", 0.5),
                source=data.get("source", "realtime"),
                extra=data.get("metadata", {}),
            )
            obs = ObservationData(metadata=meta, x=x, cp=cp, cp_error=cp_error)
            obs_id = obs_storage.save(obs)

            response = {
                "type": "observation",
                "obs_id": obs_id,
                "airfoil": meta.airfoil,
                "aoa_deg": meta.aoa_deg,
                "n_points": len(x),
                "cp_min": float(np.min(cp)),
                "cp_max": float(np.max(cp)),
                "x": x.tolist(),
                "cp": cp.tolist(),
                "timestamp": meta.timestamp,
            }

            # Broadcast to all clients
            for client in list(_ws_clients):
                try:
                    await client.send_json(response)
                except Exception:
                    _ws_clients.discard(client)

    except WebSocketDisconnect:
        _ws_clients.discard(websocket)
    except Exception:
        _ws_clients.discard(websocket)
