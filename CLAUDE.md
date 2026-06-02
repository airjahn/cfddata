# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Airfoil Pressure Field Reconstruction Platform** — A web-based platform for airfoil CFD simulation, experimental data visualization, physical model prediction, and data assimilation. The system integrates OpenFOAM CFD, wind tunnel experiments, simplified physical models, and ensemble/variational data assimilation methods.

**Platform URL**: http://localhost:8000

## Architecture

```
core/
  geometry/       → Airfoil loading, normalization, interpolation, validation
    cst.py        → CST parameterization (Bernstein polynomials)
  simulation/     → Mesh generation (meshing.py), case building (build_case.py), solver execution
  prediction/     → Physical model predictions
    panel.py      → Thin airfoil theory (Hess-Smith)
    neural.py     → Neural network surrogate (sklearn MLP)
    deeponet.py   → DeepONet operator learning (R²=0.985)
    pgnnfoil.py   → PGNNfoil GNN for transonic (Ma=0.75)
  obs/            → Observation data receiving and storage
    models.py     → ObservationData, ObservationMetadata
    validation.py → Data validation
    storage.py    → File-based observation storage
  assimilation/   → Standalone DA module with OSSE framework
    osse.py       → Synthetic observation generation
    algorithms.py → 3DVar, EnKF, ETKF, LETKF implementations
    metrics.py    → RMSE, correlation, evaluation functions
  visualization/  → (planned) Cp curve plotting

webapp/
  backend/
    app.py        → FastAPI backend with all APIs
  frontend/
    index.html    → Single-page application with 4 modules

pipeline/
  run_pipeline.py → CLI: load config → build_case → run_solver → output

scripts/
  batch_simulate.py       → Batch CFD simulation for multiple airfoils
  uiuc_airfoil_selector.py → Download and filter airfoils from UIUC database
  migrate_structure.py    → Migrate old flat structure to hierarchical
  run_da_experiments.py   → Run OSSE-based DA experiments
  visualize_da_results.py → Generate DA comparison visualizations
  train_surrogate.py      → Train sklearn MLP surrogate model
  train_surrogate_pinn.py → Train PyTorch PINN with CST features
  train_surrogate_v2.py   → Train DeepONet with data augmentation (best)
  expand_training_data.py → Expand CFD training data with multiple AoA

models/                   → Trained model files
  nn_surrogate.pkl        → sklearn MLP model (R²=0.35)
  nn_surrogate_pinn.pt    → PyTorch PINN model (R²=0.45)
  nn_surrogate_v2.pt      → DeepONet model (R²=0.985, 911 samples, cosine spacing)

configs/          → YAML case configs (airfoil, AoA, Re, Ma, solver)

data/
  airfoils/       → .dat files in UIUC Selig format (152 airfoils)
  experiments/    → Reference Cp data from wind-tunnel experiments
    naca0012_ladson/    → Ladson (NASA TM 100526), Re=3M, Ma=0.3, AoA=0°~8°
    naca4412_pinkerton/ → Pinkerton (NACA TR-563), Re=3.1M, AoA=0°~8°
  observations/   → Uploaded real-time sensor data

runs/             → Full OpenFOAM cases (~50-100MB each)
  {airfoil}/
    {condition_id}/   → e.g., aoa3.86_re3.0e6_ma0.5/

results/          → Extracted results only (~200KB each)
  cfd/            → CFD simulation results
    {airfoil}/
      {condition_id}/
        cp_data.csv
        cp_distribution.png
        pressure_field.png
  pred/           → Physical model predictions
  da/             → Data assimilation results
```

## Web Application Modules

### 1. Simulation Module
- **Function**: Run OpenFOAM CFD simulation via web interface
- **API**: `POST /api/simulate`, `GET /api/jobs/{id}`, `GET /api/results`
- **Features**:
  - Airfoil selection dropdown
  - Parameter input (AoA, Re, Ma)
  - Real-time progress tracking
  - Result visualization (Cp distribution, pressure field)
  - History browser with auto-refresh

### 2. Real Data Module
- **Function**: Browse and visualize wind tunnel experimental data
- **API**: `GET /api/experiments`, `GET /api/experiments/{airfoil}/{case_id}`
- **Features**:
  - Experimental case selection
  - Condition display panel (AoA, Re, facility)
  - Cp distribution plot (SVG-based)
  - Raw data viewer

### 3. Physical Model Module
- **Function**: Quick aerodynamic predictions without full CFD
- **API**: `POST /api/predict`, `POST /api/compare`
- **Models**:
  - **DeepONet** (R²=0.76, default, best accuracy)
  - Panel Method (Hess-Smith, fast but less accurate)
  - XFOIL (viscous panel + BL)
  - Neural Network sklearn (R²=0.35, legacy)
  - XFOIL (placeholder, to be integrated)
- **Features**:
  - Fast prediction (~1s vs ~5min CFD)
  - Model comparison visualization
  - Suitable for optimization loops

### 4. Data Assimilation Module
- **Function**: Fuse CFD/model predictions with observations
- **API**: `POST /api/assimilate`
- **Algorithms**:
  - 3D-Var (variational, implemented)
  - 4D-Var (variational, implemented)
  - ETKF (Ensemble Transform Kalman Filter, implemented)
  - EnKF (Ensemble Kalman Filter, implemented)
  - LETKF (Local ETKF, implemented)
- **Features**:
  - Background field from CFD or model
  - Observation from experiments or sparse sensors
  - Analysis increment visualization
  - RMSE improvement statistics

### 5. Standalone DA Module (core/assimilation/)
- **OSSE Framework**: Observing System Simulation Experiment
  - Generate synthetic observations from CFD "truth"
  - Configurable observation strategies (random, uniform, leading_edge, etc.)
  - Perturbed background generation with bias and spatially correlated noise
- **DA Algorithms** (standalone, configurable):
  - `run_3dvar()`: Optimal interpolation with Kalman gain
  - `run_enkf()`: Ensemble Kalman Filter with perturbed observations
  - `run_etkf()`: Ensemble Transform Kalman Filter (deterministic)
  - `run_letkf()`: Local ETKF with distance-based localization
- **Evaluation Metrics**:
  - RMSE, correlation, bias, MAE
  - Spread-skill ratio for ensemble verification
- **Validated Results** (OSSE experiments):
  - 3DVar: 8-16% RMSE improvement
  - LETKF: 5-7% RMSE improvement (with localization)
  - Best on: e205 (15.8%), fx63137 (15.1%), rae2822 (10.7%)

## Innovation Points

### 1. Web-Based OpenFOAM Integration (Implemented)
- **Innovation**: Web frontend calls OpenFOAM running in WSL via Python subprocess
- **Architecture**: Browser → FastAPI → Python → WSL OpenFOAM
- **Benefit**: No need for users to understand Linux/OpenFOAM commands
- **Technical Detail**: `source bashrc && simpleFoam` executed via `subprocess.run(shell=True, executable='/bin/bash')`

### 2. Multi-Source Data Fusion Platform (Framework Ready)
- **Innovation**: Unified interface for CFD, experiments, models, and assimilation
- **Current Status**: 4-module UI framework complete
- **Next Step**: Deeper integration between modules

### 3. Ensemble Data Assimilation for Airfoil (To Be Refined)
- **Innovation**: Apply meteorological DA methods (ETKF, EnKF) to airfoil Cp reconstruction
- **Current Status**: Basic implementation, ~1% RMSE improvement
- **Challenges**:
  - Observation operator (interpolation between grids)
  - Background error covariance estimation
  - Localization for LETKF
- **Target**: 10-20% RMSE improvement with proper tuning

### 4. Physical Model Integration (Partially Implemented)
- **Innovation**: Hybrid approach combining fast models with CFD accuracy
- **Implemented Models**:
  - Thin Airfoil Theory (analytical Cl, approximate Cp)
  - Neural Network Surrogate (CST + PINN, R²=0.46)
- **Planned Models**:
  - XFOIL (viscous panel + BL)
- **Use Cases**:
  - Real-time optimization
  - Uncertainty quantification
  - Ensemble generation for DA

### 5. CST-Based Neural Network Surrogate (Implemented)
- **Innovation**: Use CST parameterization to reduce airfoil geometry from 200 coordinates to 12 parameters
- **CST (Class Shape Transformation)**:
  - Bernstein polynomial basis functions
  - 5 coefficients for upper surface, 5 for lower surface
  - 2 trailing edge offset parameters
  - Reconstruction RMSE: 0.042
- **Neural Network (PINN)**:
  - Architecture: 15 → 64 → 64 → 100 (PyTorch)
  - Input: CST coefficients (12) + flow conditions (3)
  - Output: Cp distribution (100 points)
  - Test R²: 0.45
- **Physics Constraints (PINN)**:
  - Smoothness loss (penalize non-smooth Cp)
  - Cl consistency with thin airfoil theory
  - Boundary conditions at trailing edge

### 6. DeepONet Operator Learning (Best Performance)
- **Innovation**: Use DeepONet architecture for operator learning (geometry → Cp field)
- **Architecture**:
  - **Branch Network**: Encodes airfoil features → latent vector (64-dim)
  - **Trunk Network**: Encodes x coordinate with Fourier positional encoding → basis functions
  - **Output**: Dot product of branch and trunk outputs
- **Enhanced Features** (41 total):
  - CST coefficients (12)
  - Physics features: max_thickness, max_camber, LE_radius, TE_angle (6)
  - Thickness distribution (10 points)
  - Camber distribution (10 points)
  - Flow conditions: AoA, Re, Ma (3)
- **Data Augmentation**:
  - Airfoil interpolation: create synthetic airfoils by blending pairs
  - Symmetric AoA flip for NACA 00xx airfoils
  - Training samples: 436 → ~1300 with augmentation
- **Performance**: **Test R² = 0.74, RMSE = 0.19** (best result)

### 7. Comprehensive Airfoil Database (Expanded)
- **Status**: 152 airfoils available, 141 with CFD results (436 samples)
- **Sources**: UIUC database (m-selig.ae.illinois.edu)
- **Categories**:
  - NACA 4-digit: naca0009, naca0012, naca4412, naca4415, naca4418, naca1410, naca1412, naca2408-2418, naca6412
  - NACA 5-digit: naca23012, naca23015, naca23018
  - NACA 6-series: naca63206, naca63209, naca63a210, naca64a010, naca64a210, naca65210
  - Eppler: e205, e207, e209-e212, e220-e226, e374, e387, e395-e397
  - Wortmann FX: fx60100, fx60126, fx60157, fx63137, fx63143, fx63145, fx66s171
  - RAE: rae2822, rae5212, rae5213, rae5214, rae5215

## Data Flow

### CFD Simulation Flow
```
User Input → FastAPI → build_case() → run_solver() → postProcess → Results
     ↓           ↓           ↓              ↓             ↓           ↓
  Browser    Python     Gmsh+OF      simpleFoam     sampleDict   PNG+CSV
```

### Data Assimilation Flow
```
Background (CFD)  ──┐
                    ├──→ DA Algorithm ──→ Analysis Field
Observations (Exp) ─┘         ↓
                         Kalman Gain / Gradient Descent
```

## OpenFOAM Simulation Logic

### Overall Pipeline
```
翼型 .dat → 插值200点 → Gmsh .geo → .msh → polyMesh → simpleFoam → Cp数据
   │           │            │          │        │          │          │
 UIUC格式   闭合尾缘     网格脚本    3D网格   OF格式    RANS求解    后处理
```

### 1. Geometry Processing (`core/geometry/`)
```python
airfoil = load_airfoil("naca4412")      # Load from data/airfoils/
airfoil = airfoil.interpolate(200)       # Interpolate to 200 points
airfoil = close_trailing_edge(airfoil)   # Ensure closed trailing edge
```

### 2. Mesh Generation (`core/simulation/meshing.py`)

| Step | Function | Description |
|------|----------|-------------|
| 1 | `generate_geo()` | Write Gmsh script with BSpline airfoil |
| 2 | `run_gmsh()` | Execute `gmsh -3 -format msh2` |
| 3 | `msh_to_foam()` | Convert to polyMesh via `gmshToFoam` |
| 4 | `fix_boundary_types()` | Set airfoil→wall, front/back→empty |

**Mesh Parameters:**
- Airfoil surface: `lc_airfoil = 0.005` (fine)
- Farfield boundary: `lc_far = 1.0` (coarse)
- Domain size: `[-20, 21] × [-20, 20]` (20 chord lengths)
- Extrusion: `z = 0.01` (single layer for 2D)

### 3. Case Structure (`build_case.py`)
```
case_dir/
├── 0/                      # Boundary conditions
│   ├── p                   # Pressure (freestreamPressure)
│   ├── U                   # Velocity (freestreamVelocity)
│   ├── nuTilda             # SA turbulence variable
│   └── nut                 # Turbulent viscosity (wall function)
├── constant/
│   ├── polyMesh/           # Mesh files
│   ├── transportProperties # nu = 1e-5
│   └── momentumTransport   # Spalart-Allmaras model
├── system/
│   ├── controlDict         # 500 iterations, convergence 1e-5
│   ├── fvSchemes           # steadyState, linearUpwind
│   └── fvSolution          # SIMPLE, GAMG solver
└── airfoil.geo/.msh        # Gmsh files
```

### 4. Physical Parameters
```python
nu = 1e-5                      # Kinematic viscosity (fixed)
U_inf = Re * nu / chord        # chord=1, so U = Re * 1e-5
                               # Re=3e6 → U=30 m/s
Ux = U_inf * cos(AoA)
Uy = U_inf * sin(AoA)
nuTilda_freestream = 3 * nu    # SA model freestream value
```

### 5. Solver Execution (`run_solver.py`)
```bash
cd case_dir && simpleFoam      # Direct solver call
# or
cd case_dir && ./Allrun        # If Allrun script exists
```

### 6. Post-processing (`batch_simulate.py`)
```python
# 1. Write sampleDict for surface extraction
# 2. postProcess -func sampleDict -latestTime
# 3. Read p_airfoilPatch.raw
# 4. Compute Cp = p / (0.5 * U_inf^2)
# 5. Save cp_data.csv and plots
```

### Key Solver Settings

| Parameter | Value | Description |
|-----------|-------|-------------|
| Turbulence Model | Spalart-Allmaras | Single-equation RANS |
| Solver | simpleFoam | Steady incompressible SIMPLE |
| Max Iterations | 500 | Usually converges in 100-200 |
| Convergence | 1e-5 | Residual threshold |
| Pressure Relaxation | 0.3 | Under-relaxation factor |
| Velocity Relaxation | 0.7 | Under-relaxation factor |

## Commands

### Start Web Server
```bash
conda activate cfdenv
cd /home/air/cfddata/webapp
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

### Run CLI Pipeline
```bash
conda activate cfdenv
python pipeline/run_pipeline.py --config configs/case001.yaml
```

### Run Batch Simulation (50 airfoils)
```bash
conda activate cfdenv
cd /home/air/cfddata
python scripts/batch_simulate.py  # Full batch, ~8-10 hours
python scripts/batch_simulate.py --airfoils naca0012,rae2822  # Specific airfoils
python scripts/batch_simulate.py --dry-run  # Preview only
```

### Download/Filter Airfoils from UIUC
```bash
conda activate cfdenv
python scripts/uiuc_airfoil_selector.py --analyze-only  # Analyze existing
python scripts/uiuc_airfoil_selector.py --target 50     # Download to reach 50
```

### Run DA Experiments (OSSE)
```bash
conda activate cfdenv
cd /home/air/cfddata

# Run experiments on multiple airfoils
python scripts/run_da_experiments.py --airfoils naca0012,naca2412,rae2822

# Run with different observation strategies
python scripts/run_da_experiments.py --airfoils naca0012 --strategies random,uniform,leading_edge

# Run sensitivity study
python scripts/run_da_experiments.py --airfoils naca0012 --sensitivity obs_fraction

# Generate visualizations
python scripts/visualize_da_results.py --airfoils naca0012,naca2412,rae2822,e205,fx63137
```

### Test APIs (bypass proxy)
```bash
# List airfoils
curl --noproxy '*' http://localhost:8000/api/airfoils

# Run simulation
curl --noproxy '*' -X POST http://localhost:8000/api/simulate \
  -H "Content-Type: application/json" \
  -d '{"airfoil":"naca4412","aoa_deg":4.0,"re":3000000,"ma":0.15}'

# Run prediction
curl --noproxy '*' -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"airfoil":"naca4412","model_type":"panel","aoa_deg":4.0,"re":3000000}'

# Run assimilation
curl --noproxy '*' -X POST http://localhost:8000/api/assimilate \
  -H "Content-Type: application/json" \
  -d '{"airfoil":"naca4412","algorithm":"etkf","obs_source":"experiment"}'
```

## Next Development Steps

### Phase 1: Data Foundation ✅ MOSTLY COMPLETED
1. **Expand Airfoil Database** ✅ COMPLETED
   - 152 airfoils collected from UIUC database
   - Includes NACA 4/5/6-digit, Eppler, Wortmann FX, RAE, etc.
   - All validated with geometry analysis

2. **Run Batch CFD Simulations** ✅ COMPLETED
   - 140 airfoils with CFD results (436 samples total)
   - 50 airfoils with full 7-AoA coverage
   - 83 airfoils with single AoA (需扩展)
   - Results: `results/cfd/{airfoil}/{condition_id}/`

3. **Expand Multi-AoA Coverage** 🔄 IN PROGRESS
   - 目标：为83个单条件翼型补充6个AoA
   - 预计：498个新仿真，7-8小时
   - 命令：`python scripts/expand_training_data.py`

4. **Validate CFD Against Experiments** ⏳ PENDING
   - Run CFD for experimental conditions
   - Quantify CFD error statistics

### Phase 2: Physical Model Integration ✅ MOSTLY COMPLETED
1. **Neural Network Surrogate** ✅ COMPLETED
   - DeepONet架构，R²=0.74
   - CST参数化 + 增强物理特征
   - 数据增强（翼型插值）
   - Model: `models/nn_surrogate_v2.pt`

2. **Integrate DeepONet to Webapp** 🔄 NEXT PRIORITY
   - 将DeepONet集成到Physical Model模块
   - 添加模型选择下拉菜单
   - 实时预测Cp分布

3. **Model Comparison Dashboard** ✅ COMPLETED
   - `/api/compare` endpoint
   - Side-by-side visualization
   - Error metrics display

4. **XFOIL Integration** ⏳ OPTIONAL
   - Lower priority given DeepONet performance

### Phase 3: Data Assimilation Refinement (Priority: Medium)
1. **Improve Observation Operator**
   - Better interpolation (RBF, kriging)
   - Handle different grid resolutions
   - Support sparse sensor configurations

2. **Background Error Covariance**
   - Estimate from CFD ensemble
   - Implement NMC method
   - Correlation length scale tuning

3. **Localization for LETKF**
   - Distance-based localization
   - Adaptive localization radius
   - Cross-validation for parameters

4. **Hybrid DA Methods**
   - 3D-Var + EnKF hybrid
   - 4D-Var with adjoint (if feasible)

### Phase 4: Advanced Features (Priority: Low)
1. **Optimization Module**
   - Airfoil shape optimization
   - Adjoint-based or surrogate-based
   - Multi-objective (Cl/Cd, robustness)

2. **Uncertainty Quantification**
   - Monte Carlo sampling
   - Polynomial chaos expansion
   - Confidence intervals on predictions

3. **Real-Time Monitoring**
   - WebSocket for live updates
   - Residual convergence plots
   - Field snapshots during simulation

## Environment

- **OS**: WSL2 (Ubuntu) on Windows
- **OpenFOAM 8**: `/home/air/OpenFOAM/OpenFOAM-8/`
- **Gmsh 4.14**: `/usr/local/bin/gmsh`
- **Python**: Miniconda, `cfdenv` environment
- **Key Packages**: numpy, scipy, matplotlib, fastapi, uvicorn, pydantic

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/airfoils` | GET | List available airfoils |
| `/api/simulate` | POST | Submit CFD simulation job |
| `/api/predict` | POST | Submit prediction job |
| `/api/assimilate` | POST | Submit DA job |
| `/api/jobs/{id}` | GET | Check job status |
| `/api/results` | GET | List historical results |
| `/api/results/{id}/cp` | GET | Download Cp CSV |
| `/api/results/{id}/images/{name}` | GET | Get result image |
| `/api/experiments` | GET | List all experiments |
| `/api/experiments/{airfoil}` | GET | List experiments for airfoil |
| `/api/experiments/{airfoil}/{case}` | GET | Get experiment data |

## Validated Results

**NACA 4412 at AoA=4°, Re=3×10⁶**:
- CFD (simpleFoam + SA): Cp_min=-1.44, Cp_max=0.94
- Experiment (Coles & Wadcock): AoA=13.87°, Re=1.52M (different conditions)
- Panel Method: Cp_min=-34 (needs refinement)
- DA (3D-Var): RMSE improved 1.08%

## Development Progress

### Session 2025-02-14: Directory Reorganization & Airfoil Expansion

**Completed:**
1. **Directory Structure Redesign**
   - Separated `runs/` (full OpenFOAM cases ~50-100MB) from `results/` (extracted data ~200KB)
   - Hierarchical organization: `{airfoil}/{condition_id}/`
   - Condition ID format: `aoa{angle}_re{reynolds}_ma{mach}` (e.g., `aoa3.86_re3.0e6_ma0.5`)
   - Created `migrate_structure.py` to migrate old flat structure

2. **Backend API Updates**
   - Added `CFD_RESULTS_DIR`, `PRED_RESULTS_DIR`, `DA_RESULTS_DIR` constants
   - Added `make_condition_id()` function for consistent naming
   - New hierarchical endpoints:
     - `GET /api/simulations` → list all CFD results
     - `GET /api/simulations/{airfoil}` → list conditions for airfoil
     - `GET /api/predictions`, `GET /api/assimilations` → similar structure
   - Updated `_run_simulation`, `_run_prediction`, `_run_assimilation` to use new paths

3. **Duplicate Airfoil Cleanup**
   - Removed `n0012.dat` (duplicate of `naca0012`)
   - Removed `n0009sm.dat` (duplicate of `naca0009`)
   - Verified via MD5 hash comparison

4. **Airfoil Library Expansion**
   - Created `scripts/uiuc_airfoil_selector.py` for automated download and filtering
   - Downloaded 50 airfoils from UIUC database
   - Selection criteria: points > 30, thickness 6-18%, camber < 8%
   - All airfoils validated with `load_airfoil()` and `analyze_airfoil()`

5. **Batch Simulation**
   - Created `scripts/batch_simulate.py` for batch CFD runs
   - Tested on 8 airfoils: 7 succeeded, 1 failed (e387 - numerical instability)
   - Results stored in `results/cfd/{airfoil}/{condition_id}/`

**Key Files Modified:**
- `webapp/backend/app.py` - API updates
- `webapp/frontend/index.html` - Frontend path updates
- `scripts/batch_simulate.py` - Batch simulation (with timeout support)
- `scripts/uiuc_airfoil_selector.py` - Airfoil download/filter
- `scripts/migrate_structure.py` - Directory migration

### Session 2025-02-18: Batch CFD Simulation Complete

**Final Statistics:**
- Airfoil database: 121 total
- CFD completed: **107** (88.4% success rate)
- Failed/blacklisted: 15
- Condition: AoA=3.86°, Re=3×10⁶, Ma=0.5

**Completed:**
1. **Airfoil expansion** — Downloaded 71 new airfoils from UIUC database
2. **Batch CFD simulation** — 107 airfoils successfully simulated
3. **Selection criteria update** — Stricter filters (min 55 pts, 8-18% thickness, <6% camber)
4. **Blacklist management** — 15 problematic airfoils identified and excluded

**Results location:** `results/cfd/{airfoil}/aoa3.86_re3.0e6_ma0.5/`
**Detailed report:** `results/cfd/README.md`

### Session 2025-02-28: Data Assimilation OSSE Framework

**Completed:**
1. **Standalone DA Module** (`core/assimilation/`)
   - `osse.py`: OSSE framework with synthetic observation generation
   - `algorithms.py`: 3DVar, EnKF, ETKF, LETKF implementations
   - `metrics.py`: RMSE, correlation, evaluation functions

2. **Observation Strategies**
   - RANDOM: Random sampling
   - UNIFORM: Uniform spacing in x
   - LEADING_EDGE: Dense near x=0
   - TRAILING_EDGE: Dense near x=1
   - UPPER/LOWER_SURFACE: Single surface only
   - SPARSE/DENSE: 10%/50% of points

3. **DA Experiment Scripts**
   - `scripts/run_da_experiments.py`: Batch OSSE experiments
   - `scripts/visualize_da_results.py`: Generate comparison plots

4. **Validated Results** (5 airfoils tested):
   | Airfoil | Best Algorithm | Improvement |
   |---------|---------------|-------------|
   | e205 | 3DVar | +15.8% |
   | fx63137 | 3DVar | +15.1% |
   | rae2822 | 3DVar | +10.7% |
   | naca2412 | 3DVar | +10.6% |
   | naca0012 | 3DVar | +8.4% |

**Key Findings:**
- 3DVar consistently outperforms ensemble methods with current settings
- LETKF shows 5-7% improvement with proper localization (radius=0.15)
- EnKF/ETKF sensitive to ensemble perturbation std (sigma_b)
- Optimal parameters: obs_fraction=0.4, obs_error=0.05, bg_noise=0.2

**Results location:** `results/da/visualizations/`

### Session 2025-03-01: DA Module Frontend/Backend Integration

**Completed:**
1. **Backend API Enhancement** (`webapp/backend/app.py`)
   - Extended `AssimilationRequest` model with 10+ new parameters:
     - `obs_strategy`: random, uniform, leading_edge, trailing_edge
     - `obs_fraction`: 0.1-0.5 observation sampling ratio
     - `obs_error`: observation noise level
     - `sigma_b`, `sigma_o`: background/observation error std
     - `localization_radius`: LETKF localization parameter
     - `inflation`: ensemble inflation factor
   - Rewrote `_run_assimilation()` to integrate `core.assimilation` module
   - Extended response with full statistics: RMSE, correlation, n_observations, mean_increment

2. **Frontend UI Overhaul** (`webapp/frontend/index.html`)
   - Added sub-navigation: "Run New" / "Browse Results"
   - New parameter controls:
     - Algorithm selection with 4D-Var disabled (Coming Soon)
     - Observation source: experiment / synthetic (OSSE)
     - Slider controls for obs_fraction, obs_error, sigma_b, localization_radius
   - Condition panel showing run configuration
   - Extended statistics display (6 stat-boxes)
   - DA history browser sub-page

3. **CSS Styling**
   - `.condition-grid`: 4-column layout for conditions
   - `.slider-row`: range input with value display
   - `.stat-box.highlight`: accent color for improvement stat
   - `.da-subpage`: sub-page visibility control

**New API Parameters:**
```python
class AssimilationRequest(BaseModel):
    airfoil: str
    algorithm: str = "3dvar"  # 3dvar, enkf, etkf, letkf
    obs_source: str = "synthetic"  # experiment, synthetic
    obs_strategy: str = "random"
    obs_fraction: float = 0.3
    obs_error: float = 0.05
    sigma_b: float = 0.2
    sigma_o: float = 0.1
    ensemble_size: int = 50
    inflation: float = 1.0
    localization_radius: float = 0.15
    seed: int = 42
```

**Frontend Features:**
- Real-time slider value updates
- Algorithm-specific parameter visibility (LETKF shows localization)
- Obs source toggle (synthetic shows OSSE params)
- Browse historical DA results with condition selection

**Files Modified:**
- `webapp/backend/app.py`: ~200 lines changed
- `webapp/frontend/index.html`: ~400 lines changed/added

### Session 2025-03-19: Neural Network Surrogate with CST Parameterization

**Objective:** Improve neural network surrogate model for Cp prediction using CST geometry parameterization and physics-informed training.

**Problem Analysis:**
- Original MLP with raw coordinates (203 features) achieved only R² = 0.35 on unseen airfoils
- Data leakage issue identified: random split caused artificially high R² (0.39)
- Fixed with group-based split by airfoil (all conditions for an airfoil in same set)

**Completed:**

1. **CST Parameterization Module** (`core/geometry/cst.py`)
   - Class Shape Transformation using Bernstein polynomials
   - Reduces airfoil geometry from ~200 coordinates to 12 parameters:
     - Upper surface: 5 CST coefficients
     - Lower surface: 5 CST coefficients
     - Trailing edge offset: 2 parameters
   - Key functions:
     - `airfoil_to_cst()`: Convert coordinates to CST parameters
     - `cst_to_airfoil()`: Reconstruct airfoil from CST
     - `get_cst_features()`: Extract feature vector for ML
   - Reconstruction RMSE: 0.042 (acceptable)

2. **PINN Training Script** (`scripts/train_surrogate_pinn.py`)
   - PyTorch-based neural network with physics constraints
   - Physics loss components:
     - Smoothness: penalize non-smooth Cp distributions
     - Cl consistency: match thin airfoil theory estimate
     - Boundary conditions: TE Cp constraints
   - Features: CST(12) + conditions(3) = 15 features (vs 203 original)

3. **Training Data Expansion** (`scripts/expand_training_data.py`)
   - Expanded from single AoA to 6 conditions: [-2°, 0°, 2°, 4°, 6°, 8°]
   - Total samples: 107 → 408 (50 airfoils × 6+ conditions)
   - Batch CFD simulation with automatic retry

4. **Model Comparison API** (`webapp/backend/app.py`)
   - New endpoint: `POST /api/compare`
   - Runs multiple models (CFD, Panel, Neural) simultaneously
   - Generates comparison visualization

**Performance Comparison:**

| Method | Features | Samples | Test R² | Test RMSE |
|--------|----------|---------|---------|-----------|
| sklearn MLP (coordinates) | 203 | 436 | 0.35 | 0.31 |
| CST + PINN | 15 | 436 | 0.45 | 0.28 |
| DeepONet (v1) | 41 | 436 | 0.74 | 0.19 |
| **DeepONet (v2, current)** | 41 | **911** | **0.76** | **0.16** |

**Key Findings:**
- CST parameterization reduces overfitting significantly
- DeepONet architecture captures operator mapping better than MLP
- Data augmentation (airfoil interpolation) crucial for generalization
- Enhanced physics features (thickness/camber distributions) improve accuracy

**Model Files:**
- `models/nn_surrogate.pkl`: sklearn MLP (basic, R²=0.35)
- `models/nn_surrogate_pinn.pt`: PyTorch PINN with CST (R²=0.45)
- `models/nn_surrogate_v2.pt`: **DeepONet (best, R²=0.74)**

**New Dependencies:**
- PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cpu`

**Files Created/Modified:**
- `core/geometry/cst.py` - CST parameterization module (NEW)
- `scripts/train_surrogate.py` - sklearn MLP training
- `scripts/train_surrogate_pinn.py` - PINN training script (NEW)
- `scripts/train_surrogate_v2.py` - **DeepONet training (NEW, best)**
- `scripts/expand_training_data.py` - Multi-AoA CFD expansion (NEW)
- `webapp/backend/app.py` - Added /api/compare endpoint

**Results Location:**
- sklearn training: `results/nn_training/`
- PINN training: `results/nn_training_pinn/`
- DeepONet training: `results/nn_training_v2/`

### Session 2025-03-21: DeepONet Webapp Integration & Data Expansion

**Completed:**

1. **DeepONet Webapp Integration** (`core/prediction/deeponet.py`)
   - Created `DeepONetModel` class implementing `PredictionModel` interface
   - Loads pre-trained model from `models/nn_surrogate_v2.pt`
   - Feature extraction: CST(12) + physics(6) + distributions(20) + conditions(3) = 41 features
   - Added to webapp as default prediction model

2. **Frontend Update** (`webapp/frontend/index.html`)
   - DeepONet now default option in Physical Model module
   - Model selector: DeepONet (R²=0.76) > Panel > XFOIL > Neural (sklearn)

3. **Backend Update** (`webapp/backend/app.py`)
   - Added `DeepONetModel` import and handler
   - Added `ma` parameter to `PredictionRequest` model
   - Updated model comparison to include DeepONet

4. **CFD Data Expansion** (`scripts/expand_training_data.py`)
   - Expanded 134 airfoils with multiple AoA conditions
   - Total samples: 436 → **911** (+109%)
   - All airfoils now have 6-8 AoA conditions

5. **DeepONet Retraining**
   - Larger network: hidden=[128,128], latent_dim=128
   - 911 samples with 2731 augmented
   - Results: R² = 0.76, RMSE = 0.16

**Key Files Modified:**
- `core/prediction/deeponet.py` - NEW: DeepONet wrapper class
- `core/prediction/__init__.py` - Added DeepONetModel export
- `webapp/backend/app.py` - DeepONet integration
- `webapp/frontend/index.html` - UI update
- `models/nn_surrogate_v2.pt` - Retrained model

**Performance:**
| Metric | Before | After |
|--------|--------|-------|
| CFD Samples | 436 | 911 |
| Test R² | 0.74 | 0.76 |
| Test RMSE | 0.19 | 0.16 |
| Parameters | 14,596 | 44,100 |

### Session 2026-03-27~31: Observation API, PGNNfoil, Model Validation, DA Innovation

**Completed:**

1. **实时观测数据接口** (`core/obs/`)
   - REST API: `POST/GET/DELETE /api/observations` — 上传、浏览、删除观测数据
   - WebSocket: `WS /ws/observations` — 实时流式接收传感器数据
   - Mock传感器脚本: `scripts/mock_sensor.py` (REST + WS两种模式)
   - 前端UI: Upload/Browse/Real-time Monitor 三个子页面
   - 数据存储: `data/observations/{airfoil}/{obs_id}/`

2. **DeepONet模型改进** (R²: 0.76 → **0.985**)
   - 上下表面分开预测: 输出200点 (100 upper + 100 lower)
   - 余弦间距采样: 前缘点数增加3倍 (5→15 at x<0.05)
   - 实验验证: vs Ladson (NACA 0012) 和 Pinkerton (NACA 4412) 风洞数据
   - 实验数据下载: ASPIRE Database (GitHub)
   - 验证RMSE: 改进前0.25 → 改进后 **0.15** (-41%)

3. **PGNNfoil集成** (`core/prediction/pgnnfoil.py`)
   - 模型: GNN_Direct (hidden=128, layers=6), 221,828参数
   - 条件: NACA 0012, Ma=0.75, 俯仰振荡 (amp 1°-5°)
   - 三种模式: Fast(单步~3s), Rollout(多步~15s), Hybrid(+OpenFOAM校正)
   - 前端: 振幅选择、模式切换、Rollout结果展示
   - API: `POST /api/pgnnfoil/rollout`

4. **CFD参考线Bug修复**
   - 修复: Physical Model的CFD参考线现在匹配最近AoA (之前取第一个文件)
   - PGNNfoil: 使用数据集ground truth替代不匹配的Ma=0.5 CFD

5. **DA创新: 隐空间3D-Var via VAE** ⭐
   - VAE: 200→64→32→10维隐空间, 重构RMSE=0.065
   - 在10维隐空间优化3DVar代价函数 (L-BFGS-B + autograd)
   - **结果: 平均RMSE改进 +70.9%** (vs 标准3DVar +2.9%)
   - 5个翼型验证: 61%~84% RMSE改进
   - 脚本: `scripts/test_da_latent_3dvar.py`
   - 结果图: `results/validation/da_latent_3dvar_*.png`

**新增文件：**
```
core/obs/                     → 观测数据模块 (models, validation, storage)
core/prediction/pgnnfoil.py   → PGNNfoil模型wrapper
scripts/mock_sensor.py        → Mock传感器数据生成器
scripts/validate_model.py     → DeepONet vs CFD/实验验证
scripts/test_da_deeponet_B.py → DA实验: DeepONet学习B矩阵 (效果不佳)
scripts/test_da_latent_3dvar.py → DA实验: 隐空间3DVar (效果显著)
data/experiments/naca0012_ladson/  → Ladson实验数据 (Re=3M, Ma=0.3)
data/experiments/naca4412_pinkerton/ → Pinkerton实验数据 (Re=3.1M)
```

**DA创新实验对比：**

| 方法 | 平均RMSE改进 | 可行性 |
|------|-------------|--------|
| DeepONet学习B矩阵 | -1.6% (失败) | 协方差结构不匹配 |
| 多保真度EnKF (MF-EnKF) | +3.5% | 有效但改进小 |
| DeepONet-only EnKF | +4.6% | 略优于MF |
| **隐空间3DVar (VAE)** | **+70.9%** ⭐ | 显著优于所有方法 |

**结果图片索引：**

```
results/thesis_figures/                          → 论文用图 (可直接插入)
  fig_deeponet_vs_cfd.png                        → 9工况DeepONet vs CFD, 标注RMSE+R²
  fig_deeponet_vs_experiment.png                 → NACA0012(Ladson)+NACA4412(Pinkerton) vs DeepONet
  fig_latent_3dvar_comparison.png                → 5翼型×3列: 上表面Cp/下表面Cp/误差
  fig_summary_bar_charts.png                     → DA改进率柱状图 + 模型演进R²柱状图

results/validation/                              → 实验验证图
  da_latent_3dvar_comparison.png                 → 隐空间3DVar vs 标准3DVar (5翼型详细)
  da_latent_3dvar_summary.png                    → 隐空间3DVar改进率柱状图
  da_deeponet_B_comparison.png                   → DeepONet B矩阵实验 (对比图)
  da_deeponet_B_summary.png                      → DeepONet B矩阵柱状图
  da_multifidelity_enkf_summary.png              → 多保真度EnKF 3方法柱状图
  naca0012_exp_v2.png                            → NACA0012 5个AoA实验对比
  naca4412_exp_v2.png                            → NACA4412 4个AoA实验对比
  deeponet_vs_cfd.png                            → DeepONet vs CFD (9工况早期版)
  exp_vs_model_comparison.png                    → 模型 vs 旧实验数据 (高AoA/跨音速)
  pgnnfoil_hybrid_comparison.png                 → PGNNfoil 4种模式RMSE对比
  pgnnfoil_accuracy_animation.gif                → PGNNfoil预测 vs 真值动画 (30帧)
  pgnnfoil_nn_vs_hybrid.gif                      → Pure NN vs Hybrid动态对比 (30帧)

results/nn_training_v2/                          → DeepONet训练结果图
  scatter_deeponet.png                           → 预测 vs CFD 散点图
  examples_deeponet.png                          → 6个样例Cp分布对比
```

**图片查看方式 (WSL→Windows):**
```bash
explorer.exe results/thesis_figures/
explorer.exe results/validation/
```

### Current Data Status (2026-03-31)

**系统能力总览：**

| 模块 | 功能 | 状态 |
|------|------|------|
| Simulation | OpenFOAM CFD仿真 | ✅ 911样本 |
| Physical Model - DeepONet | 亚音速Cp预测 (R²=0.985) | ✅ |
| Physical Model - PGNNfoil | 跨音速GNN预测 (Ma=0.75) | ✅ |
| Physical Model - Panel | 势流面元法 | ✅ |
| Real Data - Experiments | 风洞实验浏览 | ✅ |
| Real Data - Observations | 实时传感器数据接收 | ✅ |
| Data Assimilation - Standard | 3DVar, EnKF, ETKF, LETKF | ✅ |
| Data Assimilation - Latent | 隐空间3DVar (VAE) | ✅ +70.9% |

### Next Steps (Priority Order)

1. ~~**集成DeepONet到Webapp**~~ ✅ COMPLETED
2. ~~**扩展多AoA仿真**~~ ✅ COMPLETED
3. ~~**实验数据验证**~~ ✅ COMPLETED (Ladson + Pinkerton)
4. ~~**DA创新验证**~~ ✅ COMPLETED (隐空间3DVar)
5. **论文撰写** [HIGH - NEXT]
   - 更新Chapter 5 (软件实现) 的数据和截图
   - 添加隐空间3DVar到Chapter 4
   - 更新附录C (API接口清单)
6. **PGNNfoil扩展** [MEDIUM]
   - 扩展到其他翼型 (需重新训练)
   - 添加不同Ma条件

---

## Airfoil Selection Criteria

When selecting airfoils for CFD simulation, apply these filters to avoid mesh generation failures:

```python
# Recommended criteria for uiuc_airfoil_selector.py
SELECTION_CRITERIA = {
    "min_points": 55,        # Minimum geometry points (was 30)
    "min_thickness": 0.08,   # 8% minimum thickness
    "max_thickness": 0.18,   # 18% maximum thickness
    "max_camber": 0.06,      # 6% maximum camber
}

# Airfoil series to avoid (complex geometry, mesh issues)
EXCLUDE_PATTERNS = [
    "naca63",   # 6-series: complex LE geometry
    "naca64",   # 6-series
    "naca65",   # 6-series
]

# Known problematic airfoils
BLACKLIST = ["e221", "e387", "naca23012", "naca63206", "naca63a210", "naca6412"]
```

### Risk Factors for CFD Failure

| Risk Factor | Description | Mitigation |
|-------------|-------------|------------|
| Thin airfoil (< 8%) | Mesh quality issues, numerical instability | Exclude or increase mesh density |
| Low point count (< 55) | Gmsh interpolation difficulties | Interpolate to 100+ points |
| 6-series NACA | Complex leading edge geometry | Avoid or use finer mesh |
| 5-digit NACA | Sharp leading edge radius changes | Use adaptive meshing |
| High camber (> 6%) | Solver convergence issues | Reduce relaxation factors |

---

## Coding Conventions

- Python: 4-space indentation, type hints, docstrings
- API: RESTful, JSON responses, background tasks for long jobs
- Frontend: Vanilla JS, CSS variables, no framework dependencies
- OpenFOAM: Standard directory structure (0/, constant/, system/)
