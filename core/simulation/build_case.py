"""Build a complete OpenFOAM case from an airfoil .dat and YAML config.

Flow:
    1. Create case directory structure  (0/, constant/, system/)
    2. Generate mesh                    (.dat → .geo → .msh → polyMesh)
    3. Write boundary conditions        (0/p, U, nuTilda, nut)
    4. Write physical properties        (constant/)
    5. Write solver settings            (system/)
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path
from textwrap import dedent

from core.geometry.airfoil import Airfoil, load_airfoil, close_trailing_edge
from core.simulation.meshing import generate_mesh

# ---------------------------------------------------------------------------
# OpenFOAM file header
# ---------------------------------------------------------------------------
_HEADER = """\
/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  8
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
"""


def _foam_file(cls: str, obj: str, loc: str = "") -> str:
    loc_line = f'    location    "{loc}";\n' if loc else ""
    return (
        _HEADER
        + "FoamFile\n{\n"
        + "    version     2.0;\n"
        + "    format      ascii;\n"
        + f"    class       {cls};\n"
        + loc_line
        + f"    object      {obj};\n"
        + "}\n"
        + "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n\n"
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def build_case(cfg: dict) -> str:
    """Build a complete OpenFOAM case from config.

    Config keys used::

        case.airfoil    – airfoil name or .dat path
        case.aoa_deg    – angle of attack in degrees
        case.re         – Reynolds number
        case.ma         – Mach number (used only for metadata)
        case.solver     – OpenFOAM solver name (default: simpleFoam)
        simulation.run_root – parent directory for case folders
        case.case_id    – subdirectory name under run_root
        output.save_dir – where results will be saved

    Returns:
        Absolute path to the created case directory.
    """
    c = cfg["case"]
    run_root = Path(cfg["simulation"]["run_root"])
    case_id = c["case_id"]
    case_dir = run_root / case_id

    # Clean & create directory skeleton
    if case_dir.exists():
        shutil.rmtree(case_dir)
    for sub in ("0", "constant", "system"):
        (case_dir / sub).mkdir(parents=True, exist_ok=True)

    # --- Derived quantities ---
    aoa_rad = math.radians(c["aoa_deg"])
    re = float(c["re"])
    # U_inf * chord / nu = Re  →  with chord=1, nu=1e-5 → U = Re * nu
    nu = 1e-5
    u_inf = re * nu  # e.g. Re=3e6 → U=30 m/s
    ux = u_inf * math.cos(aoa_rad)
    uy = u_inf * math.sin(aoa_rad)

    # SA turbulence: nuTilda_freestream ~ 3-5 * nu
    nu_tilda_fs = 3.0 * nu

    solver = c.get("solver", "simpleFoam")

    # --- Write solver/constant files first (gmshToFoam needs controlDict) ---
    _write_system(case_dir, solver)
    _write_constant(case_dir, nu)

    # --- Load airfoil & generate mesh ---
    airfoil = load_airfoil(c["airfoil"])
    airfoil = close_trailing_edge(airfoil.interpolate(200))
    generate_mesh(airfoil, case_dir)

    # --- Write BCs and metadata ---
    _write_bcs(case_dir, ux, uy, nu_tilda_fs)
    _write_metadata(case_dir, cfg)

    return str(case_dir.resolve())


# ---------------------------------------------------------------------------
# Boundary conditions  (0/)
# ---------------------------------------------------------------------------

def _write_bcs(case_dir: Path, ux: float, uy: float, nu_tilda_fs: float) -> None:
    d = case_dir / "0"

    # --- p ---
    (d / "p").write_text(
        _foam_file("volScalarField", "p")
        + dedent(f"""\
        dimensions      [0 2 -2 0 0 0 0];

        internalField   uniform 0;

        boundaryField
        {{
            airfoil
            {{
                type            zeroGradient;
            }}
            farfield
            {{
                type            freestreamPressure;
                freestreamValue uniform 0;
            }}
            front
            {{
                type            empty;
            }}
            back
            {{
                type            empty;
            }}
        }}
        """)
    )

    # --- U ---
    (d / "U").write_text(
        _foam_file("volVectorField", "U")
        + dedent(f"""\
        dimensions      [0 1 -1 0 0 0 0];

        internalField   uniform ({ux:.6f} {uy:.6f} 0);

        boundaryField
        {{
            airfoil
            {{
                type            fixedValue;
                value           uniform (0 0 0);
            }}
            farfield
            {{
                type            freestreamVelocity;
                freestreamValue uniform ({ux:.6f} {uy:.6f} 0);
            }}
            front
            {{
                type            empty;
            }}
            back
            {{
                type            empty;
            }}
        }}
        """)
    )

    # --- nuTilda  (Spalart-Allmaras) ---
    (d / "nuTilda").write_text(
        _foam_file("volScalarField", "nuTilda")
        + dedent(f"""\
        dimensions      [0 2 -1 0 0 0 0];

        internalField   uniform {nu_tilda_fs:.6e};

        boundaryField
        {{
            airfoil
            {{
                type            fixedValue;
                value           uniform 0;
            }}
            farfield
            {{
                type            freestream;
                freestreamValue uniform {nu_tilda_fs:.6e};
            }}
            front
            {{
                type            empty;
            }}
            back
            {{
                type            empty;
            }}
        }}
        """)
    )

    # --- nut ---
    (d / "nut").write_text(
        _foam_file("volScalarField", "nut")
        + dedent(f"""\
        dimensions      [0 2 -1 0 0 0 0];

        internalField   uniform 0;

        boundaryField
        {{
            airfoil
            {{
                type            nutUSpaldingWallFunction;
                value           uniform 0;
            }}
            farfield
            {{
                type            calculated;
                value           uniform 0;
            }}
            front
            {{
                type            empty;
            }}
            back
            {{
                type            empty;
            }}
        }}
        """)
    )


# ---------------------------------------------------------------------------
# Constant directory
# ---------------------------------------------------------------------------

def _write_constant(case_dir: Path, nu: float) -> None:
    d = case_dir / "constant"

    (d / "transportProperties").write_text(
        _foam_file("dictionary", "transportProperties", "constant")
        + dedent(f"""\
        transportModel  Newtonian;
        nu              [0 2 -1 0 0 0 0] {nu:.6e};
        """)
    )

    (d / "momentumTransport").write_text(
        _foam_file("dictionary", "momentumTransport", "constant")
        + dedent("""\
        simulationType RAS;

        RAS
        {
            model           SpalartAllmaras;
            turbulence      on;
            printCoeffs     on;
        }
        """)
    )


# ---------------------------------------------------------------------------
# System directory
# ---------------------------------------------------------------------------

def _write_system(case_dir: Path, solver: str) -> None:
    d = case_dir / "system"

    (d / "controlDict").write_text(
        _foam_file("dictionary", "controlDict", "system")
        + dedent(f"""\
        application     {solver};

        startFrom       startTime;
        startTime       0;
        stopAt          endTime;
        endTime         500;
        deltaT          1;

        writeControl    timeStep;
        writeInterval   100;
        purgeWrite      3;

        writeFormat     ascii;
        writePrecision  8;
        writeCompression off;

        timeFormat      general;
        timePrecision   6;
        runTimeModifiable true;
        """)
    )

    (d / "fvSchemes").write_text(
        _foam_file("dictionary", "fvSchemes", "system")
        + dedent("""\
        ddtSchemes
        {
            default         steadyState;
        }

        gradSchemes
        {
            default         Gauss linear;
        }

        divSchemes
        {
            default         none;
            div(phi,U)      bounded Gauss linearUpwind grad(U);
            div(phi,nuTilda) bounded Gauss linearUpwind grad(nuTilda);
            div((nuEff*dev2(T(grad(U))))) Gauss linear;
        }

        laplacianSchemes
        {
            default         Gauss linear corrected;
        }

        interpolationSchemes
        {
            default         linear;
        }

        snGradSchemes
        {
            default         corrected;
        }

        wallDist
        {
            method meshWave;
        }
        """)
    )

    (d / "fvSolution").write_text(
        _foam_file("dictionary", "fvSolution", "system")
        + dedent("""\
        solvers
        {
            p
            {
                solver          GAMG;
                tolerance       1e-06;
                relTol          0.1;
                smoother        GaussSeidel;
            }
            U
            {
                solver          smoothSolver;
                smoother        GaussSeidel;
                nSweeps         2;
                tolerance       1e-08;
                relTol          0.1;
            }
            nuTilda
            {
                solver          smoothSolver;
                smoother        GaussSeidel;
                nSweeps         2;
                tolerance       1e-08;
                relTol          0.1;
            }
        }

        SIMPLE
        {
            nNonOrthogonalCorrectors 1;

            residualControl
            {
                p               1e-5;
                U               1e-5;
                nuTilda         1e-5;
            }
        }

        relaxationFactors
        {
            fields
            {
                p               0.3;
            }
            equations
            {
                U               0.7;
                nuTilda         0.7;
            }
        }
        """)
    )


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def _write_metadata(case_dir: Path, cfg: dict) -> None:
    c = cfg["case"]
    (case_dir / "case_metadata.txt").write_text(
        "\n".join(
            f"{k}={c.get(k, '')}"
            for k in ("airfoil", "solver", "aoa_deg", "re", "ma")
        )
        + "\n"
    )
