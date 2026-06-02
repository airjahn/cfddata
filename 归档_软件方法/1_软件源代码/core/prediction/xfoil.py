"""
XFOIL wrapper for airfoil analysis.

This module provides a Python interface to XFOIL, Mark Drela's viscous
panel method code with integral boundary layer formulation.
"""

import subprocess
import tempfile
import os
import re
import numpy as np
from typing import Optional, Tuple
from .base import PredictionModel, PredictionResult


class XFOILModel(PredictionModel):
    """
    XFOIL wrapper for viscous airfoil analysis.

    XFOIL solves the inviscid panel equations coupled with a two-equation
    integral boundary layer formulation, providing:
    - Pressure distribution (Cp) from boundary layer edge velocity
    - Lift, drag, and moment coefficients
    - Boundary layer properties (transition, separation)

    Requirements:
        XFOIL must be installed and accessible in PATH.
        Install on Ubuntu: sudo apt install xfoil

    Note:
        Some XFOIL binaries have SIGFPE issues on QUIT. This wrapper
        handles such cases by parsing stdout and BL dump files.
    """

    model_type = "xfoil"

    def __init__(
        self,
        n_iter: int = 100,
        xfoil_path: str = "xfoil",
        timeout: float = 30.0,
    ):
        """
        Initialize XFOIL wrapper.

        Args:
            n_iter: Maximum viscous iterations (default 100)
            xfoil_path: Path to XFOIL executable
            timeout: Timeout in seconds for XFOIL execution
        """
        self.n_iter = n_iter
        self.xfoil_path = xfoil_path
        self.timeout = timeout

    def predict(
        self,
        x: np.ndarray,
        y: np.ndarray,
        aoa_deg: float,
        re: float = 3e6,
        ma: float = 0.0,
    ) -> PredictionResult:
        """
        Compute aerodynamic coefficients and Cp using XFOIL.

        Args:
            x: x/c coordinates of airfoil surface
            y: y/c coordinates of airfoil surface
            aoa_deg: Angle of attack in degrees
            re: Reynolds number
            ma: Mach number (0-0.7 for subsonic)

        Returns:
            PredictionResult with Cp distribution, Cl, Cd, Cm
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            airfoil_file = os.path.join(tmpdir, "airfoil.dat")
            self._write_airfoil(airfoil_file, x, y)

            # Build and run XFOIL
            commands = self._build_commands(airfoil_file, aoa_deg, re, ma)
            stdout, converged, message = self._run_xfoil(commands, tmpdir)

            # Parse coefficients from stdout
            cl, cd, cm = self._parse_coefficients_from_stdout(stdout)

            # Parse Cp from BL dump file (ue -> Cp = 1 - ue^2)
            x_cp, cp = self._parse_bl_dump(tmpdir)

            if x_cp is None or len(x_cp) == 0:
                # Fallback: return original coordinates with zero Cp
                x_cp = x
                cp = np.zeros_like(x)
                if cl is None:
                    converged = False
                    message = message or "XFOIL failed to produce results"

            # Interpolate y at Cp x locations
            y_cp = np.interp(x_cp, x, y)

            return PredictionResult(
                x=x_cp,
                y=y_cp,
                cp=cp,
                cl=cl,
                cd=cd,
                cm=cm,
                model_type=self.model_type,
                converged=converged and cl is not None,
                message=message,
            )

    def _write_airfoil(
        self, filepath: str, x: np.ndarray, y: np.ndarray
    ) -> None:
        """Write airfoil coordinates in Selig format."""
        with open(filepath, "w") as f:
            f.write("Airfoil\n")
            for xi, yi in zip(x, y):
                f.write(f"  {xi:.6f}  {yi:.6f}\n")

    def _build_commands(
        self,
        airfoil_file: str,
        aoa_deg: float,
        re: float,
        ma: float,
    ) -> str:
        """Build XFOIL command sequence."""
        commands = [
            # Disable graphics (prevents X11 issues)
            "PLOP",
            "G F",
            "",
            # Load airfoil
            f"LOAD {airfoil_file}",
            "",
            # Panel refinement
            "PANE",
            # Enter OPER mode
            "OPER",
            # Set viscous mode
            f"VISC {re:.0f}",
        ]

        if ma > 0.01:
            commands.append(f"MACH {ma:.3f}")

        commands.extend([
            f"ITER {self.n_iter}",
            # Run at specified AoA
            f"ALFA {aoa_deg:.2f}",
            # Dump BL data (creates :00.bl file with ue data)
            "DUMP dump.txt",
        ])

        # Note: We don't use QUIT to avoid SIGFPE in some XFOIL builds

        return "\n".join(commands)

    def _run_xfoil(
        self, commands: str, working_dir: str
    ) -> Tuple[str, bool, str]:
        """
        Run XFOIL with given commands.

        Returns:
            (stdout, converged, message) tuple
        """
        env = os.environ.copy()
        env['DISPLAY'] = ''  # Prevent X11 display issues

        try:
            proc = subprocess.Popen(
                [self.xfoil_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=working_dir,
                env=env,
            )

            stdout, stderr = proc.communicate(
                input=commands, timeout=self.timeout
            )

            # Check for convergence indicators in stdout
            if "Convergence failed" in stdout:
                return stdout, False, "XFOIL viscous convergence failed"
            elif "SINVRT: failed" in stdout:
                return stdout, False, "XFOIL panel inversion failed"
            elif "STFIND: Stagnation point not found" in stdout:
                return stdout, False, "Stagnation point not found"

            # SIGFPE on exit is acceptable if computation completed
            if "CL =" in stdout:
                return stdout, True, "XFOIL converged"
            else:
                return stdout, False, "XFOIL did not produce results"

        except subprocess.TimeoutExpired:
            proc.kill()
            return "", False, f"XFOIL timeout after {self.timeout}s"
        except FileNotFoundError:
            return "", False, f"XFOIL not found at '{self.xfoil_path}'"
        except Exception as e:
            return "", False, f"XFOIL error: {str(e)}"

    def _parse_coefficients_from_stdout(
        self, stdout: str
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """
        Parse Cl, Cd, Cm from XFOIL stdout.

        XFOIL output format:
           a =  4.000      CL =  0.4424
          Cm =  0.0014     CD =  0.00618   =>   CDf =  0.00458    CDp =  0.00160
        """
        cl, cd, cm = None, None, None

        # Find the last converged iteration values
        cl_matches = re.findall(r"CL =\s+([-\d.]+)", stdout)
        cd_matches = re.findall(r"CD =\s+([-\d.]+)", stdout)
        cm_matches = re.findall(r"Cm =\s+([-\d.]+)", stdout)

        if cl_matches:
            cl = float(cl_matches[-1])
        if cd_matches:
            cd = float(cd_matches[-1])
        if cm_matches:
            cm = float(cm_matches[-1])

        return cl, cd, cm

    def _parse_bl_dump(
        self, working_dir: str
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Parse BL dump file to get Cp from edge velocity.

        The BL dump file format:
        #       s         ue          H          P         K         x    ...
              0.0004     0.0241     2.2295   0.000000   0.000000      0.004 ...

        Cp is computed as: Cp = 1 - ue^2
        where ue is the boundary layer edge velocity ratio (ue/U∞)
        """
        bl_file = os.path.join(working_dir, ":00.bl")

        if not os.path.exists(bl_file):
            return None, None

        x_vals = []
        ue_vals = []

        try:
            with open(bl_file, "r") as f:
                for line in f:
                    if line.startswith("#"):
                        continue
                    parts = line.split()
                    if len(parts) >= 6:
                        try:
                            ue = float(parts[1])
                            x = float(parts[5])
                            x_vals.append(x)
                            ue_vals.append(ue)
                        except (ValueError, IndexError):
                            continue

            if not x_vals:
                return None, None

            x = np.array(x_vals)
            ue = np.array(ue_vals)

            # Cp = 1 - (ue/U∞)^2
            cp = 1.0 - ue ** 2

            return x, cp

        except Exception:
            return None, None

    def check_installation(self) -> Tuple[bool, str]:
        """
        Check if XFOIL is properly installed.

        Returns:
            (installed, message) tuple
        """
        env = os.environ.copy()
        env['DISPLAY'] = ''

        try:
            proc = subprocess.Popen(
                [self.xfoil_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            stdout, _ = proc.communicate(input="QUIT\n", timeout=5.0)

            if "XFOIL" in stdout:
                match = re.search(r"XFOIL\s+Version\s+([\d.]+)", stdout)
                version = match.group(1) if match else "unknown"
                return True, f"XFOIL {version} installed"
            else:
                return False, "XFOIL not responding correctly"

        except FileNotFoundError:
            return False, f"XFOIL not found at '{self.xfoil_path}'"
        except subprocess.TimeoutExpired:
            return False, "XFOIL startup timeout"
        except Exception as e:
            return False, f"Error checking XFOIL: {str(e)}"


def run_xfoil_polar(
    x: np.ndarray,
    y: np.ndarray,
    aoa_range: Tuple[float, float, float],
    re: float = 3e6,
    ma: float = 0.0,
    n_iter: int = 100,
) -> dict:
    """
    Run XFOIL for a range of angles of attack.

    Args:
        x, y: Airfoil coordinates
        aoa_range: (start, end, step) in degrees
        re: Reynolds number
        ma: Mach number

    Returns:
        Dictionary with:
        - alpha: list of AoA values
        - cl, cd, cm: corresponding coefficient lists
        - converged: list of convergence flags
    """
    model = XFOILModel(n_iter=n_iter)

    aoa_start, aoa_end, aoa_step = aoa_range
    aoa_values = np.arange(aoa_start, aoa_end + aoa_step / 2, aoa_step)

    results = {
        "alpha": [],
        "cl": [],
        "cd": [],
        "cm": [],
        "converged": [],
    }

    for aoa in aoa_values:
        result = model.predict(x, y, aoa, re, ma)
        results["alpha"].append(aoa)
        results["cl"].append(result.cl)
        results["cd"].append(result.cd)
        results["cm"].append(result.cm)
        results["converged"].append(result.converged)

    return results
