"""
Validation logic for observation data.
"""

from dataclasses import dataclass, field
from typing import List
import numpy as np


@dataclass
class ValidationResult:
    """Result of observation validation."""
    is_valid: bool = True
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def validate_observation(
    x: np.ndarray,
    cp: np.ndarray,
    cp_error: np.ndarray = None,
) -> ValidationResult:
    """
    Validate observation data.

    Args:
        x: x/c coordinates
        cp: measured Cp values
        cp_error: optional measurement errors

    Returns:
        ValidationResult with errors and warnings
    """
    result = ValidationResult()

    # Length check
    if len(x) != len(cp):
        result.errors.append(f"x and cp must have same length: {len(x)} vs {len(cp)}")
        result.is_valid = False
        return result

    # Minimum points
    if len(x) < 3:
        result.errors.append(f"Need at least 3 data points, got {len(x)}")
        result.is_valid = False
        return result

    # NaN/Inf check
    if np.any(np.isnan(x)) or np.any(np.isnan(cp)):
        result.errors.append("Data contains NaN values")
        result.is_valid = False

    if np.any(np.isinf(x)) or np.any(np.isinf(cp)):
        result.errors.append("Data contains Inf values")
        result.is_valid = False

    if not result.is_valid:
        return result

    # x range check
    if np.min(x) < -0.05 or np.max(x) > 1.05:
        result.warnings.append(f"x values outside [0,1]: [{np.min(x):.3f}, {np.max(x):.3f}]")

    # Cp range check
    if np.min(cp) < -15:
        result.warnings.append(f"Very low Cp detected: {np.min(cp):.2f}")
    if np.max(cp) > 2:
        result.warnings.append(f"Cp > 2 detected: {np.max(cp):.2f} (unusual)")

    # cp_error check
    if cp_error is not None:
        if len(cp_error) != len(cp):
            result.errors.append(f"cp_error length mismatch: {len(cp_error)} vs {len(cp)}")
            result.is_valid = False
        elif np.any(np.array(cp_error) < 0):
            result.warnings.append("Negative cp_error values detected")

    return result
