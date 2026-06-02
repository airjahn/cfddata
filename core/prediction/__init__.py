"""
Prediction module for airfoil aerodynamic analysis.

Provides multiple prediction models:
- Panel Method (Hess-Smith): Fast potential flow solution
- XFOIL: Viscous panel method with boundary layer
- Neural Network: Data-driven surrogate model

Usage:
    from core.prediction import PanelMethod, XFOILModel

    # Panel method (inviscid, fast)
    panel = PanelMethod(n_panels=100)
    result = panel.predict(x, y, aoa_deg=4.0)

    # XFOIL (viscous, slower but more accurate)
    xfoil = XFOILModel()
    result = xfoil.predict(x, y, aoa_deg=4.0, re=3e6)
"""

from .base import PredictionResult, PredictionModel
from .panel import PanelMethod
from .xfoil import XFOILModel
from .neural import NeuralNetworkModel
from .deeponet import DeepONetModel
from .pgnnfoil import PGNNfoilModel

__all__ = [
    "PredictionResult",
    "PredictionModel",
    "PanelMethod",
    "XFOILModel",
    "NeuralNetworkModel",
    "DeepONetModel",
    "PGNNfoilModel",
]
