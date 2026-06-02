"""Scaling law experiment framework."""
from losslab.scaling.runner import ScalingRunner, ScalingRunResult
from losslab.scaling.analysis import fit_power_law, chinchilla_optimal
from losslab.scaling.visualization import generate_full_report

__all__ = [
    "ScalingRunner", "ScalingRunResult",
    "fit_power_law", "chinchilla_optimal",
    "generate_full_report",
]
