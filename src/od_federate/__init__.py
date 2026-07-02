"""OEDISI ORNL Oscillation Detection Federate - Prony-method PMU frequency analysis."""

__version__ = "0.1.0"

from .od_federate import ODFederate, run_simulator

__all__ = [
    "__version__",
    "ODFederate",
    "run_simulator",
]
