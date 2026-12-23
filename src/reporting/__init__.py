"""reporting — Attribution, diagnostics, plots, and HTML reports."""

from .attribution import compute_parameter_stability
from .diagnostics import generate_all_reports

__all__ = ["compute_parameter_stability", "generate_all_reports"]
