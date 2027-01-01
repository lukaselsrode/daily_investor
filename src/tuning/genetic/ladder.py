"""Frozen six-field domain and hypervolume reference for V2+ compatibility."""

FIELDS = [
    "candidate_selection.use_absolute_score_floor",
    "candidate_selection.absolute_score_floor",
    "candidate_selection.min_quality_score",
    "candidate_selection.min_momentum_score",
    "exit_decision.positive_pnl_exit_downgrade",
    "candidate_selection.max_candidates",
]
BUDGETS = (24, 60, 120, 240, 480)
METHODS = ("random", "legacy", "genetic")
REFERENCE = (-10.0, -10.0)
