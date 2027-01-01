"""Frozen six-field domain and hypervolume reference for V2+ compatibility.

FIELDS names what the recorded V2-V5 campaigns searched. A new search leaves out the ones
that have been frozen since, as live does not read them: `max_candidates` (D25) and the absolute
score floor with its switch (D27).
"""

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
