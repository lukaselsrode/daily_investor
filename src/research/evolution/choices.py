"""Titles and explanations shared by both auto-tune clients."""

DEFAULT_PROFILE = "active_candidate_filters"
DEFAULT_EFFORT = "quick"
DEFAULT_HISTORY = "max"

STANDARD = {
    "active_candidate_filters": "Entry filters",
    "active_core_weights": "Scoring weights",
    "active_exits": "Exit rules",
    "active_full_safe": "Weights and exits",
    "active_alpha_engine": "Full active strategy",
}
EFFORT = {
    "test": ("Small check", 1, 2),
    "quick": ("Quick search", 5, 4),
    "full": ("Full search", 25, 8),
}
PROFILES = (
    ("quick", "Quick", "Evolve one population across three connected islands."),
    ("balanced", "Balanced", "Compare isolated and connected islands with four matched seeds."),
    ("continuity", "Continue a lineage", "Start with strategies selected in the archive."),
    ("manual", "Strategy tournament", "Start with your own YAML strategies."),
    ("experimental", "Specialists", "Assign different mutation styles to each island."),
    ("custom", "Custom", "Choose all supported settings."),
)


def coverage(panel):
    if not panel or "sessions" not in panel:
        return "No training snapshot registered. See docs/evolution/README.md."
    return (
        f"{panel['sessions']:,} sessions · {panel['symbols']:,} symbols\n"
        f"{panel['start']} to {panel['end']}"
    )


def history_options(data):
    return [
        (
            "max",
            "Maximum eligible history",
            "Use the longest registered training calendar. No holdout or fresh data.",
        )
    ] + [(p["name"], p["name"], coverage(p)) for p in data.get("items", [])]


def result_text(row):
    parts = [row["id"] + " · " + row["status"]]
    if "gates" in row:
        parts.extend(
            [
                row["summary"],
                "Research gates cleared" if row["gates"] else "Not cleared",
                *row["reasons"],
            ]
        )
        parts.extend(f"{k}: {v:.6g}" for k, v in row["settings"].items())
    if row.get("reason"):
        parts.append(row["reason"])
    parts.append(row["log"])
    return "\n".join(parts)
