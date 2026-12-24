"""Display-only projections of a run snapshot. No investment decisions live here."""

from rich.text import Text

from reporting import run_review as review

TABLES = {"d": "Decisions", "b": "Buy candidates", "s": "Holdings", "r": "Rejections"}
VIEWS = {
    "a": "Allocation",
    "g": "Candidate funnel",
    "h": "Source health",
    "k": "Data Freshness",
    "c": "Claude sentiment",
    "e": "Broker orders",
    "t": "Runtime",
    "?": "Keyboard shortcuts",
    "z": "Run review",
}
SORTS = ("Priority", "Score", "Rank", "Symbol")
COLUMNS = (
    "Symbol",
    "Decision",
    "Rank",
    "Score",
    "Claude",
    "Risk",
    "Reason",
    "Proposed",
    "Final",
    "Value",
    "Quality",
    "Momentum",
    "Income",
    "Checks",
)
_HELP = (
    "d  Decisions    b  Candidates    s  Holdings    r  Rejections",
    "o  Cycle sort: priority / score / rank / symbol",
    "Arrows  Navigate table or scroll a panel",
    "a  Allocation    e  Orders    g  Funnel    z  Review",
    "c  Claude    h  Source health    k  Data Freshness    t  Timing",
    "l  All logs    w  Warnings    f  Follow    ?  Help",
    "Esc  Automatic view    q twice  Abort (does not cancel orders)",
    "Latest decision per symbol and role. Checks count repeat passes.",
    "Decision ≠ fill. Only broker-reported executions count as fills.",
)


def number(value):
    return "—" if value is None else f"{value:.3f}"


def table_rows(data, view, sort):
    def priority(row):
        action = row["final_action"]
        return (
            2 if action == "HOLD" else 1 if action == "SKIP" else 0,
            row["candidate_rank"] or 99999,
            row["symbol"],
        )

    by = {
        "Priority": priority,
        "Rank": lambda r: r["candidate_rank"] or 99999,
        "Symbol": lambda r: r["symbol"],
        "Score": lambda r: (
            -r["current_value_metric"] if r["current_value_metric"] is not None else float("inf")
        ),
    }
    for row in sorted(data["decisions"], key=by[sort]):
        is_buy = row["record_type"] == "candidate"
        action = row["final_action"]
        if (
            (view == "b" and not is_buy)
            or (view == "s" and is_buy)
            or (view == "r" and action != "SKIP")
        ):
            continue
        style = {
            "SKIP": "#e0af68",
            "BUY": "#9ece6a",
            "HOLD": "dim",
            "EXIT": "#f7768e",
            "SELL": "#f7768e",
            "REVIEW": "#bb9af7",
        }.get(action, "#7aa2f7")
        raw = row["raw_signal"]
        signal = f"{raw} → {action}" if raw and raw != action else action
        confidence = row["sentiment_confidence"]
        sent = row["sentiment_result"] or "—"
        if confidence is not None:
            sent += f" {confidence:.0f}%"
        risk = row["risk_check_passed"]
        cells = (
            Text(row["symbol"], style="bold"),
            Text(signal, style=style),
            str(row["candidate_rank"] or "—"),
            number(row["current_value_metric"]),
            Text(sent),
            "—" if risk is None else "pass" if risk else "block",
            Text(review.reason(row) or "—"),
            review.money(row["proposed_allocation"]),
            review.money(row["final_allocation"]),
            *(number(row[k + "_score"]) for k in ("value", "quality", "momentum", "income")),
            str(row["checks"]),
        )
        yield f"{row['record_type']}:{row['symbol']}", cells


def panel(view, data):
    parts = {
        "a": lambda: review.allocation_lines(data["allocation"]),
        "c": lambda: review.sentiment_lines(data["sentiment"]),
        "e": lambda: review.execution_lines(data),
        "g": lambda: review.funnel_lines(data),
        "h": lambda: review.health_lines(data),
        "k": lambda: review.freshness_lines(data),
        "t": lambda: review.runtime_lines(data),
        "?": lambda: _HELP,
        "z": lambda: [
            *review.summary_lines(data),
            *(review.allocation_lines(data["allocation"]) if data["command"] == "run" else []),
            *review.health_lines(data),
        ],
    }
    text = Text()
    text.append(VIEWS[view] + "\n", style="bold #7aa2f7")
    for line in parts[view]():
        style = ""
        if line.startswith(("FAILED", "STALE", "ATTENTION")):
            style = "bold #f7768e"
        elif line.startswith(
            ("DEGRADED", "BLOCKED", "PARTIALLY", "COMPLETED WITH WARNINGS", "CANCELLED")
        ):
            style = "#e0af68"
        elif line.startswith(("HEALTHY", "COMPLETED", "CACHED")):
            style = "#9ece6a"
        text.append(line + "\n", style)
    return text


def headline(data):
    a = data["allocation"]
    cash = a.get("cash")
    eq = a.get("equity")
    parts = []
    if eq:
        for field, name in [("etf", "ETF"), ("active", "Active")]:
            if a.get(field) is not None:
                target = a.get("target_index_pct")
                if target is not None and field == "active":
                    target = 1 - target
                goal = f"/{target:.0%}" if target is not None else ""
                parts.append(f"{name} {a[field] / eq:.1%}{goal}")
    if cash is not None:
        parts.append("Cash " + review.money(cash))
    orders = data["orders_by_state"]
    if orders:
        parts.insert(0, review.counts(orders))
    return "  ·  ".join(parts)
