"""Spawn-only, network-free V5 scoring on an explicitly registered training panel."""

import itertools
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from backtesting.regime_scope import regime_labels, slice_precomp
from backtesting.search_workspace import reuse_ranks
from research.v3_records import SCOPE
from research.v4_base import token
from tuning import checkpoint, objective
from tuning.genetic import scoring, snapshot
from tuning.genetic.domains import overrides, resolve

LAST = "2025-06-04"
PREFIX = "57f240219836a7de4e6e7f297297d469e963fea860d44ea82bc1c3c3aa6c2fe5"
ROUTING = "main-overall/live_resplit"


def describe(directory, start="", end=""):
    info = json.loads((directory / "panel.json").read_bytes())
    f = info["fields"]
    from datetime import date

    dates = f["dates"]["data"]
    if any(date.fromisoformat(d).isoformat() != d for d in dates):
        raise ValueError("Require ISO sessions")
    if (
        not dates
        or dates != sorted(set(dates))
        or dates[-1] > LAST
        or f["benchmark_symbol"]["data"] != "SPY"
        or f["universe_selection"]["data"] != "liquid_all"
    ):
        raise ValueError("Expected full liquid training-only SPY snapshot through " + LAST)
    for field in (
        "prices",
        "tradeable_mask_daily",
        "quality_scores_daily",
        "income_scores_daily",
        "pe_comp_daily",
        "pb_comp_daily",
    ):
        if f[field]["kind"] != "array":
            raise ValueError("Missing daily PIT panel: " + field)
    i = dates.index(start) if start else 0
    j = dates.index(end) + 1 if end else len(dates)
    if j - i < 201:
        raise ValueError("Require at least 201 training sessions including 200 warm-up sessions")
    return dict(
        path=str(directory.resolve()),
        dataset=info["digest"],
        start=dates[i],
        end=dates[j - 1],
        sessions=j - i,
        symbols=len(f["symbols"]["data"]),
    )


def load(meta):
    path = Path(meta["path"])
    p = snapshot.load(path, meta["dataset"])
    if describe(path, meta["start"], meta["end"]) != meta:
        raise ValueError("Dataset manifest mismatch")
    if len(p.prices) != len(p.dates):
        raise ValueError("Unaligned prices")
    p = slice_precomp(p, slice(None, p.dates.index(meta["end"]) + 1))
    from backtesting.regime_scope import check_vix
    from backtesting.simulator import real_print_panel

    try:
        check_vix(p, required=True)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    if p.level_multiplier_daily is None:
        raise ValueError("Dataset has no price levels for the exit rules (D31); build it again")
    if p.real_print_mask_daily is None:
        p = p._replace(
            real_print_mask_daily=real_print_panel(
                p.prices, p.dollar_volume_daily, p.tradeable_mask_daily
            )
        )
    p = p._replace(regime_labels_daily=regime_labels(p._replace(regime_labels_daily=None)))
    p = slice_precomp(p, slice(p.dates.index(meta["start"]), None))
    if len(p.prices) != meta["sessions"] or p.dates[-1] > LAST:
        raise ValueError("Outside training calendar")
    return p


def environment():
    # Include the actual scorer/descriptor implementation as well as genetic and simulator sources.
    env = scoring.environment(SCOPE)
    env.update(worker=checkpoint._digest(Path(__file__).read_bytes().hex()), routing=ROUTING)
    return env


def initialize(context):
    global panel, workspace
    if context["environment"] != environment():
        raise ValueError("Evaluation runtime drift")
    panel = load(context["panel"])
    workspace = reuse_ranks()
    workspace.__enter__()


def behavior(result, n):
    quantities = Counter()
    starts = {}
    spans = []
    fills = []
    dollars = Counter()
    for t in result.trade_log:
        s = str(t.symbol)
        d = int(t.date)
        q = float(t.quantity)
        a = float(t.amount)
        if t.side not in ("buy", "sell") or not 0 <= d < n:
            raise ValueError("Unexpected fill")
        fills.append([d, s, t.side, q, a])
        if t.side == "buy":
            dollars[s] += a
            if not quantities[s]:
                starts[s] = d
            quantities[s] += q
        else:
            quantities[s] -= q
            if quantities[s] < -1e-8:
                raise ValueError("Oversell")
            if quantities[s] <= 0:
                quantities[s] = 0
                spans.append([s, starts.pop(s), d])
    spans.extend([s, a, n] for s, a in starts.items())
    runs = []
    for s, a, b in sorted(spans):
        if a == b:
            continue
        if runs and runs[-1][:1] == [s] and runs[-1][2] == a:
            runs[-1][2] = b
        else:
            runs.append([s, a, b])
    if abs(sum(b - a for s, a, b in runs) / n - result.average_positions) > 1e-8:
        raise ValueError("Position-day reconciliation failed")
    return dict(
        heldRuns=runs,
        pattern=token(runs),
        tradePattern=token(fills),
        entries=len(spans),
        exits=len(spans) - len(starts),
        issuerShare={s: a / sum(dollars.values()) for s, a in dollars.items()}
        if sum(dollars.values())
        else {},
        concentration=max(dollars.values()) / sum(dollars.values())
        if sum(dollars.values())
        else None,
    )


def active_path(trace):
    """Stock + cash NAV. External deposits enter, actual ETF purchases leave once."""
    path = [float(trace[0]["active_equity"])]
    if path[0] <= 0:
        raise ValueError("No initial active equity")
    for old, row in itertools.pairwise(trace):
        prev = old["active_equity"]
        gain = row["active_equity"] - prev - row["contribution"] + row["etf_bought"]
        path.append(path[-1] * (1 if prev <= 1e-9 or abs(gain) <= 1e-9 else 1 + gain / prev))
    return np.array(path)


def linked_book(result, trace):
    """Reconstruct per-issuer cash flows only for separately funded attribution.

    Missing prices or a different write-down rule must never create spurious
    issuer P&L. Return an explicit gap instead of changing the simulator mark.
    """
    cols = {str(s): i for i, s in enumerate(panel.symbols)}
    trades = defaultdict(list)
    for t in result.trade_log:
        trades[int(t.date)].append(t)
    qty = Counter()
    marks = {}
    rows = []
    for i, d in enumerate(trace):
        flows = Counter()
        for t in trades[i]:
            sym = str(t.symbol)
            sign = 1 if t.side == "buy" else -1
            qty[sym] += sign * float(t.quantity)
            flows[sym] += sign * float(t.amount) + scoring.BP.get("commission_per_trade", 0.0)
            if qty[sym] <= 0:
                del qty[sym]
        stocks = {}
        for sym, n in qty.items():
            price = panel.prices[i, cols[sym]]
            if np.isfinite(price) and price > 0:
                marks[sym] = float(price)
            if sym not in marks:
                return None
            stocks[sym] = n * marks[sym]
        if abs(sum(stocks.values()) - d["stock_value"]) > 1e-6:
            return None
        rows.append(
            dict(
                nav=float(d["port_val"]),
                deposit=float(d["contribution"]),
                etf=float(d["etf_value"]),
                etf_inflow=float(d["etf_bought"]),
                stocks=stocks,
                flows=dict(flows),
            )
        )
    return rows


def evaluate(task):
    start = time.monotonic()
    genes = task["candidate"]
    vec, extra = resolve(genes, SCOPE)
    bp = scoring.BP
    trace = []
    with overrides(extra):
        r = objective.run_simulation(
            panel,
            vec,
            bp.get("starting_capital", 10000.0),
            slippage_bps=bp.get("slippage_bps", 10.0),
            commission_per_trade=bp.get("commission_per_trade", 0.0),
            weekly_contribution=bp.get("weekly_contribution", 0.0),
            rebalance_frequency_days=bp.get("rebalance_frequency_days", 5),
            scope="overall_strategy",
            oc_enabled_override=None,
            accounting_trace=trace,
        )
    if len(trace) != len(panel.dates):
        raise ValueError("Incomplete run")
    from dataclasses import replace

    from backtesting.simulator import compute_performance_metrics

    active = compute_performance_metrics(active_path(trace))
    r = replace(
        r,
        **{"active_" + k: active[k] for k in ("total_return", "sharpe", "calmar", "max_drawdown")},
    )
    anchor = task.get("anchor") if genes else r.turnover_estimate
    if not (
        bp.get("de_turnover_penalty_enabled", True)
        and bp.get("de_turnover_penalty_vs_incumbent", True)
    ):
        anchor = None
    score = scoring.training_scores(r, SCOPE, anchor or None)
    return dict(
        **score,
        book=linked_book(r, trace) if task.get("details") else None,
        **behavior(r, len(trace)),
        sharpe=score["raw"][0],
        calmar=score["raw"][1],
        portfolio=float(r.total_return),
        active=float(r.active_total_return),
        drawdown=float(r.max_drawdown),
        cash=float(r.average_cash_pct),
        exposure=float(np.mean([day["stock_value"] / day["port_val"] for day in trace])),
        seconds=time.monotonic() - start,
    )
