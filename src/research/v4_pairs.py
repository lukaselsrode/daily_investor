"""V4 linked-accounting identities; arithmetic, not a counterfactual portfolio."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class _Path:
    returns: np.ndarray
    total: float
    issuer: dict[str, float]
    etf: float
    month: dict[str, float]
    residual: float
    absoluteResidual: float
    netTrades: set[str]


def _path(rows, dates):
    """Link P&L / prior NAV using each path's own prior unit wealth."""
    if not isinstance(rows, list) or len(rows) != len(dates) or len(rows) < 2:
        raise ValueError("Incomplete measured book")
    issuer, month = defaultdict(float), defaultdict(float)
    returns = []
    trades = set()
    wealth = 1.0
    etf = residual = absolute = 0.0
    for t, row in enumerate(rows):
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("stocks"), dict)
            or not isinstance(row.get("flows"), dict)
        ):
            raise ValueError(f"Malformed book: {dates[t]}")
        stocks, flows = row["stocks"], row["flows"]
        fields = [row.get(k) for k in ("nav", "deposit", "etf", "etf_inflow")]
        if (
            not all(
                type(v) in (int, float) and math.isfinite(v)
                for v in (*fields, *stocks.values(), *flows.values())
            )
            or row["nav"] <= 0
            or min(row["deposit"], row["etf"], row["etf_inflow"], *stocks.values()) < 0
        ):
            raise ValueError(f"Invalid book value: {dates[t]}")
        trades.update(
            f"{dates[t]}:{sym}:{'buy' if flow > 0 else 'sell'}"
            for sym, flow in flows.items()
            if flow
        )
        if not t:  # V3 starts at post-fill NAV; no day-zero performance.
            continue
        prev = rows[t - 1]
        factor = (row["nav"] - row["deposit"]) / prev["nav"]
        returns.append(factor - 1)
        scale = 10000 * wealth / prev["nav"]
        daily = 10000 * wealth * (factor - 1)
        month[dates[t][:7]] += daily
        fund = (row["etf"] - prev["etf"] - row["etf_inflow"]) * scale
        etf += fund
        prior = prev["stocks"]
        parts = []
        for sym in sorted(stocks.keys() | prior.keys() | flows.keys()):
            pnl = (stocks.get(sym, 0) - prior.get(sym, 0) - flows.get(sym, 0)) * scale
            parts.append(pnl)
            issuer[sym] += pnl
        unexplained = daily - fund - math.fsum(parts)
        residual += unexplained
        absolute += abs(unexplained)
        wealth *= factor
    return _Path(
        np.array(returns), wealth - 1, dict(issuer), etf, dict(month), residual, absolute, trades
    )


def _top(values, delta):
    if abs(delta) < 1e-9:
        return None
    favorable = sorted(
        (k for k, v in values.items() if v * delta > 0), key=lambda k: -abs(values[k])
    )
    result = {}
    for n in (1, 3, 5):
        keys = favorable[:n]
        bp = math.fsum(values[k] for k in keys)
        result[f"top{n}"] = dict(keys=keys, bp=bp, share=bp / delta)
    return result


def _attribute(a, b):
    def diff(x, y):
        return {k: x.get(k, 0) - y.get(k, 0) for k in sorted(x.keys() | y.keys())}

    delta = 10000 * (a.total - b.total)
    issuer = diff(a.issuer, b.issuer)
    month = diff(a.month, b.month)
    etf = a.etf - b.etf
    residual = delta - math.fsum(issuer.values()) - etf
    if (
        abs(residual - (a.residual - b.residual)) > 1e-7
        or abs(delta - math.fsum(month.values())) > 1e-7
    ):
        raise ValueError("Linked attribution does not reconcile")
    return dict(
        deltaBp=delta,
        issuerBp=issuer,
        etfBp=etf,
        residualBp=residual,
        monthBp=month,
        topIssuers=_top(issuer, delta),
        topMonths=_top(month, delta),
    )
