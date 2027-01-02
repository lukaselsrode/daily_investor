"""Run-scoped read model. Decisions, submissions and confirmed executions are distinct."""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import uuid
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from core.display import elapsed, format_age, source_name
from core.paths import DATA_DIR, atomic_write_text
from execution.base import UnknownCash

# Standard synchronous Messages rates in USD/MTok, 2026-12-23, not an invoice.
# https://platform.claude.com/docs/en/models/opus-5-6/overview
_RATES = {"claude-opus-5-6": (4, 20), "claude-sonnet-5-6": (2, 10)}
_DECISION_KEYS = "symbol record_type raw_signal final_action candidate_rank current_value_metric value_score quality_score income_score momentum_score risk_check_passed risk_check_fail_reason skip_reason primary_exit_driver sentiment_result sentiment_confidence proposed_allocation final_allocation cluster_block_reason".split()


def clean(value):
    if isinstance(value, UnknownCash):
        return UNKNOWN
    if isinstance(value, str):
        text = " ".join(value.split())
        if re.search(
            r"(?i)https?://|authorization:|bearer |api[_-]?key|secret|password|token=|sk-ant-", text
        ):
            return "[sensitive detail omitted]"
        return text[:280]
    if value is None or isinstance(value, (bool, int)):
        return value
    try:
        return float(value) if math.isfinite(float(value)) else None
    except (ValueError, TypeError, OverflowError):
        return None


def risk_label(row):
    passed = row.get("risk_check_passed")
    if passed is None:
        return "not run" if row.get("record_type") == "candidate" else "—"
    return "pass" if passed else "block"


def _freeze_pairs(rows):
    """Earlier eligible declines compete only within the same unspent fractional slot."""
    alternatives = []
    for row in rows:
        if (
            row["stage"] == "sentiment_gate"
            and row["gate"] == "declined"
            and row["shadow_check"] == "pass"
        ):
            alternatives.append(row)
        if row["stage"] != "selected" or row["route"] == "whole":
            continue
        amount = row["final_allocation"]
        if row["gate"] == "passed" and row["risk_check_passed"] is True and amount and amount > 0:
            for alt in alternatives:
                if (
                    alt["symbol"] != row["symbol"]
                    and alt.get("cash_before") == row.get("cash_before")
                    and alt["shadow_capacity"] >= amount
                ):
                    row["alternative_rank"] = alt["rank"]
                    break
        alternatives.clear()


def reason(row):
    return next(
        (
            str(row[k]).replace("_", " ")
            for k in (
                "risk_check_fail_reason",
                "cluster_block_reason",
                "skip_reason",
                "primary_exit_driver",
            )
            if row.get(k)
        ),
        "",
    )


UNKNOWN = "unknown"  # stored instead of a number that could not be read


def money(value):
    if isinstance(value, UnknownCash) or value == UNKNOWN:
        return UNKNOWN
    return "—" if value is None else f"${value:,.2f}"


def counts(values):
    return " · ".join(f"{key} {value}" for key, value in values.items()) or "—"


def _sentiment(requests, verdicts, cached):
    valid = [v for v in verdicts if not v.get("unavailable")]
    actions = Counter(str(v.get("action") or "unknown").upper() for v in valid)
    confidence = Counter(
        "<50" if n < 50 else "50–69" if n < 70 else "70–89" if n < 90 else "90+"
        for v in valid
        if (n := v.get("confidence")) is not None
    )
    tokens_in = sum(r.get("input_tokens") or 0 for r in requests)
    tokens_out = sum(r.get("output_tokens") or 0 for r in requests)
    cost = None
    if (tokens_in or tokens_out) and all(r.get("model") in _RATES for r in requests):
        cost = sum(
            (
                (r.get("input_tokens") or 0) * _RATES[r["model"]][0]
                + (r.get("output_tokens") or 0) * _RATES[r["model"]][1]
            )
            / 1e6
            for r in requests
        )
    seconds = sum(r.get("seconds") or 0 for r in requests)
    return dict(
        models=sorted({r["model"] for r in requests if r.get("model")}),
        requests=len(requests),
        cached=cached,
        fresh=len(valid),
        unavailable=len(verdicts) - len(valid),
        actions=dict(actions),
        confidence=dict(confidence),
        buy_share=actions["BUY"] / len(valid) if valid else None,
        retries=sum(bool(r.get("retry")) for r in requests),
        failures=sum(bool(r.get("failed")) for r in requests),
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        estimated_cost=cost,
        request_seconds=seconds,
        verdicts=verdicts,
    )


class RunBook:
    """Owned by RunState under its lock; never call a broker from the renderer."""

    def __init__(self):
        self.command = ""
        self.mode = ""
        self.cached = False
        self.start = datetime.now(timezone.utc)
        self.run_id = self.start.strftime("%Y%m%dT%H%M%S.%fZ-") + uuid.uuid4().hex[:8]
        self.orders = {}
        self.etfs = None
        self.health = {}
        self.freshness = {}
        self.allocation = {}
        self.opening = {}
        self.funnel = []
        self.verdicts = []
        self.requests = []
        self.cache_hits = 0
        self.shadow_passes = []
        self.rows = {}
        self.actions = Counter()
        self.rejections = Counter()
        self.outcomes = []
        self.revision = 0

    def receive(self, topic, fields):
        self.revision += 1
        if topic == "instruments":
            self.etfs = frozenset(fields["etfs"])
            return
        if topic == "shadow_start":
            item = {k: clean(v) for k, v in fields.items() if k != "rows"}
            item["pass_no"] = len(self.shadow_passes) + 1
            item["rows"] = [{k: clean(v) for k, v in row.items()} for row in fields["rows"]]
            self.shadow_passes.append(item)
            return
        if topic in ("shadow_step", "shadow_end"):
            if not self.shadow_passes:
                return
            current = self.shadow_passes[-1]
            if current["status"] not in ("in_progress", "disabled"):
                return
            rows = current["rows"]
            if topic == "shadow_end":
                if current["status"] == "in_progress":
                    _freeze_pairs(rows)
                    current["status"] = "complete"
            elif 0 < fields["rank"] <= len(rows):
                row = rows[fields["rank"] - 1]
                if row["symbol"] == fields["symbol"]:
                    row.update({k: clean(v) for k, v in fields.items()})
            return
        if topic == "decision":
            row = {k: clean(fields.get(k)) for k in _DECISION_KEYS}
            key = (row["record_type"], row["symbol"])
            row["checks"] = self.rows.get(key, {}).get("checks", 0) + 1
            self.rows[key] = row
            self.actions[row["final_action"]] += 1
            if row["final_action"] == "SKIP":
                self.rejections[reason(row) or "unspecified"] += 1
            return
        item = {k: clean(v) for k, v in fields.items()}
        if topic == "order":
            if self.etfs is not None:
                item["sleeve"] = "ETF" if item.get("symbol") in self.etfs else "Active"
            key = item.get("order_id") or f"no-id-{self.revision}"
            prev = self.orders.get(key, {})
            if prev.get("state") in ("filled", "cancelled", "failed", "partial") and item.get(
                "state"
            ) in (
                "unknown",
                "submitted",
                "pending",
            ):
                return
            self.orders[key] = {**prev, **{k: v for k, v in item.items() if v is not None}}
        elif topic == "allocation":
            if item.get("cash") == UNKNOWN and "active" in item:
                item["active"] = UNKNOWN  # worked out from the cash
            self.allocation.update(item)
            if item.get("phase") == "start" and not self.opening:
                self.opening = dict(self.allocation)
        elif topic == "funnel":
            self.funnel.append(item)
        elif topic == "freshness":
            self.freshness[item["source"]] = item
        elif topic == "freshness_delta":
            key = item.pop("source")
            record = self.freshness.setdefault(key, dict(source=key))
            for field, value in item.items():
                record[field] = record.get(field, 0) + value
        elif topic == "health":
            self.health[item["source"]] = item
        elif topic == "verdict":
            self.verdicts.append(item)
        elif topic == "sentiment_request":
            self.requests.append(item)
        elif topic == "sentiment_cache":
            self.cache_hits += item.get("count", 0)
        elif topic == "outcome":
            self.outcomes.append(item)

    def outcome(self, error, warnings, errors):
        flags = {r["status"] for r in self.outcomes}
        states = {o.get("state", "unknown") for o in self.orders.values()}
        if (
            isinstance(error, KeyboardInterrupt)
            or "CANCELLED" in flags
            or (isinstance(error, SystemExit) and error.code == 130)
        ):
            return "CANCELLED"
        failed = error is not None or "FAILED" in flags
        unresolved = states & {"pending", "partial", "submitted", "unknown"}
        has_execution = bool(states & {"partial", "filled"}) or any(
            (o.get("filled_quantity") or 0) > 0 or (o.get("filled_amount") or 0) > 0
            for o in self.orders.values()
        )
        if has_execution and (unresolved or states - {"filled"} or failed or "BLOCKED" in flags):
            return "PARTIALLY EXECUTED"
        if unresolved and not failed:
            return "BLOCKED"

        if failed or "failed" in states:
            return "FAILED"
        if "BLOCKED" in flags:
            return "BLOCKED"
        if "cancelled" in states:
            return "CANCELLED"
        if (
            warnings
            or errors
            or "COMPLETED WITH WARNINGS" in flags
            or any(v.get("status") in ("failed", "degraded") for v in self.health.values())
        ):
            return "COMPLETED WITH WARNINGS"
        if self.command == "run" and not states:
            if self.actions["BUY"] or self.actions["EXIT"]:
                return "COMPLETED WITH WARNINGS"
            return "NO ELIGIBLE TRADES"
        return "COMPLETED"

    def snapshot(self, error, warnings, errors):
        orders = list(self.orders.values())
        states = Counter(o.get("state", "unknown") for o in orders)
        paid = Counter()
        for o in orders:
            if o.get("side") == "buy" and o.get("filled_amount") is not None:
                paid[o.get("sleeve", "Unclassified")] += o["filled_amount"]
        reasons = [o["reason"] for o in self.outcomes if o.get("reason")]
        if error is not None:
            reasons.append(type(error).__name__)
        if not states and (self.actions["BUY"] or self.actions["EXIT"]):
            reasons.append("Signals recorded without broker confirmations; no fill inferred.")
        return dict(
            schema=1,
            id=self.run_id,
            started=self.start.isoformat(),
            command=self.command,
            mode=self.mode,
            cached=self.cached,
            outcome=self.outcome(error, warnings, errors),
            reasons=reasons,
            warnings=warnings,
            errors=errors,
            opening=self.opening.copy(),
            allocation=self.allocation.copy(),
            health=list(self.health.values()),
            freshness=[dict(row) for row in self.freshness.values()],
            funnel=list(self.funnel),
            decisions=list(self.rows.values()),
            evaluations=sum(self.actions.values()),
            actions=dict(self.actions),
            rejections=dict(self.rejections.most_common()),
            orders=orders,
            submitted=sum(bool(x.get("order_id")) for x in orders),
            orders_by_state=dict(states),
            confirmed_buy_amount=sum(paid.values()) if paid else None,
            confirmed_by_sleeve=dict(paid),
            sentiment={
                **_sentiment(self.requests, list(self.verdicts), self.cache_hits),
                "shadow_passes": deepcopy(self.shadow_passes),
            },
        )


def timings(steps, started, now):
    stages = []
    total = union = 0.0
    end = started
    for s in sorted(steps, key=lambda x: x["start"] if x["start"] is not None else math.inf):
        begin = s["start"]
        stop = s["end"] if s["end"] is not None else now
        seconds = None
        if begin is not None:
            seconds = max(0, stop - begin)
            total += seconds
            union += max(0, stop - max(end, begin))
            end = max(end, stop)
        stages.append(
            dict(
                name=clean(s["title"]),
                status=s["status"],
                seconds=seconds,
                cached=bool(s.get("cached")),
                detail=clean(s.get("result")),
            )
        )
    return dict(stages=stages, seconds=max(0, now - started), overlap_seconds=max(0, total - union))


def directory():
    return Path(os.getenv("DAILY_INVESTOR_REPORT_DIR", DATA_DIR / "run_reports"))


def comparable(report):
    modes = sorted((h["source"], h["mode"]) for h in report["health"] if h.get("mode"))
    return (report["command"], report["mode"], report["cached"], modes)


def previous(report):
    """Compare like commands/cache paths only. Never consult reports to drive trades."""
    prior = []
    for path in sorted(directory().glob("*.json"), reverse=True)[:100]:
        try:
            item = json.loads(path.read_text())
            if (
                item["schema"] == 1
                and item["id"] < report["id"]
                and item["outcome"]
                in ("COMPLETED", "COMPLETED WITH WARNINGS", "NO ELIGIBLE TRADES")
                and comparable(item) == comparable(report)
            ):
                prior.append(
                    {
                        "Total": float(item["seconds"]),
                        **{
                            s["name"]: float(s["seconds"])
                            for s in item["stages"]
                            if s["status"] == "done"
                        },
                    }
                )
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        if len(prior) == 10:
            break
    if not prior:
        return {}
    return {
        name: dict(
            previous=prior[0].get(name),
            median=statistics.median(p[name] for p in prior if name in p),
            n=sum(name in p for p in prior),
        )
        for name in {"Total", *(s["name"] for s in report["stages"])}
        if any(name in p for p in prior)
    }


def allocation_lines(a):
    if not a:
        return ["Waiting for a portfolio snapshot."]
    lines = []
    for field, label in [("etf", "ETF"), ("active", "Active")]:
        value = a.get(field)
        equity = a.get("equity")
        target = a.get("target_index_pct")
        share = f"{value / equity:.1%}" if equity and value not in (None, UNKNOWN) else "—"
        if target is not None and field == "active":
            target = 1 - target
        goal = f"{target:.1%}" if target is not None else "—"
        lines.append(f"{label:<7} {money(value):>13}   {share:>6} / {goal} target")
    for key, value in a.items():
        if key in ("phase", "etf", "active", "target_index_pct") or value is None:
            continue
        if isinstance(value, (int, float)):
            if key in (
                "cash",
                "equity",
                "committed",
                "remaining_budget",
                "retained",
                "cash_buffer",
                "stock_budget",
                "etf_budget",
                "sweep_budget",
                "deployed",
            ):
                value = money(value)
            elif key.endswith(("_pct", "_weight", "_limit", "_utilization")):
                value = f"{value:.1%}"
        lines.append(f"{key.replace('_', ' ').capitalize()}: {value}")
    return lines


def sentiment_lines(s):
    rate = s["buy_share"]
    cost = s["estimated_cost"]
    yield "Model  " + (", ".join(s["models"]) or "no API requests")
    yield f"{s['fresh']} fresh · {s['cached']} reused · {s['unavailable']} unavailable (not declines)"
    yield counts(s["actions"]) + (f" · BUY share {rate:.1%}" if rate is not None else "")
    yield "Confidence   " + counts(s["confidence"])
    yield f"{s['requests']} API attempts · {s['retries']} retries · {s['failures']} errors · {elapsed(s['request_seconds'])} summed"
    if s["requests"]:
        yield f"Mean latency {s['request_seconds'] / s['requests']:.2f}s/request"
    yield f"Tokens   {s['input_tokens']:,} in / {s['output_tokens']:,} out · estimate " + (
        f"${cost:.4f}" if cost is not None else "—"
    )
    for p in reversed(s.get("shadow_passes", [])):
        rows = p["rows"]
        pairs = [r for r in rows if r["alternative_rank"]]
        yield f"Shadow · pass {p['pass_no']} · {p['status']} · {len(rows)} ranked · {len(pairs)} comparisons (not fills)"
        for r in pairs:
            alt = rows[r["alternative_rank"] - 1]
            yield f"  {money(r['final_allocation'])} · selected #{r['rank']} {r['symbol']} vs declined #{alt['rank']} {alt['symbol']}"
    for v in reversed(s["verdicts"]):
        action = "UNAVAILABLE" if v.get("unavailable") else v.get("action")
        conf = v.get("confidence")
        confidence = f"{conf:.0f}%" if conf is not None and not v.get("unavailable") else "—"
        yield f"{v['symbol']}  {action} {confidence} · {v.get('articles', '—')} articles  {v.get('reason') or ''}"


def execution_lines(r):
    yield f"{r['submitted']} with broker ID · {counts(r['orders_by_state'])}"
    yield "Confirmed buy notional (known amounts only)  " + money(r["confirmed_buy_amount"])
    if r.get("confirmed_by_sleeve"):
        yield " · ".join(f"{key} {money(value)}" for key, value in r["confirmed_by_sleeve"].items())
    for o in r["orders"]:
        qty = o.get("filled_quantity")
        quantity = f"{qty:g}" if qty is not None else "—"
        yield f"{o['symbol']}  {o['side']}  {o['state']} · requested {money(o.get('requested_amount'))} / {o.get('requested_quantity', '—')} sh · filled {money(o.get('filled_amount'))} / {quantity} sh · {str(o.get('order_id') or 'no ID')[-8:]}"


def funnel_lines(r):
    for f in r["funnel"]:
        n = f.get("count")
        total = f.get("total")
        prefix = f"Pass {f['pass_no']} · " if f.get("pass_no") else ""
        delta = (
            f" / {total:,}  (−{total - n:,})"
            if total is not None and n is not None and total >= n
            else ""
        )
        yield f"{prefix}{f['label']}  {n}{delta}  {f.get('reason') or ''}"
    yield f"Recorded evaluations: {r['evaluations']} · {counts(r['actions'])}"
    yield "Rejected evaluations: " + counts(r["rejections"])
    yield "Broker states: " + counts(r["orders_by_state"])


def freshness_lines(r):
    rows = r.get("freshness", [])
    if not rows:
        yield "Waiting for provider checks. Cached-only runs skip refresh."
        return
    yield f"{'Source':<22}" + "".join(
        f"{title:>8}" for title in ("Hits", "Miss", "Old", "New", "Wait", "Fail", "Saved")
    )
    for x in rows:
        vals = "".join(
            f"{x.get(k, 0):>8,}"
            for k in ("hit", "miss", "expired", "refreshed", "deferred", "failed", "avoided")
        )
        yield f"{source_name(x['source']):<22}{vals}"
        notes = []
        if x.get("median_h") is not None:
            notes.append(f"Median age: {format_age(x['median_h'])}")
            notes.append(f"Oldest: {format_age(x.get('oldest_h'))}")
        if "seconds" in x:
            notes.append(f"Work: {elapsed(x['seconds'])}")
        if notes:
            yield "    " + " · ".join(notes)
        notes = []
        for k in ("incremental", "full", "rebuild", "invalid", "negative", "fallback", "stale"):
            if x.get(k):
                notes.append(f"{x[k]:,} {k}")
        if notes:
            yield "    " + " · ".join(notes)
    yield "Saved = skipped provider calls (Yahoo: symbols, broker fundamentals: batches)."
    yield "Old = expired at lookup. Wait = deferred. Work adds up overlapping tasks."
    for h in r.get("health", []):
        if h["status"] in ("degraded", "failed"):
            yield f"DEGRADED  {h['source']} · {h.get('detail', '')}"
    for message in r.get("stale", {}).values():
        yield "STALE  " + message


def health_lines(r):
    for h in r["health"]:
        yield f"{h['status'].upper():<9}  {h['source']}  {h.get('detail', '')}"
    for s in r.get("stale", {}).values():
        yield "STALE  " + s
    if not r["health"]:
        yield "No provider observations yet."


def runtime_lines(r):
    yield "Elapsed time  ·  Median uses up to 10 comparable runs"
    yield f"{'Stage':<22} {'This run':>12} {'Previous':>12} {'Median':>12}  Status"

    def duration(value):
        return "—" if value is None else elapsed(value)

    for stage in [dict(name="Total", seconds=r["seconds"], status=""), *r["stages"]]:
        key = stage["name"]
        base = r.get("baseline", {}).get(key, {})
        yield (
            f"{key:<22} {duration(stage['seconds']):>12} {duration(base.get('previous')):>12} "
            f"{duration(base.get('median')):>12}  {stage['status']}"
        )
        if stage.get("detail"):
            yield "  " + stage["detail"]
    yield f"Concurrent stage overlap: {elapsed(r['overlap_seconds'])} (not a measured speedup)"
    for h in r["health"]:
        if h.get("mode"):
            yield f"{h['source']}: {h['mode']} · {h.get('detail', '')}"
    for f in r["funnel"]:
        if "scored" in f["label"].lower() and f.get("count"):
            sec = next((x["seconds"] for x in r["stages"] if x["name"] == "Scoring"), None)
            if sec:
                yield f"Scoring: {1000 * sec / f['count']:.2f}s / 1,000 names"
            break


def summary_lines(r):
    yield f"{r['outcome']} · {elapsed(r['seconds'])} · {r['warnings']} warnings · {r['errors']} errors"
    yield from r["reasons"]
    issues = [h["source"] for h in r["health"] if h["status"] in ("degraded", "failed")]
    if issues:
        yield "Check data sources: " + ", ".join(issues)
    if r["command"] == "run":
        yield f"{r['evaluations']} evaluations · {len(r['decisions'])} distinct rows · {counts(r['actions'])}"
        yield "Skipped: " + counts(dict(list(r["rejections"].items())[:5]))
        yield from list(execution_lines(r))[:2]
        for order in r["orders"]:
            if order.get("state") != "filled":
                yield f"  {order['symbol']} {order['side']} · {order['state']}"
        for side in ("buy", "sell"):
            symbols = [
                o["symbol"] for o in r["orders"] if o["state"] == "filled" and o["side"] == side
            ]
            if symbols:
                yield f"{side.upper()} fills: " + ", ".join(symbols)
        if r["allocation"]:
            yield from list(allocation_lines(r["allocation"]))[:2]
        if r["sentiment"]["requests"] or r["sentiment"]["cached"] or r["sentiment"]["unavailable"]:
            yield from list(sentiment_lines(r["sentiment"]))[:3]
        yield f"Available cash: {money(r['opening'].get('cash'))} → {money(r['allocation'].get('cash'))}"
    baseline = r.get("baseline", {}).get("Total")
    if baseline:
        yield f"Previous {elapsed(baseline['previous'])} · median {elapsed(baseline['median'])} (n={baseline['n']})"
    if r["orders_by_state"].keys() & {"partial", "pending", "submitted", "unknown"}:
        yield "ATTENTION: Unresolved order states. Verify at the broker before any rerun."


def save(report):
    folder = directory()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    stem = folder / report["id"]

    def write(ext, text):
        target = Path(str(stem) + ext)
        atomic_write_text(target, text)
        target.chmod(0o600)

    write(".json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    lines = [f"# Daily Investor · {report['command']} · {report['mode']} · {report['started']}"]
    sections = [
        ("Outcome", summary_lines(report)),
        ("Orders · broker observations", execution_lines(report)),
        ("Opening allocation", allocation_lines(report["opening"])),
        ("Last allocation", allocation_lines(report["allocation"])),
        ("Candidate funnel", funnel_lines(report)),
        ("Sentiment", sentiment_lines(report["sentiment"])),
        ("Data health", health_lines(report)),
        ("Data Freshness", freshness_lines(report)),
        ("Timing", runtime_lines(report)),
        ("Attention", report.get("problems", [])),
    ]
    for title, body in sections:
        if report["command"] == "fetch-data" and title not in (
            "Outcome",
            "Data health",
            "Data Freshness",
            "Timing",
            "Attention",
        ):
            continue
        lines.extend(["", f"## {title}", ""])
        lines.extend("    " + line for line in body)
    if report["decisions"]:
        lines += ["", "## Latest decision per symbol and role (not fills)", ""]
        for row in sorted(
            report["decisions"],
            key=lambda x: (x["final_action"] == "HOLD", x.get("candidate_rank") or 99999),
        ):
            lines.append(
                f"    {row['symbol']}  {row['final_action']}  {row['record_type']}  rank {row.get('candidate_rank') or '—'}  risk {risk_label(row)}  {reason(row)}  ×{row['checks']}"
            )
    write(".md", "\n".join(lines) + "\n")
    return str(stem) + ".md"
