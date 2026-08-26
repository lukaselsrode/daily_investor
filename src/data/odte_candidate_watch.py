"""0DTE candidate watch — pre-entry HAWK lane, PURE/OFFLINE, places NO orders.

This module sits between broad scan/watchdog and entry-gate promotion. Once a potential setup is on
the board, it can be watched with faster cadence until it either confirms entry or degrades. It is
intentionally decision-only: NO broker calls, NO network, NO LLM, and ``execution_allowed`` is always
False. The live manager must still build/promote an entry gate and perform broker review before any
order.

VEHICLE LOCK (2026-07-23 delayed-fill remediation): the watched candidate carries an explicit
``selected_vehicle`` + ``selection_reason`` + ``relative_strength_rank`` + ``selection_timestamp``
and a ``candidate_fingerprint`` (persisted into ``active_candidate.json``). A vehicle-score
contract for ANOTHER underlying is a HARD mismatch (``DEGRADED_NO_TRADE``), never an equivalent
substitute — switching QQQ→SPY (or any cross-underlying swap) invalidates the current candidate and
requires a fresh watch/score/gate/lease cycle; the new cycle mints a NEW fingerprint, which
invalidates any lease bound to the old one. Broad-market disagreement stays confidence/risk context
(dissenters in ``checks``); it can never silently select a different vehicle.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from core.paths import ODTE_DATA_DIR, atomic_write_text
from data import odte_breadth as breadth
from data.odte_config import (
    A_PLUS_MIN_BREADTH,
    A_PLUS_MIN_CONFIRMATIONS,
    B_PLUS_MAX_DISSENTERS,
    B_PLUS_MIN_CONFIRMATIONS,
    BREADTH_MIN_SCORE,
    E0_CONFIRM_WINDOW_MINUTES,
    ENTRY_FAMILY,
    EXECUTABLE_UNIVERSE,
    SCAN_UNIVERSE,
)

# E0-15MIN raced stop geometry (frozen study spec — see data/odte_e0.py). The measured 60.9%
# holdout win rate is conditional on this exact adverse distance; a tighter stop (e.g. the
# 15-min range edge) would stop out trades the race counted as wins.
from data.odte_e0 import E0_ADVERSE_PTS, E0_VEHICLE_PREFERENCE, e0_vehicle_stop

SCHEMA_VERSION = 1
DEFAULT_STATE_DIR = ODTE_DATA_DIR
# PER-TICK SNAPSHOTS, NEVER STABLE STATE (2026-08-07). Both files are written by THIS module and
# by `odte_convert`, sequentially within one controller tick. That is the atomic re-check working
# as designed, not a race: on 2026-08-07 this lane wrote CONFIRM_ENTRY at 15:29:14 and convert
# correctly overwrote it with KEEP_WATCHING at 15:30:03 once the tape had decayed 49 seconds later.
# Any reader that treats these as durable state — rather than as "what the last evaluation
# concluded" — is the bug. `odte_convert`'s module docstring carries the full order-flow map.
ACTIVE_CANDIDATE_FILENAME = "active_candidate.json"
CANDIDATE_DECISION_FILENAME = "candidate_decision.json"

# Scan universe: tape counted for confirmation/dissent. Executable universe: the
# only symbols a candidate may CONVERT on (XSP tape confirms but never converts —
# broker liquidity for this account is unproven).
ETF_UNIVERSE = SCAN_UNIVERSE
_ET = ZoneInfo("America/New_York")
_SESSION_OPEN_ET = (9, 30)
CONFIRM_ENTRY = "CONFIRM_ENTRY"
KEEP_WATCHING = "KEEP_WATCHING"
DEGRADED_NO_TRADE = "DEGRADED_NO_TRADE"
EXPIRED_NO_CONFIRMATION = "EXPIRED_NO_CONFIRMATION"
BROKER_BLOCKED = "BROKER_BLOCKED"

_BULLISH = {"bullish", "call", "calls", "up", "long_call"}
_BEARISH = {"bearish", "put", "puts", "down", "long_put"}


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


def _load_json(path: str | None, raw_json: str | None, default: dict | None = None) -> dict:
    if raw_json:
        obj = json.loads(raw_json)
    elif path:
        obj = json.loads(Path(os.path.expanduser(path)).read_text())
    else:
        return dict(default or {})
    if not isinstance(obj, dict):
        raise ValueError("payload must be a JSON object")
    return obj


def _parse_ts(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _norm_direction(value: Any) -> str | None:
    s = str(value or "").strip().lower()
    if s in _BULLISH:
        return "bullish"
    if s in _BEARISH:
        return "bearish"
    return None


def _norm_symbol(value: Any) -> str | None:
    if not value:
        return None
    return str(value).strip().upper()


# Snapshot reading now lives in odte_breadth so this lane and the day-regime lane cannot drift apart
# again (2026-08-07). These stay as thin adapters because the call sites below pass a resolved block
# around rather than a (market, symbol) pair.
_symbol_block = breadth.symbol_block
_bool_field = breadth._bool_field


def _orb_state(block: dict) -> str:
    return str(block.get("orb_state") or block.get("opening_range_state") or "").lower()


def _above_vwap(market: dict, symbol: str | None) -> bool | None:
    block = _symbol_block(market, symbol)
    return _bool_field(block, "above_vwap")


def _spot(market: dict, symbol: str | None) -> float | None:
    block = _symbol_block(market, symbol)
    for key in ("last", "price", "spot", "mark"):
        n = _num(block.get(key))
        if n is not None:
            return n
    return None


def _vixy_weak(market: dict) -> bool:
    """Volatility supports calls. Mutually exclusive with `_vixy_firming` since 2026-08-07."""
    return breadth.vol_bias(market) < 0


def _vixy_firming(market: dict) -> bool:
    """Volatility supports puts. Mutually exclusive with `_vixy_weak` since 2026-08-07."""
    return breadth.vol_bias(market) > 0


def _day_verdict(market: dict, day_score: dict) -> str:
    return str(day_score.get("verdict") or market.get("day_score") or market.get("day_verdict") or "").upper()


def _minutes_to_close(market: dict, now: datetime | None = None) -> float | None:
    mtc = _num(market.get("minutes_to_close") or market.get("minutes_to_close_et"))
    if mtc is not None:
        return mtc
    # DERIVED CLOCK (2026-08-05): snapshots that lose minutes_to_close must not disable the
    # late-day A+ rule — during RTH the wall clock is authoritative.
    from data.odte_day_score import derived_minutes_to_close
    return derived_minutes_to_close(now)


def _candidate_age_minutes(candidate: dict, now: datetime) -> float | None:
    """Watch-clock age, SESSION-ANCHORED (2026-08-05): a candidate minted pre-open on the SAME
    ET day starts its clock at the 09:30 bell, not at mint — the phantom created 09:01 burned
    its whole 20-minute TTL before the market opened and expired at 09:22. A candidate from a
    PRIOR ET day keeps its raw (huge) age and expires immediately, as it must."""
    # NO TIMESTAMP MEANT NO CLOCK, AND NO CLOCK MEANT IMMORTAL (2026-08-11). The watchdog's
    # synthetic scorecard persists into active_candidate.json carrying ticker+direction but only an
    # `updated_at` — none of the three keys below. Age was therefore None, the TTL could never
    # retire it, and `_extract_candidate` early-returns on anything with a ticker. Replayed against
    # a PERFECT next-session tape (breadth 6, three fully aligned, zero dissent) the leftover
    # answered KEEP_WATCHING where the identical tape with no candidate answered CONFIRM_ENTRY.
    # 2026-08-11 escaped only because the SCAN-state next_command omits CANDIDATE=; the prompt's
    # canonical form includes it.
    #
    # The fix is the CLOCK, not the synthetic guard: a synthetic must still never confirm inside its
    # TTL (tests pin that), but it must be able to EXPIRE, at which point the 2026-08-05 expiry
    # fall-through already re-seeds a fresh identity-bound candidate from the live tape in the same
    # run. `updated_at`/`selection_timestamp` rank last so a real `created_at` always wins.
    created = _parse_ts(candidate.get("created_at") or candidate.get("ts")
                        or candidate.get("generated_at") or candidate.get("selection_timestamp")
                        or candidate.get("updated_at"))
    if created is None:
        return None
    created_et = created.astimezone(_ET)
    now_et = now.astimezone(_ET)
    if created_et.date() == now_et.date():
        session_open = now_et.replace(hour=_SESSION_OPEN_ET[0], minute=_SESSION_OPEN_ET[1],
                                      second=0, microsecond=0)
        if created_et < session_open:
            start = min(session_open, now_et)   # pre-open now: the clock simply hasn't started
            return (now_et - start).total_seconds() / 60.0
    return (now - created).total_seconds() / 60.0


def _is_synthetic_scorecard(candidate: dict) -> bool:
    """The watchdog's market-scorecard placeholder: a direction hint with no executable contract."""
    return (str(candidate.get("source") or "").lower() == "market_scorecard"
            or candidate.get("synthetic_market_scorecard") is True)


def _e0_fire(market: dict, direction: str | None, now: datetime) -> tuple[dict, float | None]:
    """The snapshot's E0 first-break fire for `direction` (or the EARLIEST fire when direction is
    None), plus its age in minutes since the signal bar closed. ({}, None) when nothing fired.
    The fire is authored by execution/odte_tape.e0_signals — this module only reads it."""
    fires = market.get("e0") if isinstance(market.get("e0"), dict) else {}
    rows = []
    for d, fire in fires.items():
        if not isinstance(fire, dict):
            continue
        if direction is not None and str(d).lower() != direction:
            continue
        fired = _parse_ts(fire.get("fired_at"))
        if fired is None:
            continue
        rows.append((fired, {**fire, "direction": str(d).lower()}))
    if not rows:
        return {}, None
    fired, fire = min(rows, key=lambda r: r[0])
    return fire, round((now - fired).total_seconds() / 60.0, 1)


def _extract_candidate(candidate: dict, market: dict, now: datetime | None = None) -> dict:
    """Return an explicit candidate or a simple ETF tape candidate from market-only inputs."""
    now = now or datetime.now(timezone.utc)
    cand = dict(candidate or {})
    sym = _norm_symbol(cand.get("ticker") or cand.get("underlying") or cand.get("symbol"))
    direction = _norm_direction(cand.get("direction") or cand.get("option_type"))
    # NOTE (2026-08-07, investigated and deliberately NOT changed): a synthetic market_scorecard
    # candidate carries ticker+direction, so it early-returns here and holds the vehicle slot while
    # the tape lane never runs behind it — measured live, the same tape read KEEP_WATCHING with the
    # placeholder in the slot and CONFIRM_ENTRY with the slot empty. Letting it fall through to the
    # tape lane looks like the fix and is NOT: the tape lane mints `{ticker, direction, source}`
    # with no option_id (that arrives from the vehicle-score contract), so the candidate would
    # confirm into precisely the `option_id=—` conversion posture the scan-only guard downstream
    # exists to prevent. The real fix is to give the placeholder an exact contract before it can
    # hold the slot, which belongs to the scan/vehicle lane. Until then the cost is bounded to one
    # watch TTL by the expiry ordering fix (290d01d), which is the safe half of the problem.
    if sym and direction:
        cand["ticker"] = sym
        cand["direction"] = direction
        return cand

    # Tape-only ETF lane: choose the strongest visible ETF candidate without social dependency.
    # Iterates only the EXECUTABLE universe so it never manufactures a scan-only (XSP) candidate.
    if market.get("candidate") and isinstance(market.get("candidate"), dict):
        return _extract_candidate(market["candidate"], market, now)
    # E0-15MIN family: the tape lane mints from the first-break fire, never from 30-min
    # alignment — waiting for alignment IS the lateness the family exists to remove. The VEHICLE
    # is the first affordable index (E0_VEHICLE_PREFERENCE — 2026-08-26 autopsy: three fresh
    # SPY-pinned confirms in a row died in convert's budget_check because near-money SPY 0DTE
    # cannot fit 0.30 x $242 BP); the signal and race stay SPY-referenced, the stop translates
    # into the vehicle's frame (odte_e0.e0_vehicle_stop). Fires outside the confirm window mint
    # nothing (a candidate that could never confirm would only anchor the freshness clock and
    # burn detector cycles).
    if ENTRY_FAMILY == "e0_15min":
        fire, age = _e0_fire(market, None, now)
        if fire and age is not None and 0.0 <= age <= E0_CONFIRM_WINDOW_MINUTES:
            vehicle = next((s for s in E0_VEHICLE_PREFERENCE if s in EXECUTABLE_UNIVERSE),
                           "SPY")
            return {"ticker": vehicle, "direction": fire["direction"],
                    "source": "e0_15min_tape"}
        return cand
    for etf in EXECUTABLE_UNIVERSE:
        block = _symbol_block(market, etf)
        if not block:
            continue
        above = _above_vwap(market, etf)
        orb = _orb_state(block)
        if above is True and orb == "above" and _vixy_weak(market):
            return {"ticker": etf, "direction": "bullish", "source": "etf_momentum_tape"}
        if above is False and orb == "below" and _vixy_firming(market):
            return {"ticker": etf, "direction": "bearish", "source": "etf_momentum_tape"}
    return cand


def _confirmation_counts(market: dict, direction: str) -> tuple[int, list[str], list[str]]:
    """Count ETF tape confirmers and DISSENTERS for `direction`. A confirmer is above VWAP + above ORB
    (bullish) / below + below (bearish). A dissenter must carry a DEFINITIVE opposite read — its VWAP
    side must be present; missing/partial tape (XSP snapshots routinely lack VWAP/ORB fields) is
    neutral, never a silent veto. A+ confirmation (CHOP / late-day) requires zero dissenters.

    Kept as-is for every existing caller; `_breadth` below carries the graded view that the
    confirmation threshold now reads. The two are the same bucketing — `hits` is the fully aligned
    set, `dissents` the opposed set — so this remains the honest "how many indices fully agree".
    """
    buckets = breadth.breadth(market, direction, ETF_UNIVERSE)
    return len(buckets["full"]), list(buckets["full"]), list(buckets["opposed"])


def _breadth(market: dict, direction: str) -> dict:
    """Graded tape breadth: VWAP side + opening-range side, summed over the scan universe.

    The binary confirmer count discarded the half-aligned case entirely — an index above VWAP but
    still inside its opening range counted neither for nor against. On a gap-and-range day that is
    the modal state of the laggards, so a leader-led breakout stalled at 1-of-3 forever while the
    day-regime lane graded the very same tape a clean trend day (2026-08-07, SPY 773C, 45 minutes
    in WATCHING_CONFIRMATION). Grading the halves lets those two lanes agree.
    """
    return breadth.breadth(market, direction, ETF_UNIVERSE)


def _invalidation(market: dict, symbol: str, direction: str) -> dict | None:
    """The level that kills the thesis, with an ACCEPTANCE BUFFER, computed at confirmation.

    2026-08-07, from the loop's own postmortem of iwm-20260807-301c-scalp-6a761e01: "Post-fill
    invalidation was hand-derived at the exact ORB boundary instead of being carried from a
    pre-entry machine-readable plan." Candidate-watch emitted no stop at all, so the agent invented
    one after the fill and picked the breakout level itself — making the entry trigger and the exit
    stop the SAME price. IWM entered at 301.205 (1.5c through a 301.19 opening-range high) and
    stopped at 301.18 (1c under it): the whole trade lived and died inside 2.5 cents, never traded
    green, and realized -$8.

    The buffer mirrors `_accepted_wall`, which already refuses to treat a bare level crossing as
    acceptance. A thesis is dead when price gives back the breakout AND the buffer — not when it
    ticks across the line. Returns None when the snapshot carries no opening range, so a missing
    field can never masquerade as a stop at 0.
    """
    # E0-15MIN carries the RACED stop geometry, not the range edge: the measured 60.9% holdout
    # win rate is conditional on adverse = E0_ADVERSE_PTS from the signal bar's SPY close. The
    # 15-min range edge sits tighter than that on most fires, and a tighter stop kills trades
    # the race counted as wins (dip through the breakout, then run).
    if ENTRY_FAMILY == "e0_15min":
        fires = market.get("e0") if isinstance(market.get("e0"), dict) else {}
        fire = _dict(fires.get(direction))
        stop = e0_vehicle_stop(fire, symbol)
        if stop is None or stop <= 0:
            return None
        refs = fire.get("refs") if isinstance(fire.get("refs"), dict) else {}
        return {"underlying_stop": stop,
                f"{symbol.lower()}_stop": stop,
                "e0_ref": _num(fire.get("ref")),
                "e0_vehicle_ref": _num(refs.get(symbol)) or _num(fire.get("ref")),
                "basis": ("E0-15MIN raced geometry translated into the vehicle's frame: the "
                          f"same percentage move as SPY -/+ {E0_ADVERSE_PTS:g} pts from the "
                          "signal bar (frozen study spec 2026-08-21); tighter stops invalidate "
                          "the measured win rate")}
    block = _symbol_block(market, symbol)
    level = _num(block.get("orb_high") if direction == "bullish" else block.get("orb_low"))
    if level is None or level <= 0:
        return None
    buffer = max(0.03, level * 0.0002)
    stop = level - buffer if direction == "bullish" else level + buffer
    return {"underlying_stop": round(stop, 4),
            f"{symbol.lower()}_stop": round(stop, 4),
            "orb_level": level,
            "acceptance_buffer": round(buffer, 4),
            "basis": ("thesis dies when the underlying gives back the opening-range breakout PLUS "
                      "an acceptance buffer — never on a bare touch of the level that triggered "
                      "entry (2026-08-07 whipsaw remediation)")}


def _pin_wall(candidate: dict, gamma: dict) -> float | None:
    contract = _dict(candidate.get("contract"))
    strike = _num(candidate.get("strike") or candidate.get("strike_price") or contract.get("strike") or
                  contract.get("strike_price"))
    direction = _norm_direction(candidate.get("direction") or candidate.get("option_type"))
    pin = _dict(gamma.get("pin_risk"))
    level = str(pin.get("level") or gamma.get("pin_risk") or "").lower()
    walls = [gamma.get("max_gamma_strike")]
    if direction == "bullish":
        walls.append(gamma.get("call_wall"))
    elif direction == "bearish":
        walls.append(gamma.get("put_wall"))
    for wall in walls:
        w = _num(wall)
        if w is not None and strike is not None and abs(w - strike) < 0.01 and level in {"high", "medium_high", "elevated"}:
            return w
    return None


def _accepted_wall(candidate: dict, market: dict, wall: float, direction: str) -> bool:
    if candidate.get("accepted_above_wall") is True or candidate.get("retest_hold") is True:
        return True
    sym = _norm_symbol(candidate.get("ticker") or candidate.get("underlying") or candidate.get("symbol"))
    spot = _spot(market, sym)
    if spot is None:
        return False
    buffer = max(0.03, wall * 0.0002)
    if direction == "bullish":
        return spot >= wall + buffer
    return spot <= wall - buffer


def _relative_strength_rank(market: dict, direction: str, symbol: str) -> int | None:
    """1-based tape-alignment rank of `symbol` among the ETF universe for `direction` (VWAP side +
    ORB side, deterministic, ties broken by universe order). Descriptive selection context only —
    never execution authority."""
    scores: list[tuple[str, int]] = []
    for etf in ETF_UNIVERSE:
        block = _symbol_block(market, etf)
        if not block:
            continue
        above = _bool_field(block, "above_vwap")
        orb = _orb_state(block)
        if direction == "bullish":
            score = int(above is True) + int(orb == "above")
        else:
            score = int(above is False) + int(orb == "below")
        scores.append((etf, score))
    names = [name for name, _ in scores]
    if symbol not in names:
        return None
    ranked = sorted(scores, key=lambda t: (-t[1], ETF_UNIVERSE.index(t[0])))
    return 1 + [name for name, _ in ranked].index(symbol)


def _lock_vehicle(cand: dict, symbol: str, direction: str, market: dict, now: datetime,
                  contract: dict | None = None) -> dict:
    """Stamp the exact VEHICLE/CONTRACT LOCK onto the candidate.

    The candidate fingerprint binds one selected underlying AND one exact option id/expiry/strike/type.
    A contract switch requires a new candidate cycle and fingerprint; affordability never permits an
    unjournaled strike substitution after confirmation.
    """
    out = dict(cand)
    out["ticker"] = symbol
    out["direction"] = direction
    out["selected_vehicle"] = symbol
    contract = _dict(contract)
    exact_fields = {
        "option_id": contract.get("option_id") or contract.get("id") or contract.get("occ_symbol"),
        "expiration_date": contract.get("expiration_date") or contract.get("expiration"),
        "strike_price": contract.get("strike_price") or contract.get("strike"),
        "option_type": contract.get("option_type") or contract.get("type"),
    }
    prior_identity = (
        out.get("option_id") or out.get("id") or out.get("occ_symbol"),
        out.get("expiration_date") or out.get("expiration"),
        out.get("strike_price") or out.get("strike"),
        str(out.get("option_type") or out.get("type") or "").lower() or None,
    )
    next_identity = (
        exact_fields["option_id"], exact_fields["expiration_date"], exact_fields["strike_price"],
        str(exact_fields["option_type"] or "").lower() or None,
    )
    if (all(value is not None for value in next_identity)
            and any(value is not None for value in prior_identity)
            and prior_identity != next_identity):
        out["selection_timestamp"] = now.isoformat()
        out["selection_reason"] = "exact_contract_switch_new_candidate_cycle"
    for name, value in exact_fields.items():
        if value is not None and value != "":
            out[name] = value
    out.setdefault("selection_reason",
                   str(out.get("source") or "explicit_candidate"))
    out["relative_strength_rank"] = _relative_strength_rank(market, direction, symbol)
    # BIRTH TIMESTAMP (2026-08-07). Only the expiry fall-through stamped `created_at`, so a
    # candidate the tape lane minted from an empty slot carried none — `_candidate_age_minutes`
    # returned None for it and the watch TTL never applied. It would have sat in the slot until
    # something else displaced it. Stamp it here, where every candidate is locked, and BEFORE the
    # selection_timestamp default below so the two agree and the fingerprint is unchanged.
    out.setdefault("created_at", now.isoformat(timespec="seconds"))
    out.setdefault("selection_timestamp",
                   str(out.get("created_at") or out.get("ts") or out.get("generated_at")
                       or now.isoformat(timespec="seconds")))
    from data.odte_execution_policy import candidate_fingerprint
    out["candidate_fingerprint"] = candidate_fingerprint(out)
    return out


def evaluate_candidate_watch(candidate: dict | None = None, *, market: dict | None = None,
                             day_score: dict | None = None, vehicle_score: dict | None = None,
                             gamma_map: dict | None = None, broker_health: dict | None = None,
                             now: datetime | None = None, max_watch_minutes: int = 20) -> dict:
    """Pure pre-entry decision. Never authorizes execution; only says whether to keep watching."""
    now = now or datetime.now(timezone.utc)
    market = _dict(market)
    day_score = _dict(day_score)
    vehicle_score = _dict(vehicle_score)
    gamma_map = _dict(gamma_map)
    broker = _dict(broker_health)
    cand = _extract_candidate(_dict(candidate), market, now)

    sym = _norm_symbol(cand.get("ticker") or cand.get("underlying") or cand.get("symbol"))
    direction = _norm_direction(cand.get("direction") or cand.get("option_type"))
    reasons: list[str] = []
    checks: dict[str, Any] = {}

    from data.social_sentiment import is_restricted_underlying
    if not sym or sym not in EXECUTABLE_UNIVERSE:
        decision = DEGRADED_NO_TRADE if sym else KEEP_WATCHING
        reasons.append(f"candidate not in executable universe {'/'.join(EXECUTABLE_UNIVERSE)}"
                       if sym else "no candidate yet")
        return _payload(decision, cand, reasons, checks, now)
    if is_restricted_underlying(sym):
        reasons.append("restricted employer symbol")
        return _payload(DEGRADED_NO_TRADE, cand, reasons, checks, now)
    if not direction:
        reasons.append("candidate direction missing")
        return _payload(KEEP_WATCHING, cand, reasons, checks, now)
    # EXPIRY IS CHECKED BEFORE EVERY OTHER DISPOSITION (2026-08-07). It used to sit below the
    # synthetic-scorecard refusal, so a synthetic candidate could never age out: it returned
    # KEEP_WATCHING forever, and because `_extract_candidate` early-returns on anything carrying
    # ticker+direction, its immortal identity kept the tape lane from ever minting an executable
    # candidate. Same failure the 2026-08-05 fall-through below was written to cure — this path
    # simply never reached it. Observed live: a 12:45 ET scorecard candidate still KEEP_WATCHING
    # at 13:08 (24m against a 20m TTL) and unchanged when evaluated three hours forward.
    age = _candidate_age_minutes(cand, now)
    if age is not None and age > max_watch_minutes:
        checks["age_minutes"] = round(age, 1)
        reasons.append(f"candidate expired ({age:.0f}m > {max_watch_minutes}m)")
        # EXPIRY FALL-THROUGH (2026-08-05): the old short-circuit returned EXPIRED without ever
        # reading the tape, and the expired identity then blocked the tape-only ETF lane for the
        # rest of the session (68 blind ticks). Expiry now closes the OLD cycle and, in the SAME
        # run, lets the live tape manufacture a FRESH candidate (new identity, new clock).
        fresh = _extract_candidate({}, market, now)
        if fresh.get("ticker") and _norm_direction(fresh.get("direction")):
            fresh.setdefault("created_at", now.isoformat(timespec="seconds"))
            payload = evaluate_candidate_watch(
                fresh, market=market, day_score=day_score, vehicle_score=None,
                gamma_map=gamma_map, broker_health=broker_health, now=now,
                max_watch_minutes=max_watch_minutes)
            payload["reasons"] = [
                f"prior candidate {sym} {direction} expired ({age:.0f}m > {max_watch_minutes}m)"
                " — tape lane re-seeded a fresh cycle", *payload.get("reasons", [])]
            payload["prior_candidate_expired"] = True
            return payload
        return _payload(EXPIRED_NO_CONFIRMATION, cand, reasons, checks, now)

    # The watchdog's synthetic market scorecard exists only to keep the tape loop warm. It is not
    # an identity-bound vehicle candidate and must never be promoted to CONFIRM_ENTRY merely because
    # ETF breadth happens to align; doing so creates a conversion posture with option_id=—.
    if _is_synthetic_scorecard(cand):
        reasons.append("synthetic market_scorecard is scan-only; executable contract candidate required")
        return _payload(KEEP_WATCHING, cand, reasons, checks, now)

    # VEHICLE LOCK: pin the selected vehicle + fingerprint on the candidate the moment identity is
    # known, so every downstream artifact (active_candidate.json, gate, lease) binds to ONE vehicle.
    cand = _lock_vehicle(cand, sym, direction, market, now,
                         contract=_dict(vehicle_score.get("contract")))
    checks["selected_vehicle"] = sym
    checks["candidate_fingerprint"] = cand.get("candidate_fingerprint")

    # HARD MISMATCH: a vehicle-score contract for another underlying is never an equivalent
    # substitute (the QQQ-thesis→SPY-contract failure). Degrade — a switch requires a FRESH
    # watch/score/gate/lease cycle for the new underlying.
    contract = _dict(vehicle_score.get("contract"))
    contract_underlying = _norm_symbol(contract.get("underlying") or contract.get("symbol")
                                       or contract.get("chain_symbol"))
    if contract_underlying and contract_underlying != sym:
        checks["vehicle_underlying"] = contract_underlying
        reasons.append(f"vehicle underlying mismatch: contract {contract_underlying} != candidate "
                       f"{sym} — hard mismatch; a vehicle switch requires a fresh "
                       "watch/score/gate/lease cycle")
        return _payload(DEGRADED_NO_TRADE, cand, reasons, checks, now)

    if broker.get("blocked") is True or broker.get("execution_lane") == "blocked":
        reasons.append("broker/review lane blocked")
        return _payload(BROKER_BLOCKED, cand, reasons, checks, now)

    day = _day_verdict(market, day_score)
    checks["day_verdict"] = day or None
    # E0-15MIN trades through AVOID by design: the study corpus had no day filter, so its measured
    # edge already INCLUDES whatever days day_score would have vetoed — adding the filter here
    # would be untested spec drift (the clock-pollution lesson: literal extra rules veto winners).
    # The verdict still journals above for the forward record.
    if day == "AVOID" and ENTRY_FAMILY != "e0_15min":
        reasons.append("day_score=AVOID")
        return _payload(DEGRADED_NO_TRADE, cand, reasons, checks, now)

    veh = str(vehicle_score.get("verdict") or "").upper()
    if veh == "BAD_BET":
        reasons.append("vehicle_score=BAD_BET")
        return _payload(DEGRADED_NO_TRADE, cand, reasons, checks, now)

    underlying_above = _above_vwap(market, sym)
    underlying_orb = _orb_state(_symbol_block(market, sym))
    buckets = _breadth(market, direction)
    confirmations, confirmers, dissenters = (len(buckets["full"]), list(buckets["full"]),
                                             list(buckets["opposed"]))
    breadth_score = buckets["score"]
    checks.update({"underlying_above_vwap": underlying_above,
                   "underlying_orb_state": underlying_orb,
                   "confirmations": confirmations,
                   "confirmers": confirmers,
                   "half_confirmers": list(buckets["half"]),
                   "breadth_score": breadth_score,
                   "breadth_required": BREADTH_MIN_SCORE,
                   "dissenters": dissenters,
                   "vixy_weak": _vixy_weak(market),
                   "vixy_firming": _vixy_firming(market),
                   "minutes_to_close": _minutes_to_close(market, now)})
    # 2026-08-07: the mutual-exclusion fix landed (odte_breadth.vol_bias — the VWAP side wins, day
    # change is only a tiebreak), so `vixy_weak` and `vixy_firming` can no longer both be true and
    # `vixy_conflict` is unreachable by construction. The information it carried is kept: when the
    # VWAP side and the day change disagree, that is now recorded as `vixy_divergence`. First
    # observed live 2026-08-07 15:54:42, one tick after the flag was predicted on 2026-08-05.
    if breadth.vol_divergence(market):
        checks["vixy_divergence"] = True

    if ENTRY_FAMILY == "e0_15min":
        # E0-15MIN confirm: the snapshot's first-break fire for this direction, inside the
        # confirm window, on the SPY candidate the mint lane produced. No breadth, no VIXY, no
        # 30-min ORB — each of those is a later confirmation the lateness ladder measured as
        # edge-destroying (holdout: E0 60.9% scalp vs 3-of-3 alignment 33.3%). They all still
        # journal in `checks` above for the forward record. No tape invalidation either: the
        # study raced every fire; the window is the only expiry.
        fire, fire_age = _e0_fire(market, direction, now)
        checks["entry_family"] = "e0_15min"
        if fire:
            checks["e0_symbol"] = fire.get("symbol")
            checks["e0_fired_at"] = fire.get("fired_at")
            checks["e0_ref"] = fire.get("ref")
            checks["e0_signal_age_minutes"] = fire_age
        invalidated = False
        confirmed = (sym in E0_VEHICLE_PREFERENCE and bool(fire) and fire_age is not None
                     and 0.0 <= fire_age <= E0_CONFIRM_WINDOW_MINUTES)
        if fire and not confirmed and fire_age is not None and fire_age > E0_CONFIRM_WINDOW_MINUTES:
            reasons.append(f"e0 fire aged out ({fire_age:.1f}m > {E0_CONFIRM_WINDOW_MINUTES:g}m "
                           "confirm window) — entering late is the measured failure mode")
    elif direction == "bullish":
        invalidated = underlying_above is False or underlying_orb == "below"
        confirmed = (underlying_above is True and underlying_orb == "above"
                     and breadth_score >= BREADTH_MIN_SCORE and _vixy_weak(market))
    else:
        invalidated = underlying_above is True and underlying_orb == "above"
        confirmed = (underlying_above is False and underlying_orb == "below"
                     and breadth_score >= BREADTH_MIN_SCORE and _vixy_firming(market))

    if invalidated:
        reasons.append(f"{sym} tape invalidated {direction} candidate")
        return _payload(DEGRADED_NO_TRADE, cand, reasons, checks, now)

    # Confirmation tiers. A+ = confirmed underlying, a full-alignment-grade breadth score, ZERO
    # dissenters — demanded in the late-day window, where a marginal read fails. B+ = confirmed with
    # the base breadth score and at most 1 definitive dissenter — tradeable on CHOP days at HALF size
    # (the 2026-07-27..31 zero-trade week showed CHOP-with-directional-tape days are the modal setup;
    # A+-or-nothing left them all unconverted). The tier rides the candidate into gate/lease, where
    # it halves the debit fraction.
    #
    # TIER EVIDENCE IS COUNTED IN FULLY ALIGNED INDICES, NOT BREADTH POINTS (2026-08-07). Grading
    # half-alignment was meant to change WHETHER a leader-led tape converts — not how large it
    # trades, and not what escapes the daily cap. Scoring the tiers off breadth alone did both by
    # accident: a lone full confirmer plus two halves scores the same 4 as two full confirmers, so
    # it inherited the 60% debit fraction that previously required two; and 2 full + 2 halves
    # reaches 6, which would have handed A+ — and with it the `daily_budget_aplus_uncapped`
    # exemption — to a tape that has never satisfied the 3-confirmer bar. Both tiers therefore
    # require the breadth score AND the original count of FULLY aligned indices. Entry loosens;
    # size and the budget exemption do not.
    full_confirmers = len(confirmers)
    a_plus = (confirmed and breadth_score >= A_PLUS_MIN_BREADTH
              and full_confirmers >= A_PLUS_MIN_CONFIRMATIONS and not dissenters)
    b_plus = (confirmed and breadth_score >= BREADTH_MIN_SCORE
              and len(dissenters) <= B_PLUS_MAX_DISSENTERS)
    # Half-alignment-derived breadth sizes at the B+ rail even on a GOOD_DAY: it is genuinely
    # weaker evidence than the two fully aligned indices that used to be the price of admission.
    half_derived = full_confirmers < B_PLUS_MIN_CONFIRMATIONS
    tier = ("a_plus" if a_plus
            else "b_plus" if (b_plus and (day == "CHOP" or half_derived))
            else "full")
    if ENTRY_FAMILY == "e0_15min":
        # Narrow rail by construction: a first break is the THINNEST evidence the chain accepts,
        # so it always takes b_plus sizing (half debit fraction, DEFAULT_MAX_CONTRACTS ceiling)
        # and can never reach the a_plus budget exemption. Routing weaker evidence to a narrower
        # rail is the one direction that is always safe.
        a_plus, b_plus, tier = False, True, "b_plus"
    # JOURNALED tier is None until confirmation (2026-08-18): the ladder's else-branch reads
    # "full" for an UNCONFIRMED candidate — zero evidence — and scan events journaling that
    # misled analytics and a live investigation. The internal `tier` variable keeps the ladder
    # value because the midday fence and CHOP checks below evaluate it (and at confirm time it
    # is real); only what unconfirmed events ADVERTISE changes.
    checks["tier"] = tier if confirmed else None
    checks["tier_basis"] = {"full_confirmers": full_confirmers,
                            "breadth_score": breadth_score,
                            "half_derived": half_derived}

    mtc = _minutes_to_close(market, now)
    if mtc is not None and mtc < 45 and not a_plus:
        reasons.append("late-day window requires A+ confirmation")
        return _payload(KEEP_WATCHING, cand, reasons, checks, now)

    # W33 MIDDAY FENCE (2026-08-14, pre-registered): the 13:00-15:30 ET entry bucket is 1 win in 6
    # for -$49, and b_plus is the tier that carried it. After the configured ET hour a NEW entry
    # must be tier >= full; a_plus/full still pass, so a genuinely aligned afternoon tape trades.
    # Code default 0 = fence off; cfg/config.yaml arms it at 13.
    from data.odte_config import MIDDAY_FULL_TIER_AFTER_ET_HOUR
    if MIDDAY_FULL_TIER_AFTER_ET_HOUR > 0 and now is not None:
        et_now = now.astimezone(_ET)
        if (et_now.hour + et_now.minute / 60.0) >= MIDDAY_FULL_TIER_AFTER_ET_HOUR \
                and tier not in ("a_plus", "full"):
            reasons.append(f"midday window (after {MIDDAY_FULL_TIER_AFTER_ET_HOUR:g}:00 ET) "
                           "requires full-tier confirmation")
            return _payload(KEEP_WATCHING, cand, reasons, checks, now)

    if day == "CHOP" and not a_plus and not b_plus:
        reasons.append("CHOP requires at least B+ ETF confirmation")
        return _payload(KEEP_WATCHING, cand, reasons, checks, now)

    wall = _pin_wall(cand, gamma_map)
    if wall is not None:
        checks["pin_wall"] = wall
        if not _accepted_wall(cand, market, wall, direction):
            reasons.append("pin/call-wall acceptance required before entry confirmation")
            return _payload(KEEP_WATCHING, cand, reasons, checks, now)

    if confirmed:
        # Stamp the sizing tier and the CHASE-BAND ANCHOR at the moment of confirmation. The anchor
        # is the fill-price reference for the lease ceiling (anchor * (1 + chase band)); anchoring
        # here — not at precompute — is what stops the rail from vetoing entries whose premium rose
        # BECAUSE the thesis confirmed. Deliberately NOT part of the identity fingerprint: a
        # re-confirm re-anchors the same contract cycle without invalidating identity.
        cand["tier"] = tier
        # Carry the invalidation level INTO the candidate so the post-fill management plan is
        # machine-read, not hand-derived after the fill (see `_invalidation`).
        invalidation = _invalidation(market, sym, direction)
        if invalidation:
            cand["invalidation"] = invalidation
            checks["invalidation"] = invalidation
        anchor = _num(contract.get("ask") or contract.get("ask_price")
                      or contract.get("mark") or contract.get("mark_price"))
        if anchor is not None and anchor > 0:
            cand["anchor_quote"] = anchor
            cand["anchor_ts"] = now.isoformat(timespec="seconds")
            checks["anchor_quote"] = anchor
        reasons.append(f"ETF tape confirmed candidate ({tier}); run odte-convert next")
        return _payload(CONFIRM_ENTRY, cand, reasons, checks, now)
    reasons.append("candidate still forming; keep watching confirmation")
    return _payload(KEEP_WATCHING, cand, reasons, checks, now)


def _payload(decision: str, candidate: dict, reasons: list[str], checks: dict, now: datetime) -> dict:
    cand = dict(candidate or {})
    cand.setdefault("scan_only", True)
    state = "WATCHING_CONFIRMATION"
    if decision == CONFIRM_ENTRY:
        state = "CONFIRMED_ENTRY"
    elif decision == BROKER_BLOCKED:
        state = "BROKER_BLOCKED"
    elif decision in {DEGRADED_NO_TRADE, EXPIRED_NO_CONFIRMATION}:
        state = "INACTIVE"
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now.isoformat(timespec="seconds"),
        "state": state,
        "decision": decision,
        "candidate": cand,
        "scan_only": True,
        "execution_allowed": False,
        "places_orders": False,
        "next_action": _next_action(decision),
        "reasons": reasons,
        "checks": {k: v for k, v in checks.items() if v is not None},
    }


def _next_action(decision: str) -> str:
    if decision == CONFIRM_ENTRY:
        return "run odte-convert (atomic gate+lease in one process); still no order until broker review consumes the lease"
    if decision == KEEP_WATCHING:
        return "continue candidate HAWK checks until confirm or degrade"
    if decision == BROKER_BLOCKED:
        return "do not enter; repair/verify broker review lane before promotion"
    if decision == EXPIRED_NO_CONFIRMATION:
        return "expire candidate and resume broad scan"
    return "candidate degraded; resume broad scan"


def run_candidate_watch(candidate_json: str | None = None, candidate_path: str | None = None,
                        market_json: str | None = None, market_path: str | None = None,
                        day_score_json: str | None = None, day_score_path: str | None = None,
                        vehicle_score_json: str | None = None, vehicle_score_path: str | None = None,
                        gamma_json: str | None = None, gamma_path: str | None = None,
                        broker_health_json: str | None = None, broker_health_path: str | None = None,
                        state_dir: str | None = None, write: bool = False,
                        journal: bool = False, journal_path: str | None = None) -> dict:
    candidate = _load_json(candidate_path, candidate_json)
    market = _load_json(market_path, market_json)
    day_score = _load_json(day_score_path, day_score_json)
    vehicle = _load_json(vehicle_score_path, vehicle_score_json)
    gamma = _load_json(gamma_path, gamma_json)
    broker = _load_json(broker_health_path, broker_health_json)
    payload = evaluate_candidate_watch(candidate, market=market, day_score=day_score,
                                       vehicle_score=vehicle, gamma_map=gamma,
                                       broker_health=broker)
    if journal:
        # THE SCANNING LANE IS WHERE THE NEAR-MISS POPULATION LIVES (2026-08-07). odte_convert
        # already journals candidate_evaluation, but loop-status routes the scanning posture to
        # `odte-candidate-watch`, and convert only runs on the fast path — so on 2026-08-07 the
        # entire session produced 3 evaluation events against ~78 scanning ticks. The ticks that
        # do NOT convert are exactly the ones that answer "how many setups did the gate cost us?".
        # Telemetry only: scan_only, no trade_id, never a gate input; append never raises.
        from data.odte_journal import append_decision_journal, event_from_candidate_evaluation
        append_decision_journal(event_from_candidate_evaluation(payload),
                                source="odte_candidate_watch", event_type="candidate_evaluation",
                                journal_path=journal_path)
    if write:
        base = Path(os.path.expanduser(state_dir or DEFAULT_STATE_DIR))
        base.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload, indent=2, default=str)
        atomic_write_text(base / CANDIDATE_DECISION_FILENAME, text)
        # Keep active_candidate as the compact watch plan while the candidate is live.
        if payload["decision"] in {KEEP_WATCHING, CONFIRM_ENTRY, BROKER_BLOCKED}:
            active = dict(payload["candidate"])
            # STABLE MINT CLOCK (2026-08-13). The 2026-08-11 fix gave a timestamp-less synthetic a
            # clock by letting `_candidate_age_minutes` fall back to `updated_at` — but THIS line
            # rewrites `updated_at` to `now` on every tick, so the anchor walked forward with the
            # clock and the TTL could never reach it. Observed live: a SPY scorecard candidate
            # reporting age 1.29m against a 20m TTL at 10:31 ET, having been hawked since the open.
            #
            # That is a full deadlock, not a cosmetic drift: loop-status routes a live candidate to
            # the narrow HAWK lane (`next_command: odte-candidate-watch`), so the broad scan that
            # would mint a real contract candidate never runs; the synthetic cannot confirm (the
            # scan-only guard, correctly); and it cannot expire. The session produced ZERO
            # day_score/vehicle_score events while SPY and QQQ were both above their opening range.
            #
            # `setdefault` so a real `created_at` — or the one the expiry fall-through stamps on a
            # re-seed — always wins; this only supplies one where nothing else did.
            active.setdefault("created_at", payload["generated_at"])
            active.update({"state": payload["state"], "updated_at": payload["generated_at"],
                           "decision": payload["decision"], "scan_only": True,
                           "execution_allowed": False})
            atomic_write_text(base / ACTIVE_CANDIDATE_FILENAME,
                              json.dumps(active, indent=2, default=str))
        elif payload["decision"] == EXPIRED_NO_CONFIRMATION:
            # ZOMBIE-TRAP FIX (2026-08-05): an expired candidate left in place kept its
            # ticker/direction, so _extract_candidate early-returned on it forever and the
            # tape lane never ran again. Expiry now leaves an INERT tombstone — no top-level
            # identity, prior cycle preserved for audit — so the next run scans the tape.
            tombstone = {"state": payload["state"], "decision": payload["decision"],
                         "expired_at": payload["generated_at"], "scan_only": True,
                         "execution_allowed": False, "prior": dict(payload["candidate"])}
            atomic_write_text(base / ACTIVE_CANDIDATE_FILENAME,
                              json.dumps(tombstone, indent=2, default=str))
    return payload


def render_markdown(payload: dict) -> str:
    p = payload or {}
    cand = p.get("candidate") or {}
    lines = [f"# 0DTE candidate watch: **{p.get('decision')}**",
             "",
             f"Candidate: **{cand.get('ticker') or cand.get('underlying')}** {cand.get('direction')}  ",
             f"Execution allowed: {p.get('execution_allowed')} · places orders: {p.get('places_orders')}  ",
             f"Next: {p.get('next_action')}", ""]
    if p.get("reasons"):
        lines += ["## Why", *[f"- {r}" for r in p["reasons"]], ""]
    if p.get("checks"):
        lines += ["## Checks", *[f"- {k}: {v}" for k, v in p["checks"].items()]]
    return "\n".join(lines)
