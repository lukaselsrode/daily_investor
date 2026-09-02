"""0DTE fast-lane daemon — the deterministic executor of the two-lane architecture.

The slow lane (Hermes) reasons in minutes and ARMS intents; this daemon watches the tape at
seconds cadence and, when an armed trigger fires, runs the ENTIRE existing decision chain
in-process — tape re-check → convert (gate + lease) → ONE review → pre-place guard →
consume-before-place → order-guard poll → exit management — with zero LLM turns anywhere in the
latency window. The 2026-08-04 failure mode (a 60s lease dying under 61.4s of model re-review
turns) is structurally impossible here.

State machine (one `tick()` per poll):

    IDLE ──armed intents──▶ WATCHING ──intent fires──▶ FIRING ──placed──▶ PENDING ──filled──▶
    MANAGING ──exit filled──▶ IDLE          (convert refused → WATCHING; cancel states → IDLE)

Modes (from `data/odte/fast_lane_stage.json`; a constructor/CLI mode may only be MORE
conservative than the stage file):
  * shadow  — full compute + shadow journal; the client is wrapped in ShadowClient, which RAISES
              on any order-lane tool: placement is structurally impossible, not policy.
  * exits   — MANAGING may place real sell-to-close orders; the entry side still only journals
              `shadow_order_intent`.
  * live    — armed entries place for real through lease + guard + consumed ledger.

Safety composition (nothing here weakens the existing rails):
  * every open goes through `run_convert` (budget/green/cooldown/tier/chase band/lease) and then
    `pre_place_check`/`consume_then` — the consumed ledger is SHARED with the Hermes hook;
  * closes always pass (the incident-remediation invariant) but still get the NVDA scan;
  * `FILLED_WITHOUT_VALID_LEASE`/`BROKER_MISMATCH_BLOCKED` journal an execution_safety_incident
    and LOCK entries for the session;
  * the pause file (`data/odte/fast_lane_pause`) halts ALL placements on the next tick while
    monitoring/journaling continues — Hermes keeps its own close/cancel valve regardless.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import uuid
from datetime import datetime, timezone
from datetime import time as dtime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from core.paths import ODTE_DATA_DIR, atomic_write_text
from data.odte_armed_intent import (
    ARMED_INTENTS_FILENAME,
    INTENT_STATE_FILENAME,
    evaluate_armed_intent,
    validate_armed_intent,
)
from data.odte_convert import run_convert
from data.odte_execution_policy import LEASE_FILENAME
from data.odte_journal import DEFAULT_JOURNAL_PATH, append_decision_journal, read_events
from data.odte_order_guard import (
    CANCEL_STATES,
    FILLED_FRESH,
    GONE_ORDER_STATUSES,
    INCIDENT_STATES,
    NO_ORDER,
    REJECTED_STATUSES,
    evaluate_order_guard,
)
from data.odte_position import DEFAULT_PLAN_FILENAME, evaluate_position
from data.odte_shadow_report import (
    SHADOW_EXIT_INTENT,
    SHADOW_INCIDENT,
    SHADOW_ORDER_INTENT,
)
from execution.odte_mcp_client import normalize_order_placement_row
from execution.odte_pre_place_guard import consume_then, order_for_guard, pre_place_check
from execution.odte_tape import build_tape

logger = logging.getLogger(__name__)

_ET = ZoneInfo("America/New_York")

DEFAULT_STATE_DIR = ODTE_DATA_DIR
STAGE_FILENAME = "fast_lane_stage.json"
PAUSE_FILENAME = "fast_lane_pause"
STATUS_FILENAME = "fast_lane_status.json"
SHADOW_DIRNAME = "shadow"

MODE_SHADOW, MODE_EXITS, MODE_LIVE = "shadow", "exits", "live"
_MODE_RANK = {MODE_SHADOW: 0, MODE_EXITS: 1, MODE_LIVE: 2}
_STAGE_TO_MODE = {"shadow": MODE_SHADOW, "exits_live": MODE_EXITS, "entries_live": MODE_LIVE}

IDLE, WATCHING, FIRING, PENDING, MANAGING = "IDLE", "WATCHING", "FIRING", "PENDING", "MANAGING"

SESSION_START_ET = dtime(9, 25)
SESSION_END_ET = dtime(16, 5)

# A convert refusal parks the intent briefly so a still-true trigger can't hot-loop refires.
REFIRE_COOLDOWN_SECONDS = 60.0
# Exit reprice loop: cancel/replace at the fresh bid when unfilled and faded, bounded.
EXIT_REPRICE_AFTER_SECONDS = 10.0
EXIT_REPRICE_MIN_TICK = 0.01
EXIT_MAX_REPLACEMENTS = 5
# Phantom check (2026-08-19): every Nth MANAGING poll, verify the broker still shows the
# position — quote polls alone cannot tell a live position from a dead one.
POSITION_RECHECK_TICKS = 20
# Deference heartbeat (2026-08-20): stamp management.decision at least this often so the
# controller can SEE the daemon managing (best-seen-only writes were silent on losing trades).
MANAGEMENT_STAMP_SECONDS = 15.0

# Trigger ACTIONS that demand a close NOW. Mode semantics stay honest: a trend/lotto/runner
# TAKE_PROFIT alert (protect_profit / hold_but_alert / trail_runner) is NOT force-exited.
_EXIT_ACTIONS = {"exit", "exit_all", "harvest_now", "exit_or_let_expire", "flatten"}


class ShadowOrderBlocked(RuntimeError):
    """Raised by ShadowClient on ANY order-lane tool — shadow mode cannot place, structurally."""


class ShadowClient:
    """Read-only wrapper: market data + broker truth pass through; order tools raise."""

    _ORDER_METHODS = ("review_option_order", "place_option_order", "cancel_option_order")

    def __init__(self, client: Any) -> None:
        self._client = client

    def __getattr__(self, name: str) -> Any:
        if name in self._ORDER_METHODS:
            raise ShadowOrderBlocked(f"{name} is blocked in shadow mode")
        return getattr(self._client, name)


def _num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def resolve_mode(stage_path: Path, requested: str | None) -> str:
    """Stage file is authority; an explicit request may only be MORE conservative."""
    stage = str(_read_json(stage_path).get("stage") or "shadow").lower()
    stage_mode = _STAGE_TO_MODE.get(stage, MODE_SHADOW)
    if requested is None:
        return stage_mode
    requested = requested if requested in _MODE_RANK else MODE_SHADOW
    return requested if _MODE_RANK[requested] <= _MODE_RANK[stage_mode] else stage_mode


def in_session(now: datetime) -> bool:
    et = now.astimezone(_ET)
    return et.weekday() < 5 and SESSION_START_ET <= et.time() < SESSION_END_ET


def _option_quote_to_contract(intent: dict, quote: Any, now: datetime) -> dict:
    quote = quote if isinstance(quote, dict) else {}
    inner = quote.get("quote") if isinstance(quote.get("quote"), dict) else quote
    contract = dict(intent.get("contract") or {})
    bid = _num(inner.get("bid_price") or inner.get("bid"))
    ask = _num(inner.get("ask_price") or inner.get("ask"))
    mark = _num(inner.get("mark_price") or inner.get("mark") or inner.get("adjusted_mark_price"))
    if mark is None and bid is not None and ask is not None:
        mark = round((bid + ask) / 2.0, 4)
    out = {
        "as_of": now.isoformat(timespec="seconds"),
        "underlying": intent.get("symbol"),
        "direction": intent.get("direction"),
        **contract,
        "bid": bid, "ask": ask, "mark": mark,
    }
    for key in ("volume", "open_interest", "implied_volatility", "delta", "gamma"):
        n = _num(inner.get(key))
        if n is not None:
            out[key] = n
    return out


def _order_row_to_guard(row: Any, account_symbol: str | None = None) -> dict:
    """Broker order row (get_option_orders shape) → the guard's order dict."""
    row = row if isinstance(row, dict) else {}
    legs = [leg for leg in (row.get("legs") or []) if isinstance(leg, dict)]
    leg = legs[0] if legs else {}
    option_id = (leg.get("option_id") or leg.get("option")
                 or row.get("option_id"))
    if isinstance(option_id, str) and "/" in option_id:        # URL form: take the UUID tail
        option_id = option_id.rstrip("/").rsplit("/", 1)[-1]
    state = str(row.get("state") or row.get("status") or "").lower()
    filled_at = row.get("filled_at")
    if filled_at is None and state == "filled":
        filled_at = row.get("last_transaction_at") or row.get("updated_at")
    out = {
        "status": state,
        "symbol": row.get("chain_symbol") or account_symbol,
        "option_id": option_id,
        "quantity": _num(row.get("quantity")),
        "filled_quantity": _num(row.get("processed_quantity") or row.get("filled_quantity")),
        "limit_price": _num(row.get("price")),
        "submitted_at": row.get("created_at"),
        "filled_at": filled_at,
        "order_id": row.get("id") or row.get("order_id"),
        # Legs ride along so the guard's own normalization derives the FULL option identity
        # (type/strike/expiration) — without them the daemon's identity coverage rested on
        # option_id alone (2026-08-06 collision audit).
        "legs": row.get("legs"),
    }
    # AVERAGE FILL PRICE IS PER-SHARE (2026-08-20, first live daemon exit): the old fallback
    # read `processed_premium` — PER-CONTRACT dollars (price × 100) — so a $0.93 exit journaled
    # as $93.00 and realized_pnl +$9,185 on a −$22 trade. Prefer the leg executions' true
    # per-share prices; a premium fallback must be normalized by 100 × filled quantity.
    avg = _num(row.get("average_price"))
    if avg is None:
        execs = [e for e in (leg.get("executions") or []) if isinstance(e, dict)]
        prices = [(_num(e.get("price")), _num(e.get("quantity")) or 1.0) for e in execs]
        prices = [(p, q) for p, q in prices if p is not None]
        if prices:
            total_q = sum(q for _, q in prices)
            avg = round(sum(p * q for p, q in prices) / total_q, 4) if total_q else None
    if avg is None:
        prem = _num(row.get("processed_premium") or row.get("premium"))
        fqty = _num(row.get("processed_quantity") or row.get("quantity")) or 1.0
        if prem is not None and fqty:
            avg = round(prem / (100.0 * fqty), 4)
    if avg is not None:
        out["average_price"] = avg
    if row.get("reject_reason") not in (None, ""):
        out["reject_reason"] = row.get("reject_reason")
    return out


class FastLaneDaemon:
    """One instance per session. `tick(now)` is the whole machine — deterministic given the
    injected client/clock, so tests drive it directly with FakeMcpSession + a fake clock."""

    def __init__(self, client: Any, *, account_number: str,
                 state_dir: str | Path = DEFAULT_STATE_DIR,
                 mode: str | None = None, journal_path: str | None = None) -> None:
        self.base_dir = Path(os.path.expanduser(str(state_dir)))
        self.mode = resolve_mode(self.base_dir / STAGE_FILENAME, mode)
        self.client = ShadowClient(client) if self.mode == MODE_SHADOW else client
        self.account_number = str(account_number)
        self.journal_path = journal_path or (
            DEFAULT_JOURNAL_PATH if Path(DEFAULT_STATE_DIR) == self.base_dir
            else str(self.base_dir / "decision_journal.jsonl"))
        self.shadow_dir = self.base_dir / SHADOW_DIRNAME
        self.shadow_journal_path = str(self.shadow_dir / "decision_journal.jsonl")
        self.ledger_path = str(self.base_dir / "consumed_leases.json")

        self.state = IDLE
        self.entries_locked = False
        self.tape_state: dict = {}
        self.last_tape: dict = {}
        self.intents: list[dict] = []
        self.intents_mtime: float | None = None
        self.intent_states: dict[str, dict] = self._load_intent_states()
        self.lease: dict | None = None
        self.pending_order: dict | None = None                 # {order_id, ref_id, placed_at}
        self.exit_order: dict | None = None                    # {order_id, limit, placed_at, n}
        self.counts: dict[str, int] = {"ticks": 0, "fires": 0, "placed": 0, "exits": 0,
                                       "refusals": 0, "incidents": 0}
        self.last_error: str | None = None
        self._started = False

        # 2026-08-18 halt: track vetoed-but-clean confirms (would-be entries) with real quotes
        # so the freshness entry spec validates at zero dollars. Advisory lane — its step()
        # swallows its own errors and can never break a tick. Config-armed, default off.
        from data.odte_config import (
            SHADOW_VALIDATION_ENABLED,
            SHADOW_VALIDATION_HOLD_MINUTES,
            SHADOW_VALIDATION_POLL_SECONDS,
        )
        self.shadow_validation = None
        if SHADOW_VALIDATION_ENABLED:
            from execution.odte_shadow_validation import ShadowValidationTracker
            self.shadow_validation = ShadowValidationTracker(
                self.base_dir / "shadow_validation",
                hold_minutes=SHADOW_VALIDATION_HOLD_MINUTES,
                poll_seconds=SHADOW_VALIDATION_POLL_SECONDS)

        # 2026-08-18 latency fix: in-process confirm detection at tick cadence + controller
        # poke — collapses the */5 detection gap (median 297s measured) to seconds. Advisory,
        # read-only on shared state, fail-open. Config-armed, default off.
        from data.odte_config import CONFIRM_DETECTOR_ENABLED, CONFIRM_POKE_COOLDOWN_SECONDS
        self.confirm_detector = None
        if CONFIRM_DETECTOR_ENABLED:
            from execution.odte_confirm_detector import ConfirmDetector
            # SHADOW PURITY: a shadow-mode daemon rehearses — its detector journals would-pokes
            # to the shadow journal and never fires the real poke chain.
            detector_live = self.mode != MODE_SHADOW
            self.confirm_detector = ConfirmDetector(
                self.base_dir,
                journal_path=(self.journal_path if detector_live
                              else self.shadow_journal_path),
                live=detector_live,
                poke_cooldown_seconds=CONFIRM_POKE_COOLDOWN_SECONDS)

    # ── journaling ──────────────────────────────────────────────────────────────────────────

    def _journal(self, event: dict, event_type: str, *, shadow: bool, now: datetime) -> None:
        path = self.shadow_journal_path if shadow else self.journal_path
        event = {"ts": now.isoformat(timespec="seconds"), "mode": self.mode, **event}
        append_decision_journal(event, source="fast_lane", event_type=event_type,
                                journal_path=path, now=now)

    def _real_events(self) -> list[dict]:
        try:
            return read_events(self.journal_path)
        except OSError:
            return []

    # ── file state ──────────────────────────────────────────────────────────────────────────

    def _load_intent_states(self) -> dict:
        data = _read_json(Path(self.base_dir) / INTENT_STATE_FILENAME)
        return data if isinstance(data, dict) else {}

    def _persist_intent_states(self) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self.base_dir / INTENT_STATE_FILENAME,
                          json.dumps(self.intent_states, indent=2, default=str))

    def _reload_intents(self) -> None:
        path = self.base_dir / ARMED_INTENTS_FILENAME
        try:
            mtime = path.stat().st_mtime
        except OSError:
            self.intents, self.intents_mtime = [], None
            return
        if mtime == self.intents_mtime:
            return
        doc = _read_json(path)
        intents = [i for i in (doc.get("intents") or []) if isinstance(i, dict)]
        self.intents = [i for i in intents if not validate_armed_intent(i)]
        dropped = len(intents) - len(self.intents)
        if dropped:
            logger.warning("armed_intents.json: %d invalid intent(s) ignored", dropped)
        self.intents_mtime = mtime

    def _paused(self) -> bool:
        return (self.base_dir / PAUSE_FILENAME).exists()

    def _write_heartbeat(self, status: dict) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self.base_dir / STATUS_FILENAME,
                          json.dumps(status, indent=2, default=str))

    def _plan_path(self) -> Path:
        """The plan we READ — always the canonical one. Observing the real position is the point."""
        return self.base_dir / DEFAULT_PLAN_FILENAME

    def _plan_write_path(self) -> Path:
        """The plan we WRITE — the shadow copy unless this lane actually owns the position.

        SHADOW MUST NOT MUTATE SHARED STATE (2026-08-07). `MODE_SHADOW` wraps the broker client
        (`ShadowClient`) so no order can escape, but the plan writes were ungated by mode: a shadow
        daemon started while the CONTROLLER held a position would read the controller's
        `active_trade.json`, recompute, and write its own version back — clobbering `thesis` (the
        pre-entry invalidation) and `management.best_seen_bid` (the entire state of the bid-memory
        rail). Wrapping the broker is not enough when two lanes share a state file.

        This mirrors what the daemon already does for its journal: `shadow_journal_path` beside
        `journal_path`, selected per event at `_journal`. Same idea, same directory.

        EXITS MODE WRITES THE CANONICAL PLAN (2026-08-19). At `exits` this lane OWNS the exit
        management — but its `management` updates were still redirected to the shadow copy, so
        the real `active_trade.json` looked unmanaged: the watchdog's unmanaged-position guard
        alarmed on a managed position, and the controller (told to defer to
        `active_trade.json.management.decision`) could never see a decision to defer to. Only
        SHADOW redirects; the 2026-08-07 invariant (shadow must not mutate shared state) stands.
        """
        if self.mode != MODE_SHADOW:
            return self._plan_path()
        self.shadow_dir.mkdir(parents=True, exist_ok=True)
        return self.shadow_dir / DEFAULT_PLAN_FILENAME

    # ── startup reconciliation ──────────────────────────────────────────────────────────────

    async def _startup_reconcile(self, now: datetime) -> None:
        """Adopt whatever reality left behind: an open plan → MANAGING; a live working order the
        lease covers → PENDING (with its real order id); an unexplained working order →
        incident + entries locked. Reads only — reconciliation never places or cancels."""
        self._started = True
        plan = _read_json(self._plan_path())
        if plan and str(plan.get("status") or "open").lower() == "open" and plan.get("underlying"):
            self.state = MANAGING
            return
        lease_doc = _read_json(self.base_dir / LEASE_FILENAME)
        lease = lease_doc.get("lease") if isinstance(lease_doc.get("lease"), dict) else lease_doc
        rows = await self.client.open_option_orders(self.account_number)
        if rows:
            row = _order_row_to_guard(rows[0])
            covered = (lease and lease.get("lease_id")
                       and str(row.get("option_id") or "") == str(lease.get("option_id") or ""))
            if covered:
                self.lease = dict(lease)
                self.pending_order = {"order_id": row.get("order_id"), "ref_id": None,
                                      "placed_at": now.isoformat(timespec="seconds"),
                                      "limit_price": row.get("limit_price"),
                                      "adopted_at_startup": True}
                self.state = PENDING
                return
            self.entries_locked = True
            self.counts["incidents"] += 1
            self._journal({"reason": "unexplained_open_option_order_at_startup",
                           "order_id": row.get("order_id"),
                           "underlying": row.get("symbol"),
                           "option_id": row.get("option_id")},
                          "execution_safety_incident" if self.mode == MODE_LIVE
                          else SHADOW_INCIDENT,
                          shadow=self.mode != MODE_LIVE, now=now)
        self.state = IDLE

    def _adopt_external_position(self, now: datetime) -> None:
        """Move IDLE/WATCHING -> MANAGING when a plan this lane did not open is live.

        Same adoption rule as `_startup_reconcile` (open status + an underlying), just applied
        every tick instead of once. Read-only: it never places, never cancels, and never writes
        the canonical plan — `_plan_write_path` already redirects non-live modes to the shadow
        copy, so adopting in shadow cannot clobber the controller's `thesis` or
        `management.best_seen_bid`.

        Deliberately does NOT adopt while `entries_locked`: an unexplained working order at
        startup means we do not understand the account, and managing into that is how a
        misunderstanding becomes an order.
        """
        if self.entries_locked or self.pending_order:
            return
        plan = _read_json(self._plan_path())
        if not plan or str(plan.get("status") or "open").lower() != "open":
            return
        if not plan.get("underlying"):
            return
        # Skip a plan the phantom recheck just proved dead, until the file actually changes
        # (2026-08-20: correct release, then re-adoption 15s later on the stale "open" file).
        released = getattr(self, "_released_plan", None)
        if released and released[0] == str(plan.get("trade_id") or ""):
            try:
                if self._plan_path().stat().st_mtime == released[1]:
                    return
            except OSError:
                pass
            self._released_plan = None
        self.state = MANAGING
        self._journal({"underlying": plan.get("underlying"),
                       "option_id": plan.get("option_id"),
                       "trade_id": plan.get("trade_id"),
                       "reason": "adopted_external_position",
                       "opened_by": "controller"},
                      "shadow_position_adopted", shadow=self.mode != MODE_LIVE, now=now)

    # ── the tick ────────────────────────────────────────────────────────────────────────────

    async def tick(self, now: datetime | None = None) -> dict:
        now = now or datetime.now(timezone.utc)
        self.counts["ticks"] += 1
        status: dict[str, Any] = {"ts": now.isoformat(timespec="seconds"), "mode": self.mode,
                                  "account_masked": "****" + self.account_number[-4:]}
        try:
            if not in_session(now):
                status.update({"state": self.state, "session_open": False})
                self._write_heartbeat(status)
                return status
            if not self._started:
                await self._startup_reconcile(now)
            self._reload_intents()
            paused = self._paused()

            self.last_tape, self.tape_state = await build_tape(self.client, self.tape_state, now)

            # ADOPT A POSITION THIS LANE DID NOT OPEN (2026-08-13). `_startup_reconcile` runs
            # exactly once (`self._started`), so a position the CONTROLLER opens mid-session was
            # invisible forever: from IDLE the tick only ran `_watch`, which looks at armed
            # intents and nothing else. Measured live — the controller held IWM 303P from 11:54:29
            # to 12:07:07 while this daemon sat IDLE for 711 ticks and emitted ZERO exit intents.
            #
            # Two consequences, the second serious. Gate 1 requires `shadow_exit_intent` on "any
            # live Hermes position" and could therefore NEVER have been satisfied. And at
            # `exits_live` Hermes DEFERS exits to this lane — against a position this lane cannot
            # see, which is nobody managing it at all.
            #
            # Adoption is read-only and mode-agnostic: in shadow it produces exit INTENTS, which is
            # exactly the evidence the gate asks for.
            if self.state in (IDLE, WATCHING):
                self._adopt_external_position(now)

            if self.state in (IDLE, WATCHING):
                await self._watch(now, paused)
                if self.shadow_validation is not None or self.confirm_detector is not None:
                    events = self._real_events()               # one read, both consumers
                    if self.shadow_validation is not None:
                        await self.shadow_validation.step(events,
                                                          self.client.option_quote_by_id, now)
                    if self.confirm_detector is not None:
                        self.confirm_detector.step(self.last_tape, now, events=events)
            elif self.state == PENDING:
                await self._pending(now)
            elif self.state == MANAGING:
                await self._manage(now, paused)

            status.update({"state": self.state, "session_open": True, "paused": paused,
                           "entries_locked": self.entries_locked,
                           "intents_armed": len(self._armed_intents(now)),
                           "counts": dict(self.counts),
                           "tape_generated_at": self.last_tape.get("generated_at")})
            if self.confirm_detector is not None:
                status["confirm_detector"] = self.confirm_detector.summary()
            if self.shadow_validation is not None:
                status["shadow_validation"] = self.shadow_validation.summary()
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.exception("fast-lane tick error")
            status.update({"state": self.state, "error": self.last_error})
        if self.last_error:
            status["last_error"] = self.last_error
        self._write_heartbeat(status)
        return status

    # ── WATCHING ────────────────────────────────────────────────────────────────────────────

    def _armed_intents(self, now: datetime) -> list[dict]:
        out = []
        for intent in self.intents:
            iid = str(intent.get("intent_id") or "")
            istate = self.intent_states.get(iid) or {}
            if istate.get("fired_at") or str(intent.get("status") or "").lower() != "armed":
                continue
            refused = istate.get("last_refusal_ts")
            if refused:
                try:
                    ref_dt = datetime.fromisoformat(str(refused).replace("Z", "+00:00"))
                    if (now - ref_dt).total_seconds() < REFIRE_COOLDOWN_SECONDS:
                        continue
                except ValueError:
                    pass
            out.append(intent)
        return out

    async def _watch(self, now: datetime, paused: bool) -> None:
        armed = self._armed_intents(now)
        if not armed:
            self.state = IDLE
            return
        self.state = WATCHING
        fired = None
        for intent in armed:
            iid = str(intent.get("intent_id") or "")
            result = evaluate_armed_intent(intent, self.last_tape,
                                           self.intent_states.get(iid, {}).get("counter"),
                                           now)
            entry = self.intent_states.setdefault(iid, {})
            entry["counter"] = result["state"]
            entry["last_result"] = {"fires": result["fires"], "reasons": result["reasons"]}
            if result["fires"] and fired is None:
                fired = (intent, result)
        self._persist_intent_states()
        if fired is None:
            return
        intent, result = fired
        if paused:
            logger.warning("intent %s fired while paused — not firing", intent.get("intent_id"))
            return
        if self.entries_locked:
            logger.warning("intent %s fired with entries locked — not firing",
                           intent.get("intent_id"))
            return
        self.counts["fires"] += 1
        self._journal({"intent_id": intent.get("intent_id"), "checks": result["checks"],
                       "underlying": intent.get("symbol"),
                       "option_id": (intent.get("contract") or {}).get("option_id")},
                      "shadow_trigger_fired", shadow=True, now=now)
        await self._fire(intent, now)

    # ── FIRING ──────────────────────────────────────────────────────────────────────────────

    def _candidate_snapshot(self, intent: dict, now: datetime) -> dict:
        contract = dict(intent.get("contract") or {})
        return {
            "ticker": intent.get("symbol"), "direction": intent.get("direction"),
            "created_at": now.isoformat(timespec="seconds"),
            "option_id": contract.get("option_id"),
            "expiration_date": contract.get("expiration_date"),
            "strike_price": contract.get("strike_price"),
            "option_type": contract.get("option_type"),
            "source": "fast_lane_armed_intent", "intent_id": intent.get("intent_id"),
        }

    async def _fire(self, intent: dict, now: datetime) -> None:
        iid = str(intent.get("intent_id") or "")
        quote, broker = await asyncio.gather(
            self.client.option_quote_by_id((intent.get("contract") or {}).get("option_id")),
            self.client.broker_truth(self.account_number, now=now))
        contract = _option_quote_to_contract(intent, quote, now)
        candidate = self._candidate_snapshot(intent, now)
        live = self.mode == MODE_LIVE
        convert = run_convert(
            candidate_json=candidate, market_json=self.last_tape, broker_json=broker,
            contract_json=contract, journal_path=self.journal_path,
            state_dir=str(self.base_dir), write=live, journal=live,
            journal_events=None if live else self._real_events(), now=now)
        if not live:
            self._journal({"intent_id": iid, "converted": convert.get("converted"),
                           "stage": convert.get("stage"),
                           "reason_codes": convert.get("reason_codes"),
                           "underlying": intent.get("symbol"),
                           "option_id": (intent.get("contract") or {}).get("option_id")},
                          "shadow_convert_result", shadow=True, now=now)
        if not convert.get("converted"):
            self.counts["refusals"] += 1
            entry = self.intent_states.setdefault(iid, {})
            entry["last_refusal_ts"] = now.isoformat(timespec="seconds")
            entry["last_refusal"] = convert.get("reason_codes")
            self._persist_intent_states()
            self.state = WATCHING
            return

        lease = (convert.get("lease") or {})
        limit = _num(lease.get("max_limit_price"))
        contract_ask = _num(contract.get("ask"))
        limits = [x for x in (limit, contract_ask) if x is not None]
        if not limits:                                          # no priceable quote: stand down
            self.counts["refusals"] += 1
            self.state = WATCHING
            return
        # Place at the ask, capped by the lease's chase ceiling — never above either.
        place_limit = min(limits)
        order_args = self.client.build_order_args(
            account_number=self.account_number, option_id=str(lease.get("option_id")),
            quantity=int(_num(lease.get("quantity")) or 1), limit_price=place_limit)

        if not live:
            self._journal({"intent_id": iid, "order_args": order_args,
                           "lease": {k: lease.get(k) for k in
                                     ("lease_id", "option_id", "max_limit_price", "max_debit",
                                      "expires_at", "tier")},
                           "quote": {"bid": contract.get("bid"), "ask": contract.get("ask")},
                           "limit_price": place_limit,
                           "underlying": intent.get("symbol"),
                           "option_id": lease.get("option_id")},
                          SHADOW_ORDER_INTENT, shadow=True, now=now)
            entry = self.intent_states.setdefault(iid, {})
            entry["fired_at"] = now.isoformat(timespec="seconds")
            self._persist_intent_states()
            self.state = WATCHING
            return

        # LIVE: ONE review, then guard-consume-place inside the lease window.
        review = await self.client.review_option_order(order_args)
        guard_order = order_for_guard(
            order_args, symbol=str(intent.get("symbol") or ""),
            option_type=(intent.get("contract") or {}).get("option_type"),
            strike_price=_num((intent.get("contract") or {}).get("strike_price")),
            expiration_date=(intent.get("contract") or {}).get("expiration_date"))
        ref_id = str(uuid.uuid4())

        async def _place():
            return await self.client.place_option_order(order_args, ref_id=ref_id)

        check, placed = await consume_then(guard_order, lease, ledger_path=self.ledger_path,
                                           now=now, place=_place)
        if not check["allowed"]:
            self.counts["refusals"] += 1
            self._journal({"intent_id": iid, "reasons": check["reasons"],
                           "underlying": intent.get("symbol"),
                           "option_id": lease.get("option_id")},
                          "no_trade_decision", shadow=False, now=now)
            self.state = WATCHING
            return
        placed_row = normalize_order_placement_row(placed)
        order_id = (placed_row or {}).get("id") or (placed_row or {}).get("order_id")
        self.counts["placed"] += 1
        self.lease = dict(lease)
        self.pending_order = {"order_id": order_id, "ref_id": ref_id,
                              "placed_at": now.isoformat(timespec="seconds"),
                              "limit_price": place_limit, "intent_id": iid,
                              "review_alerts": (review or {}).get("alerts")
                              if isinstance(review, dict) else None}
        entry = self.intent_states.setdefault(iid, {})
        entry["fired_at"] = now.isoformat(timespec="seconds")
        self._persist_intent_states()
        self.state = PENDING

    # ── PENDING ─────────────────────────────────────────────────────────────────────────────

    async def _pending(self, now: datetime) -> None:
        order_id = (self.pending_order or {}).get("order_id")
        row = await self.client.order_state(order_id, self.account_number) if order_id else {}
        order = _order_row_to_guard(row, account_symbol=(self.lease or {}).get("symbol"))
        guard = evaluate_order_guard(order, lease=self.lease, market_snapshot=self.last_tape,
                                     now=now)
        state = guard["state"]
        filled_qty = _num(order.get("filled_quantity")) or 0

        if state == FILLED_FRESH:
            await self._on_entry_fill(order, now)
            return
        if state in CANCEL_STATES:
            if order_id:
                await self.client.cancel_option_order(order_id, self.account_number)
            self._journal({"order_id": order_id, "guard_state": state,
                           "reasons": guard.get("reasons"),
                           "underlying": order.get("symbol"),
                           "option_id": order.get("option_id")},
                          "no_trade_decision", shadow=self.mode != MODE_LIVE, now=now)
            if filled_qty > 0:                                 # partial past lease: manage it
                await self._on_entry_fill(order, now, quantity=int(filled_qty))
                return
            self.pending_order, self.lease = None, None
            self.state = WATCHING
            return
        if state in INCIDENT_STATES:
            self.counts["incidents"] += 1
            self.entries_locked = True
            self._journal({"order_id": order_id, "guard_state": state,
                           "reasons": guard.get("reasons"),
                           "underlying": order.get("symbol"),
                           "option_id": order.get("option_id")},
                          "execution_safety_incident" if self.mode == MODE_LIVE
                          else SHADOW_INCIDENT,
                          shadow=self.mode != MODE_LIVE, now=now)
            if order.get("status") == "filled" or filled_qty > 0:
                await self._on_entry_fill(order, now, incident=True)
            else:
                self.pending_order, self.lease = None, None
                self.state = IDLE
            return
        if state == NO_ORDER:
            # The broker says our order is gone (externally cancelled/rejected) or the adopted
            # order never resolved — stand down cleanly; a new entry needs a fresh fire.
            # A REFUSAL is first-class: `order_rejected` with the broker's reason (2026-08-13 —
            # a rejection previously journaled as a generic no_trade and the reason was lost).
            if order_id:
                self._journal({"order_id": order_id, "reasons": guard.get("reasons"),
                               "side": "entry",
                               "reject_reason": order.get("reject_reason"),
                               "underlying": order.get("symbol"),
                               "option_id": order.get("option_id")},
                              "order_rejected" if guard.get("order_rejected")
                              else "no_trade_decision",
                              shadow=self.mode != MODE_LIVE, now=now)
            self.pending_order, self.lease = None, None
            self.state = WATCHING
            return
        # PENDING_FRESH (incl. a partial inside the lease): keep polling.

    async def _on_entry_fill(self, order: dict, now: datetime, quantity: int | None = None,
                             incident: bool = False) -> None:
        lease = self.lease or {}
        intent = next((i for i in self.intents
                       if str(i.get("intent_id")) == (self.pending_order or {}).get("intent_id")),
                      {})
        fill_price = _num(order.get("average_price")) or _num(order.get("limit_price")) \
            or (self.pending_order or {}).get("limit_price")
        qty = quantity if quantity is not None else int(_num(order.get("quantity")) or 1)
        exit_plan = dict(intent.get("exit_plan") or {})
        trade_id = (f"{str(lease.get('symbol') or 'x').lower()}-"
                    f"{now.astimezone(_ET).strftime('%Y%m%d-%H%M%S')}-fastlane")
        plan = {
            "schema_version": 1, "trade_id": trade_id, "status": "open",
            "opened_at": now.isoformat(timespec="seconds"),
            "account_masked": "****" + self.account_number[-4:],
            "underlying": lease.get("symbol"), "chain_symbol": lease.get("symbol"),
            "option_id": lease.get("option_id"),
            "expiration_date": lease.get("expiration_date"),
            "strike_price": lease.get("strike_price"),
            "option_type": lease.get("option_type"),
            "side": "long", "quantity": qty, "entry_price": fill_price,
            "entry_order_id": order.get("order_id"),
            "execution_lease_id": lease.get("lease_id"),
            "mode": str(exit_plan.get("mode") or "scalp"),
            "opened_by": "fast_lane", "incident_entry": bool(incident),
            **{k: exit_plan[k] for k in ("profit_rules", "thesis", "risk_rules", "time_rules",
                                         "bid_memory") if isinstance(exit_plan.get(k), dict)},
            "management": {"cadence_seconds": 3, "best_seen_bid": None},
        }
        self.base_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self._plan_write_path(), json.dumps(plan, indent=2, default=str))
        self._journal({"trade_id": trade_id, "underlying": lease.get("symbol"),
                       "option_id": lease.get("option_id"), "quantity": qty,
                       "fill_price": fill_price, "order_id": order.get("order_id")},
                      "entry_fill", shadow=self.mode != MODE_LIVE, now=now)
        self.pending_order = None
        self.state = MANAGING

    # ── MANAGING ────────────────────────────────────────────────────────────────────────────

    def _position_snapshot(self, plan: dict, quote: Any, now: datetime) -> dict:
        inner = (quote.get("quote") if isinstance(quote, dict)
                 and isinstance(quote.get("quote"), dict) else quote)
        inner = inner if isinstance(inner, dict) else {}
        bid = _num(inner.get("bid_price") or inner.get("bid"))
        ask = _num(inner.get("ask_price") or inner.get("ask"))
        mark = _num(inner.get("mark_price") or inner.get("mark"))
        if mark is None and bid is not None and ask is not None:
            mark = round((bid + ask) / 2.0, 4)
        snap: dict[str, Any] = {"now_et": now.astimezone(_ET).isoformat(timespec="seconds")}
        if bid is not None:
            snap["option_bid"] = bid
        if ask is not None:
            snap["option_ask"] = ask
        if mark is not None:
            snap["option_mark"] = mark
        underlying = str(plan.get("underlying") or "").upper()
        for symbol, key in (("SPY", "spy_last"), ("QQQ", "qqq_last"), ("IWM", "iwm_last"),
                            ("VIXY", "vixy")):
            last = _num((self.last_tape.get(symbol) or {}).get("last"))
            if last is not None:
                snap[key] = last
                if symbol == underlying:
                    snap["underlying_last"] = last
        return snap

    async def _manage(self, now: datetime, paused: bool) -> None:
        plan = _read_json(self._plan_path())
        if not plan or str(plan.get("status") or "open").lower() != "open":
            self.exit_order, self.lease = None, None
            self.state = IDLE
            return
        # PHANTOM CHECK (2026-08-19): the daemon adopted a plan FIVE SECONDS before the
        # controller's own exit filled, then managed the dead position on quote polls alone —
        # quotes exist whether or not we hold the contract. Every Nth poll, confirm the broker
        # actually shows the position; a missing position releases to IDLE (the plan file is the
        # controller's to close). Uncertainty is NOT evidence of absence: any read failure keeps
        # managing (fail-open toward safety of the position).
        self._manage_polls = getattr(self, "_manage_polls", 0) + 1
        if POSITION_RECHECK_TICKS and self._manage_polls % POSITION_RECHECK_TICKS == 0:
            if await self._position_gone_at_broker(plan):
                self._journal({"trade_id": plan.get("trade_id"),
                               "option_id": plan.get("option_id"),
                               "underlying": plan.get("underlying"),
                               "reason": "broker_shows_no_position_releasing"},
                              "phantom_position_released",
                              shadow=self.mode != MODE_LIVE, now=now)
                # NO RE-ADOPTION UNTIL THE FILE CHANGES (2026-08-20): the broker was flat but
                # the controller hadn't closed the plan yet — the daemon re-adopted the dead
                # position 15s after a CORRECT release. Remember what was released; adoption
                # skips it until the plan file actually changes.
                try:
                    mtime = self._plan_path().stat().st_mtime
                except OSError:
                    mtime = None
                self._released_plan = (str(plan.get("trade_id") or ""), mtime)
                self.exit_order, self.lease = None, None
                self.state = IDLE
                return
        if self.exit_order:
            await self._poll_exit(plan, now, paused)
            return
        quote = await self.client.option_quote_by_id(str(plan.get("option_id")))
        snapshot = self._position_snapshot(plan, quote, now)
        result = evaluate_position(plan, snapshot, now=now)
        best_seen = result.get("best_seen_bid")
        decision = result["decision"]
        # DEFERENCE HEARTBEAT (2026-08-20): management.decision was only written when
        # best_seen_bid IMPROVED — in a falling trade it never does, so the plan showed
        # `management: None` exactly when management mattered most. Three sessions of
        # controller-placed exits happened because the controller (correctly, per its prompt)
        # treated a silent plan as unmanaged. Stamp the verdict on a cadence so deference has a
        # live signal; best_seen still updates on change.
        mgmt = plan.setdefault("management", {})
        last_stamp = mgmt.get("stamped_at")
        stamp_due = True
        if last_stamp:
            try:
                stamp_due = (now - datetime.fromisoformat(str(last_stamp))
                             ).total_seconds() >= MANAGEMENT_STAMP_SECONDS
            except ValueError:
                pass
        best_changed = best_seen is not None and best_seen != mgmt.get("best_seen_bid")
        if best_changed or stamp_due:
            if best_seen is not None:
                mgmt["best_seen_bid"] = best_seen
            mgmt.update({"decision": decision, "managed_by": "fast_lane",
                         "cadence_seconds": TICK_SECONDS.get(MANAGING, 3.0),
                         "stamped_at": now.isoformat(timespec="seconds")})
            atomic_write_text(self._plan_write_path(), json.dumps(plan, indent=2, default=str))
        trigger = next((t for t in result["triggers"] if t["type"] == decision), {})
        exit_needed = str(trigger.get("action") or "").lower() in _EXIT_ACTIONS
        if not exit_needed:
            return
        bid = snapshot.get("option_bid")
        if self.mode == MODE_SHADOW or paused:
            self._journal({"trade_id": plan.get("trade_id"), "trigger_type": decision,
                           "bid": bid, "best_seen_bid": best_seen,
                           "would_limit": bid, "paused": paused,
                           "underlying": plan.get("underlying"),
                           "option_id": plan.get("option_id"),
                           "detail": trigger.get("detail")},
                          SHADOW_EXIT_INTENT, shadow=True, now=now)
            return
        if bid is None:
            logger.warning("exit trigger %s with no live bid — holding for a valued tick",
                           decision)
            return
        await self._place_exit(plan, bid, decision, now)

    async def _position_gone_at_broker(self, plan: dict) -> bool:
        """True ONLY when the broker positively shows no nonzero position for the plan's
        option_id. Any failure to read returns False — keep managing."""
        try:
            from data.odte_snapshot_build import broker_rows, position_row_quantity
            from execution.odte_mcp_client import TOOL_OPTION_POSITIONS
            raw = await self.client.call(TOOL_OPTION_POSITIONS,
                                         {"account_number": self.account_number})
            oid = str(plan.get("option_id") or "")
            if not oid:
                return False
            for r in broker_rows(raw):
                rid = str(r.get("option_id") or r.get("option") or "")
                if "/" in rid:
                    rid = rid.rstrip("/").rsplit("/", 1)[-1]
                # settled + intraday — Robinhood reports same-day holdings ONLY in
                # intraday_quantity (2026-08-20: `quantity` alone released a live position).
                if rid == oid and position_row_quantity(r) != 0:
                    return False
            return True
        except Exception:
            return False

    async def _place_exit(self, plan: dict, limit: float, trigger_type: str,
                          now: datetime) -> None:
        order_args = self.client.build_order_args(
            account_number=self.account_number, option_id=str(plan.get("option_id")),
            quantity=int(_num(plan.get("quantity")) or 1), limit_price=limit,
            position_effect="close")
        guard_order = order_for_guard(order_args, symbol=str(plan.get("underlying") or ""))
        check = pre_place_check(guard_order, None, ledger_path=self.ledger_path, now=now)
        if not check["allowed"]:                               # NVDA/defense only — closes pass
            self.counts["incidents"] += 1
            self._journal({"reasons": check["reasons"], "trade_id": plan.get("trade_id")},
                          "execution_safety_incident", shadow=False, now=now)
            return
        ref_id = str(uuid.uuid4())
        placed = await self.client.place_option_order(order_args, ref_id=ref_id)
        placed_row = normalize_order_placement_row(placed)
        self.exit_order = {"order_id": (placed_row or {}).get("id")
                           or (placed_row or {}).get("order_id"),
                           "limit": limit, "trigger_type": trigger_type,
                           "placed_at": now.isoformat(timespec="seconds"), "replacements": 0}
        self.counts["exits"] += 1

    async def _poll_exit(self, plan: dict, now: datetime, paused: bool) -> None:
        info = self.exit_order or {}
        row = await self.client.order_state(info.get("order_id"), self.account_number)
        order = _order_row_to_guard(row)
        if order.get("status") == "filled":
            exit_price = _num(order.get("average_price")) or info.get("limit")
            entry = _num(plan.get("entry_price"))
            qty = int(_num(plan.get("quantity")) or 1)
            pnl = (round((exit_price - entry) * 100.0 * qty, 2)
                   if exit_price is not None and entry is not None else None)
            plan.update({"status": "closed", "closed_at": now.isoformat(timespec="seconds"),
                         "exit_price": exit_price, "exit_order_id": info.get("order_id"),
                         "realized_pnl": pnl,
                         "close_reason": f"{info.get('trigger_type')} (fast lane)"})
            atomic_write_text(self._plan_write_path(), json.dumps(plan, indent=2, default=str))
            self._journal({"trade_id": plan.get("trade_id"),
                           "underlying": plan.get("underlying"),
                           "option_id": plan.get("option_id"),
                           "realized_pnl": pnl, "exit_price": exit_price,
                           "trigger_type": info.get("trigger_type")},
                          "order_closed", shadow=self.mode == MODE_SHADOW, now=now)
            self.exit_order, self.lease = None, None
            self.state = IDLE
            return
        exit_status = str(order.get("status") or "").strip().lower()
        if exit_status in GONE_ORDER_STATUSES:
            # This branch compared `status == "gone"` until 2026-08-13 — but _order_row_to_guard
            # keeps the RAW broker state ("cancelled"/"rejected"/...), so it NEVER matched and a
            # dead exit order fell through into the reprice loop. Now: stand down, re-decide next
            # tick, and journal a broker REFUSAL first-class (a rejected EXIT on a live position
            # is exactly the thing an operator must hear about — the position remains open).
            if exit_status in REJECTED_STATUSES:
                self._journal({"order_id": info.get("order_id"), "side": "exit",
                               "reject_reason": order.get("reject_reason"),
                               "underlying": plan.get("underlying"),
                               "trade_id": plan.get("trade_id"),
                               "option_id": plan.get("option_id")},
                              "order_rejected", shadow=self.mode == MODE_SHADOW, now=now)
            self.exit_order = None
            return
        if paused:
            return
        placed_at = datetime.fromisoformat(str(info.get("placed_at")))
        quote = await self.client.option_quote_by_id(str(plan.get("option_id")))
        inner = quote.get("quote") if isinstance(quote, dict) and isinstance(
            quote.get("quote"), dict) else (quote if isinstance(quote, dict) else {})
        bid = _num(inner.get("bid_price") or inner.get("bid"))
        faded = (bid is not None and info.get("limit") is not None
                 and bid <= info["limit"] - EXIT_REPRICE_MIN_TICK)
        if ((now - placed_at).total_seconds() > EXIT_REPRICE_AFTER_SECONDS and faded
                and info.get("replacements", 0) < EXIT_MAX_REPLACEMENTS):
            await self.client.cancel_option_order(info.get("order_id"), self.account_number)
            self.exit_order = None
            await self._place_exit(plan, bid, info.get("trigger_type") or "REPRICE", now)
            if self.exit_order:
                self.exit_order["replacements"] = info.get("replacements", 0) + 1


# ── the loop ────────────────────────────────────────────────────────────────────────────────

TICK_SECONDS = {IDLE: 15.0, WATCHING: 3.0, FIRING: 0.5, PENDING: 2.0, MANAGING: 3.0}
OFF_SESSION_SLEEP_SECONDS = 60.0
# TICK HARD TIMEOUT (2026-08-28): one wedged MCP request blinded the lane for ~90 minutes —
# the tape froze at ~10:00 ET while a single hung `await` inside tick() blocked the whole loop
# (no in-loop staleness check can run while the loop itself is stuck), and BOTH of the day's
# winning fires went unsighted. A tick that cannot finish inside this budget means the
# transport is wedged, not slow: exit deliberately so launchd restarts with a fresh
# connection — session-end finally still runs (bars archive + forward-walk refresh), capping
# blindness at ~2 minutes instead of 90. Generous vs the slowest healthy tick (bars-boundary
# pull ~10-20s); never tightened casually.
TICK_HARD_TIMEOUT_SECONDS = 120.0
# BARS-AGE SELF-CHECK (2026-09-01): the week's second transport failure shape — the loop keeps
# ticking and quotes keep flowing (so tape_generated_at stays fresh) while the BARS refresh
# silently fails, so new fires never compute; the 09-01 midday fire was sighted only by the
# nightly replay. The hang timeout cannot see this (nothing hangs). If the newest SPY bar is
# older than this mid-session while the loop is alive, the transport is lying, not slow —
# journal and exit for a fresh-connection restart. 20 min = 4 missed 5-minute boundaries;
# the 16:00-16:05 tail maxes at ~10 min, comfortably inside.
BARS_STALE_RESTART_SECONDS = 1200.0


async def run_fast_lane(client: Any, *, account_number: str,
                        state_dir: str | Path = DEFAULT_STATE_DIR, mode: str | None = None,
                        once: bool = False, journal_path: str | None = None) -> dict:
    """Session runner: token-gate the mode, connect, tick until 16:05 ET (or `once`), then
    journal the session summary. A stale token (<48h) DOWNGRADES exits/live to shadow with a
    loud journal event rather than dying — shadow evidence still accrues."""
    from execution.odte_mcp_client import TOKEN_MIN_HOURS, McpAuthStale

    requested = mode
    try:
        client.preflight(TOKEN_MIN_HOURS)
    except McpAuthStale as exc:
        logger.error("token preflight failed — forcing shadow mode: %s", exc)
        mode = MODE_SHADOW
    except AttributeError:                                     # bare test doubles: no preflight
        pass
    daemon = FastLaneDaemon(client, account_number=account_number, state_dir=state_dir,
                            mode=mode, journal_path=journal_path)
    if requested and daemon.mode != requested:
        daemon._journal({"requested_mode": requested, "effective_mode": daemon.mode,
                         "reason": "stage_file_or_token_preflight"},
                        "shadow_session_start", shadow=True, now=datetime.now(timezone.utc))
    else:
        daemon._journal({"effective_mode": daemon.mode},
                        "shadow_session_start", shadow=True, now=datetime.now(timezone.utc))
    if hasattr(client, "connect"):
        await client.connect()
    transport_wedged = False
    try:
        while True:
            now = datetime.now(timezone.utc)
            try:
                status = await asyncio.wait_for(daemon.tick(now), TICK_HARD_TIMEOUT_SECONDS)
            except asyncio.TimeoutError:
                transport_wedged = True
                logger.error("tick exceeded %ss — transport wedged; exiting for launchd "
                             "restart", TICK_HARD_TIMEOUT_SECONDS)
                try:
                    daemon._journal({"tick_timeout_seconds": TICK_HARD_TIMEOUT_SECONDS},
                                    "transport_wedged_restart", shadow=True,
                                    now=datetime.now(timezone.utc))
                except Exception:
                    pass
                break
            if once:
                return status
            if status.get("session_open"):
                spy_bars = ((daemon.tape_state or {}).get("bars") or {}).get("SPY") or []
                newest = max((b["ts"] for b in spy_bars), default=None)
                if newest is not None and (now - newest).total_seconds() > BARS_STALE_RESTART_SECONDS:
                    transport_wedged = True
                    logger.error("bars stale %.0fs mid-session — transport lying; exiting "
                                 "for launchd restart", (now - newest).total_seconds())
                    try:
                        daemon._journal({"newest_bar_ts": newest.isoformat(),
                                         "stale_seconds": round((now - newest).total_seconds())},
                                        "bars_stale_restart", shadow=True, now=now)
                    except Exception:
                        pass
                    break
            et = now.astimezone(_ET)
            if et.time() >= SESSION_END_ET and et.weekday() < 5:
                break
            sleep_s = (TICK_SECONDS.get(daemon.state, 3.0) if status.get("session_open")
                       else OFF_SESSION_SLEEP_SECONDS)
            await asyncio.sleep(sleep_s)
    finally:
        end = datetime.now(timezone.utc)
        daemon._journal({"counts": daemon.counts, "entries_locked": daemon.entries_locked,
                         "last_error": daemon.last_error},
                        "shadow_session_end", shadow=True, now=end)
        # BARS ARCHIVE (2026-08-19 ORB study): the tape's 5m bars lived only in memory, so no
        # opening-range question (15m vs 30m, head-fake rates, alignment lead times) was ever
        # answerable offline. Dump them at session end — a few KB/day makes every ORB variant a
        # deterministic replay. Best-effort: archiving can never break shutdown.
        try:
            bars = (daemon.tape_state or {}).get("bars") or {}
            if bars:
                day_dir = daemon.base_dir / "days" / end.astimezone(_ET).date().isoformat()
                day_dir.mkdir(parents=True, exist_ok=True)
                atomic_write_text(day_dir / "bars_5m.json", json.dumps(
                    {"date": end.astimezone(_ET).date().isoformat(),
                     "source": "fast_lane_tape", "schema": "parse_historicals_v1",
                     "bars": bars}, default=str))
        except Exception:
            logger.exception("bars archive failed (non-fatal)")
        # FORWARD-WALK REFRESH (2026-08-26 regime gate): the gate's ARMED/PARKED verdict reads
        # data/odte/reports/e0_forward_walk.json and fails CLOSED on a stale file, so the report
        # must refresh nightly. Run the scorer AFTER the bars archive (it scores today from the
        # file just written). Subprocess, not import: the scorer lives in scripts/ and reuses
        # study loaders — importing it here would knot the layering. Best-effort like the
        # archive: a failed refresh can never break shutdown (the gate then parks on staleness,
        # which is the safe direction).
        try:
            import subprocess
            script = Path(__file__).resolve().parents[2] / "scripts" / "odte_e0_forward.py"
            if script.exists():
                subprocess.run([sys.executable, str(script)], timeout=120,
                               capture_output=True, check=False)
        except Exception:
            logger.exception("e0 forward-walk refresh failed (non-fatal)")
        if hasattr(client, "aclose"):
            # A wedged transport can hang aclose() too — the shutdown path must never block
            # the restart the timeout just bought.
            try:
                await asyncio.wait_for(client.aclose(), timeout=10.0)
            except Exception:
                logger.warning("client close failed/timed out during shutdown (non-fatal)")
    if transport_wedged:
        raise SystemExit(1)
    return {"state": daemon.state, "counts": daemon.counts}
