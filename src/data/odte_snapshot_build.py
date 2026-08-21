"""Build the 0DTE market snapshot from raw session bars — VWAP side and opening-range side.

PURE/OFFLINE: no broker, no network, no LLM, no file I/O. The caller (Hermes) fetches bars and
passes them in.

WHY THIS MODULE EXISTS (2026-08-10). `above_vwap` and `orb_state` are the two inputs that drive
breadth, tier and entry — and until now **no tool produced them**. The controller re-authored an
ad-hoc Python script computing both, from scratch, on every tick:

    def orb(symbol):
        first_30 = bars[symbol][:6]        # assumes exactly 6 bars == 30 minutes
        state = "above" if last > high else "below" if last < low else "inside"

That is `odte_breadth`'s own lesson one level upstream: the shared *reader* was unified on
2026-08-07, but the *writer* stayed improvised. Three consequences, all observed in the journal:

* **Vocabulary drift.** 46 of 1508 recorded `orb_state` values were outside the documented
  `above|below|inside` set — `above_orb`, `above_5m_range`, `above_first_1m_range`,
  `inside_30m_range`, `above_high`. 23 of them carried a *directional* read that
  `odte_breadth.alignment` scores as "no ORB data at all", silently costing a full confirmer each
  (`above` scores 2, `above_orb` scores 1 — identical to absent).
* **A window that moves.** `bars[:6]` is only 30 minutes if the bars are 5-minute bars, and before
  10:00 ET there are fewer than 6 bars — so the "opening range" included the current price and the
  state collapsed to `inside`, suppressing every early-session breakout.
* **~60 seconds inside a 30-second budget**, re-derived every tick, which is what turned the
  2026-08-10 14:07:50 CONFIRM_ENTRY into a 14:10:02 refusal after VIXY firmed.

The opening-range window is defined HERE, once, because the snapshot spec pins the vocabulary
(`docs/hermes/v2/fast_path_snapshots.md`) but never pinned the window — which is what left it to
improvisation in the first place.

Honesty rule, matching the spec's "OMIT fields you cannot compute; never placeholder": while the
opening range is still forming, `orb_state` is omitted rather than reported as `inside`. Both read
identically to `odte_breadth.alignment` (an absent ORB and an `inside` ORB each add 0), so this
changes no score — it stops the snapshot from asserting a range that does not exist yet.
"""
from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from typing import Any, Iterable, Sequence
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

SESSION_OPEN_ET = time(9, 30)
SESSION_CLOSE_ET = time(16, 0)

# THE opening range. Improvised per-tick before 2026-08-10 (1m / 5m / 30m all appear in the
# journal); pinned here so every snapshot means the same thing by construction.
OPENING_RANGE_MINUTES = 30

# The only values odte_breadth scores. Anything else reads as "no ORB data".
ORB_ABOVE, ORB_BELOW, ORB_INSIDE = "above", "below", "inside"
CANONICAL_ORB_STATES = (ORB_ABOVE, ORB_BELOW, ORB_INSIDE)

_TS_KEYS = ("begins_at", "ts", "timestamp", "time", "t", "date", "datetime")
_OPEN_KEYS = ("open_price", "open", "o")
_HIGH_KEYS = ("high_price", "high", "h")
_LOW_KEYS = ("low_price", "low", "l")
_CLOSE_KEYS = ("close_price", "close", "c")
_VOL_KEYS = ("volume", "vol", "v")


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None  # NaN guard


def _first(block: dict, keys: Sequence[str]) -> Any:
    for k in keys:
        if k in block:
            return block[k]
    return None


def _parse_ts(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not value:
        return None
    s = str(value).strip().replace("Z", "+00:00")
    # Hermes/Go writes nanosecond precision; fromisoformat takes at most 6 fractional digits.
    import re
    s = re.sub(r"(\.\d{6})\d+", r"\1", s)
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def normalize_bar(bar: Any) -> dict | None:
    """One bar -> {ts, open, high, low, close, volume}, or None if unusable.

    Accepts the Robinhood historicals shape (`begins_at`/`*_price`, values as strings), generic
    OHLCV dicts, and positional sequences. A bar without high/low/close is dropped rather than
    guessed at.
    """
    if isinstance(bar, dict):
        ts = _parse_ts(_first(bar, _TS_KEYS))
        o = _num(_first(bar, _OPEN_KEYS))
        h = _num(_first(bar, _HIGH_KEYS))
        low = _num(_first(bar, _LOW_KEYS))
        c = _num(_first(bar, _CLOSE_KEYS))
        v = _num(_first(bar, _VOL_KEYS))
    elif isinstance(bar, (list, tuple)) and len(bar) >= 5:
        # positional (ts, o, h, l, c, v) or (o, h, l, c, v)
        if len(bar) >= 6:
            ts, o, h, low, c, v = (_parse_ts(bar[0]), _num(bar[1]), _num(bar[2]),
                                   _num(bar[3]), _num(bar[4]), _num(bar[5]))
        else:
            ts, (o, h, low, c, v) = None, (_num(bar[0]), _num(bar[1]), _num(bar[2]),
                                           _num(bar[3]), _num(bar[4]))
    else:
        return None
    if h is None or low is None or c is None:
        return None
    out = {"ts": ts, "open": o, "high": h, "low": low, "close": c,
           "volume": v if v is not None else 0.0}
    # Interpolated bars are server-synthesized gap-fill ("carry no new information") — the flag
    # must survive normalization or fake bars become indistinguishable from real ones downstream
    # (the E0 signal refuses to fire on them; the 2026-08-20 re-derivation carried them the same
    # way in the tape engine). Carried only when true, so existing consumers see no new key.
    if isinstance(bar, dict) and bar.get("interpolated") is True:
        out["interpolated"] = True
    return out


def session_bars(bars: Iterable[Any], *, session_date=None) -> list[dict]:
    """Normalized bars belonging to the RTH session, oldest first.

    Bars carrying timestamps are filtered to >= 09:30 ET on the session date, so a caller that
    over-fetches (yesterday's tail, or premarket) still gets a true session VWAP rather than a
    rolling window of "whatever I asked for". Undated bars are kept in the given order — the
    caller is then asserting they are the session.
    """
    rows = [b for b in (normalize_bar(x) for x in (bars or [])) if b]
    dated = [b for b in rows if b["ts"] is not None]
    if not dated:
        return rows
    if session_date is None:
        session_date = max(b["ts"] for b in dated).astimezone(ET).date()
    open_dt = datetime.combine(session_date, SESSION_OPEN_ET, tzinfo=ET)
    close_dt = datetime.combine(session_date, SESSION_CLOSE_ET, tzinfo=ET)
    kept = [b for b in dated if open_dt <= b["ts"].astimezone(ET) <= close_dt]
    kept.sort(key=lambda b: b["ts"])
    return kept


def session_vwap(bars: Iterable[Any], *, session_date=None) -> float | None:
    """Volume-weighted average of the typical price ((H+L+C)/3) over the session so far."""
    rows = session_bars(bars, session_date=session_date)
    num = den = 0.0
    for b in rows:
        vol = b["volume"] or 0.0
        if vol <= 0:
            continue
        num += ((b["high"] + b["low"] + b["close"]) / 3.0) * vol
        den += vol
    if den <= 0:
        return None
    return num / den


def _bar_interval(rows: list[dict]) -> timedelta:
    """Median spacing between consecutive dated bars; 5 minutes when undeterminable."""
    gaps = sorted((rows[i]["ts"] - rows[i - 1]["ts"]).total_seconds()
                  for i in range(1, len(rows)) if rows[i]["ts"] and rows[i - 1]["ts"])
    if not gaps:
        return timedelta(minutes=5)
    mid = gaps[len(gaps) // 2]
    return timedelta(seconds=mid) if mid > 0 else timedelta(minutes=5)


def opening_range(bars: Iterable[Any], *, session_date=None,
                  minutes: int = OPENING_RANGE_MINUTES, now: datetime | None = None) -> dict:
    """High/low of the first `minutes` of RTH, plus whether that window has fully elapsed.

    Selected by TIMESTAMP, never by bar count — `bars[:6]` is only 30 minutes if the bars happen
    to be 5-minute bars, and is silently wrong otherwise. `complete` is False until the window has
    closed, which is what stops an unformed range from being reported as a real one.

    `complete` needs BOTH the clock and the bars (2026-08-11). It used to ask only whether the
    newest bar was at/after the window end — but brokers return the last COMPLETED interval, so at
    10:02 the newest 5-minute bar still starts 09:55 and a fully-observed 09:30-10:00 range
    reported itself incomplete for another whole bar interval. Observed live: `orb_high 774.54`
    and `orb_low 772.58` both computed and sitting in the snapshot while `orb_state` stayed None,
    so the tape lane could not manufacture for ~5 minutes after the range it needs had closed.

    Keying off the clock ALONE would be the opposite error: a caller feeding stale bars would get
    `complete` on an under-observed range, and an `orb_high` that is too low manufactures phantom
    breakouts. So the window must also be covered — the last bar in it, plus one interval, must
    reach the end.
    """
    rows = session_bars(bars, session_date=session_date)
    if not rows:
        return {"high": None, "low": None, "complete": False, "bars": 0}
    dated = [b for b in rows if b["ts"] is not None]
    if not dated:
        # undated bars: the caller asserted these are the session, so we cannot time-slice.
        return {"high": None, "low": None, "complete": False, "bars": len(rows)}
    day = (session_date or max(b["ts"] for b in dated).astimezone(ET).date())
    open_dt = datetime.combine(day, SESSION_OPEN_ET, tzinfo=ET)
    end_dt = open_dt + timedelta(minutes=minutes)
    window = [b for b in dated if b["ts"].astimezone(ET) < end_dt]
    if not window:
        return {"high": None, "low": None, "complete": False, "bars": 0}
    interval = _bar_interval(dated)
    covered = (max(b["ts"] for b in window) + interval) >= end_dt
    elapsed = (now or datetime.now(timezone.utc)).astimezone(ET) >= end_dt
    return {"high": max(b["high"] for b in window),
            "low": min(b["low"] for b in window),
            # BOTH: the clock is past the window, and the bars actually reach its end
            "complete": bool(covered and elapsed),
            "bars": len(window)}


def orb_state(last: float | None, orb: dict) -> str | None:
    """Canonical `above|below|inside`, or None while the opening range is still forming.

    Returning None (and omitting the key upstream) is deliberate: an unformed range reported as
    `inside` is a false negative that suppresses early-session breakouts, and any spelling outside
    CANONICAL_ORB_STATES is scored by odte_breadth as no data at all.
    """
    if last is None or not orb.get("complete"):
        return None
    high, low = orb.get("high"), orb.get("low")
    if high is None or low is None:
        return None
    if last > high:
        return ORB_ABOVE
    if last < low:
        return ORB_BELOW
    return ORB_INSIDE


def minutes_to_close(now: datetime | None = None) -> float:
    now = (now or datetime.now(timezone.utc)).astimezone(ET)
    close_dt = datetime.combine(now.date(), SESSION_CLOSE_ET, tzinfo=ET)
    return round(max(0.0, (close_dt - now).total_seconds() / 60.0), 2)


def build_symbol_block(bars: Iterable[Any], last: float | None, *,
                       session_date=None, prev_close: float | None = None,
                       now: datetime | None = None) -> dict:
    """One symbol's tape block. Keys are OMITTED, never placeholdered, when uncomputable."""
    vwap = session_vwap(bars, session_date=session_date)
    orb = opening_range(bars, session_date=session_date, now=now)
    state = orb_state(last, orb)
    block: dict[str, Any] = {}
    if last is not None:
        block["last"] = last
    if vwap is not None:
        block["vwap"] = round(vwap, 6)
        if last is not None:
            block["above_vwap"] = bool(last > vwap)
    if state is not None:
        block["orb_state"] = state
    if orb.get("high") is not None:
        block["orb_high"] = round(orb["high"], 6)
        block["orb_low"] = round(orb["low"], 6)
        block["orb_complete"] = bool(orb.get("complete"))
    if prev_close and last is not None:
        block["change_pct"] = round((last / prev_close - 1.0) * 100.0, 4)
    return block


def build_market_snapshot(bars_by_symbol: dict, last_by_symbol: dict, *,
                          now: datetime | None = None, session_date=None,
                          prev_close_by_symbol: dict | None = None,
                          spot_symbol: str = "SPY", gap_pct: float | None = None,
                          extra: dict | None = None) -> dict:
    """The market.json the fast path consumes — BOTH flat keys and nested blocks.

    Emits the exact shapes in docs/hermes/v2/fast_path_snapshots.md: flat `{sym}_above_vwap` /
    `{sym}_orb_state` for the day scorer, nested `market["SPY"]` blocks for the tier computation.
    `odte_breadth.symbol_block` merges the two, but only agreement makes that safe — writing both
    from ONE computation is what guarantees they agree.
    """
    now = now or datetime.now(timezone.utc)
    prev_close_by_symbol = prev_close_by_symbol or {}
    out: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "minutes_to_close": minutes_to_close(now),
        "opening_range_minutes": OPENING_RANGE_MINUTES,
    }
    if gap_pct is not None:
        out["gap_pct"] = gap_pct

    for sym in (bars_by_symbol or {}):
        up = str(sym).upper()
        block = build_symbol_block(bars_by_symbol.get(sym),
                                   _num((last_by_symbol or {}).get(sym)),
                                   session_date=session_date, now=now,
                                   prev_close=_num(prev_close_by_symbol.get(sym)))
        if not block:
            continue
        out[up] = block
        low = up.lower()
        if "above_vwap" in block:
            out[f"{low}_above_vwap"] = block["above_vwap"]
        if "orb_state" in block:
            out[f"{low}_orb_state"] = block["orb_state"]
        if "change_pct" in block:
            out[f"{low}_change_pct"] = block["change_pct"]

    spot = _num((last_by_symbol or {}).get(spot_symbol))
    if spot is not None:
        out["spot"] = spot

    # E0-15MIN fires: the SAME shared implementation the fast-lane tape emits
    # (data/odte_e0.e0_signals), so the controller snapshot and the daemon tape cannot disagree
    # about a fire. session_bars re-normalizes; e0_signals owns every filter beyond that.
    from data.odte_e0 import E0_SYMBOLS, e0_signals
    by_upper = {str(sym).upper(): bars for sym, bars in (bars_by_symbol or {}).items()}
    if all(by_upper.get(sym) for sym in E0_SYMBOLS):
        fires = e0_signals(
            {sym: session_bars(by_upper.get(sym), session_date=session_date)
             for sym in E0_SYMBOLS}, now)
        if fires:
            out["e0"] = fires

    if extra:
        out.update(extra)
    return out


_INSTRUMENT_ID_KEYS = ("id", "instrument_id", "option_id")
_QUOTE_ID_KEYS = ("instrument_id", "id", "option_id")


def select_contract(instruments: Iterable[dict], quotes: Iterable[dict], *,
                    option_id: str | None = None, strike_price: Any = None,
                    option_type: str | None = None) -> tuple[dict, dict] | None:
    """Join one instrument to its quote, or None when no tradable match exists.

    The two payloads carry disjoint halves of a contract: instruments hold identity
    (strike/expiry/type/chain), quotes hold price and the SAME uuid under a different key
    (`instrument_id`). Joining them is what the controller has been doing by hand every tick.

    Fail-closed: an instrument that is not `active`+`tradable`, or has no matching quote, is never
    returned. A contract we cannot fully describe must not become an order.
    """
    q_by_id: dict[str, dict] = {}
    for q in quotes or []:
        if not isinstance(q, dict):
            continue
        inner = q.get("quote") if isinstance(q.get("quote"), dict) else q
        qid = str(_first(inner, _QUOTE_ID_KEYS) or "").strip()
        if qid:
            q_by_id[qid] = inner

    want_type = str(option_type or "").strip().lower() or None
    want_strike = _num(strike_price)
    for inst in instruments or []:
        if not isinstance(inst, dict):
            continue
        iid = str(_first(inst, _INSTRUMENT_ID_KEYS) or "").strip()
        if not iid:
            continue
        if option_id and iid != str(option_id).strip():
            continue
        if want_type and str(inst.get("type") or "").strip().lower() != want_type:
            continue
        if want_strike is not None and _num(inst.get("strike_price")) != want_strike:
            continue
        if str(inst.get("state") or "active").strip().lower() != "active":
            continue
        if str(inst.get("tradability") or "tradable").strip().lower() != "tradable":
            continue
        quote = q_by_id.get(iid)
        if quote:
            return inst, quote
    return None


def build_contract_snapshot(instrument: dict, quote: dict, *,
                            now: datetime | None = None) -> dict:
    """The contract.json `odte-convert` reads, from the two raw halves.

    ALWAYS stamps `generated_at`. Its absence is what produced `contract_quote_undated` on
    2026-08-10: the controller saved the raw MCP envelope, convert could not age the quote, and
    refused — correctly, since a stale quote misprices the debit.
    """
    now = now or datetime.now(timezone.utc)
    inst = instrument if isinstance(instrument, dict) else {}
    q = quote if isinstance(quote, dict) else {}
    out: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "updated_at": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "option_id": _first(inst, _INSTRUMENT_ID_KEYS),
        "chain_symbol": inst.get("chain_symbol"),
        "underlying": inst.get("chain_symbol"),
        "expiration_date": inst.get("expiration_date"),
        "state": inst.get("state"),
        "tradability": inst.get("tradability"),
    }
    otype = str(inst.get("type") or "").strip().lower() or None
    if otype:
        out["option_type"] = otype
        out["type"] = otype
    strike = _num(inst.get("strike_price"))
    if strike is not None:
        out["strike_price"] = strike
    for src, dst in (("bid_price", "bid_price"), ("ask_price", "ask_price"),
                     ("mark_price", "mark_price"), ("adjusted_mark_price", "adjusted_mark_price"),
                     ("break_even_price", "break_even_price"), ("delta", "delta"),
                     ("gamma", "gamma"), ("implied_volatility", "implied_volatility"),
                     ("open_interest", "open_interest"), ("volume", "volume"),
                     ("bid_size", "bid_size"), ("ask_size", "ask_size")):
        v = _num(q.get(src))
        if v is not None:
            out[dst] = v
    return {k: v for k, v in out.items() if v is not None}


def audit_orb_vocabulary(market: dict) -> list[dict]:
    """Non-canonical `*orb_state` values in a snapshot someone ELSE built.

    Diagnostic for the hand-built snapshots still in the journal: `odte_breadth` treats an
    unrecognized spelling as absent, so this is the difference between "the index had no opening
    range" and "the index broke out and we threw the reading away".
    """
    found: list[dict] = []

    def walk(node: Any, path: str = "") -> None:
        if not isinstance(node, dict):
            return
        for key, value in node.items():
            here = f"{path}.{key}" if path else str(key)
            if isinstance(key, str) and "orb_state" in key.lower() and isinstance(value, str):
                if value.strip().lower() not in CANONICAL_ORB_STATES:
                    directional = value.strip().lower().startswith(("above", "below"))
                    found.append({"path": here, "value": value,
                                  "directional_signal_lost": directional})
            elif isinstance(value, dict):
                walk(value, here)

    walk(market)
    return found


# ── broker snapshot ──────────────────────────────────────────────────────────────────────────
# The third of convert's three inputs. `market.json` became tool-built on 2026-08-11 and
# `contract.json` on 2026-08-12; `broker.json` was still hand-authored by the controller every
# tick, which is the class of thing that produced contract_quote_undated (the raw MCP envelope
# saved verbatim).
#
# The composition is NOT invented here — it is lifted verbatim from
# `execution.odte_mcp_client.OdteMcpClient.broker_truth`, which has been computing exactly this
# shape in production. Writing a second implementation from guessed payload shapes is what failed
# live with build_rc: 2 the first time. Equivalence is pinned by a test that replays real captured
# get_portfolio / get_option_positions / get_option_orders payloads through this function and
# compares against that method's own recorded output.
#
# `deep_find` / `broker_rows` / the two constants are the SINGLE copy for both lanes: they live
# here in `data` and `execution.odte_mcp_client` imports them, which is the legal direction.

# CANONICAL for both lanes — `execution.odte_mcp_client` imports these rather than keeping its own.
# They were briefly duplicated (2026-08-12) and drifted within hours: the copy here was missing
# `cash_available_for_trading`, and `submitted` / `pending_cancelled`. That last one is not
# cosmetic — counting `pending_cancelled` as PENDING rather than "gone" was a deliberate exit-bug
# fix, and the duplicate would have regressed it. A field-by-field equivalence check on one live
# payload did NOT catch any of it, because that payload exercised none of the missing keys.
BUYING_POWER_KEYS = ("options_buying_power", "buying_power", "account_buying_power",
                     "cash_available_for_trading")
PENDING_ORDER_STATES = {"pending", "queued", "confirmed", "placed", "open", "live",
                        "unconfirmed", "submitted", "partially_filled", "pending_cancelled"}


def deep_find(payload: Any, keys: tuple[str, ...]) -> Any:
    """First value for any of `keys` found by depth-first search, earlier keys win per level."""
    if isinstance(payload, dict):
        for key in keys:
            if key in payload and payload[key] is not None:
                return payload[key]
        for value in payload.values():
            found = deep_find(value, keys)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for item in payload:
            found = deep_find(item, keys)
            if found is not None:
                return found
    return None


def broker_rows(payload: Any) -> list[dict]:
    """Normalize a positions/orders payload to row dicts, wherever the server nests them."""
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        for key in ("results", "orders", "positions", "items", "data"):
            value = payload.get(key)
            if isinstance(value, list):
                return [r for r in value if isinstance(r, dict)]
            if isinstance(value, dict):
                inner = broker_rows(value)
                if inner:
                    return inner
    return []


def position_row_quantity(row: dict) -> float:
    """A position row's TRUE current quantity: settled + intraday.

    2026-08-20 live incident: Robinhood's option-position rows report `quantity` as the SETTLED
    quantity — a position opened TODAY shows quantity "0.0000" with the real holding in
    `intraday_quantity`. Every position this system trades is same-day, so counting `quantity`
    alone reads every live position as flat: the daemon's phantom recheck released an actively
    held IWM 299P mid-session, and the one-open-idea snapshot count has been structurally blind
    to same-day positions."""
    settled = _num(row.get("quantity")) or 0.0
    intraday = _num(row.get("intraday_quantity")) or 0.0
    return settled + intraday


def build_broker_snapshot(portfolio: Any, positions: Any, orders: Any, *,
                          account_number: str, now: datetime | None = None,
                          source: str = "odte_snapshot_build") -> dict:
    """Compose the three raw broker payloads into the snapshot convert sizes against."""
    now = now or datetime.now(timezone.utc)
    pos_rows, order_rows = broker_rows(positions), broker_rows(orders)
    today_et = now.astimezone(ET).date().isoformat()

    def _row_state(row: dict) -> str:
        return str(row.get("state") or row.get("status") or "").strip().lower()

    def _is_today(row: dict) -> bool:
        ts = _parse_ts(row.get("created_at") or row.get("updated_at"))
        return bool(ts and ts.astimezone(ET).date().isoformat() == today_et)

    # The live portfolio payload nests it: data.buying_power.buying_power (a string).
    bp_raw = deep_find(portfolio, BUYING_POWER_KEYS)
    if isinstance(bp_raw, dict):
        bp_raw = deep_find(bp_raw, BUYING_POWER_KEYS)
    return {
        "as_of": now.isoformat(timespec="seconds"),
        "source": source,
        "account_number": str(account_number),
        "buying_power": _num(bp_raw),
        "day_trades_left": _num(deep_find(portfolio, ("day_trades_left",))),
        "nonzero_option_positions_count": sum(
            1 for r in pos_rows if position_row_quantity(r) != 0),
        "open_option_orders_count": sum(
            1 for r in order_rows if _row_state(r) in PENDING_ORDER_STATES),
        "today_option_orders_count": sum(1 for r in order_rows if _is_today(r)),
    }
