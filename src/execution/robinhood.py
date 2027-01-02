"""
execution/robinhood.py — RobinhoodBroker: live robin_stocks execution adapter.

Reads go through _retry() for rate-limit / 429 handling, orders through _submit().
Confirmation prompts (AUTO_APPROVE) are NOT here — that is a CLI / portfolio-manager concern.
"""

from __future__ import annotations

import logging
import math
import os
import time
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Literal, NamedTuple
from uuid import uuid4

if TYPE_CHECKING:
    import pandas as pd

from core import progress

from .base import BrokerAdapter, OrderResult, ShortHoldings
from .fills import BrokerFill
from .order_observer import OrderObserver
from .order_registry import record_bot_order

logger = logging.getLogger(__name__)


# Order states that carry executed quantity. Robinhood reports a partially
# executed order that was then cancelled with state "cancelled" but a nonzero
# cumulative_quantity — those shares DID trade, so they count as fills too.
_EXECUTED_ORDER_STATES = frozenset({"filled", "partially_filled"})


def normalize_robinhood_order(order: dict, resolve_symbol) -> BrokerFill | None:
    """Normalize one raw robin_stocks stock-order dict into a BrokerFill.

    Returns None for orders with nothing executed (state not filled /
    partially_filled and no executed quantity), zero-quantity rows, rows with
    no usable price, and rows whose instrument URL cannot be resolved to a
    symbol (`resolve_symbol(url) -> str | None`).

    Raw order payloads carry: state, side, instrument (URL — no symbol),
    cumulative_quantity, average_price, executed_notional {amount, ...}, and
    executions [{price, quantity, timestamp, ...}].
    """
    if not isinstance(order, dict):
        return None

    try:
        quantity = float(order.get("cumulative_quantity") or 0.0)
    except (TypeError, ValueError):
        quantity = 0.0
    state = str(order.get("state") or "").lower()
    if not 0 < quantity < math.inf or state not in _EXECUTED_ORDER_STATES | {"cancelled", "canceled"}:
        return None

    side = str(order.get("side") or "").lower()
    if side not in ("buy", "sell"):
        return None
    order_id = str(order.get("id") or "")
    if not order_id:
        return None

    # Executed notional: sum of executions, else broker's executed_notional,
    # else average_price × quantity.
    executions = order.get("executions") or []
    if not isinstance(executions, list):
        return None
    amount = 0.0
    shares = 0.0
    for ex in executions:
        try:
            px, qty = float(ex.get("price")), float(ex.get("quantity"))
        except (TypeError, ValueError, AttributeError):
            break
        if not (0 < px < math.inf and 0 < qty < math.inf):
            break
        shares += qty
        amount += px * qty
    # Never divide a partial execution subtotal by the full share count.
    if not math.isclose(shares, quantity) or not 0 < amount < math.inf:
        notional = order.get("executed_notional")
        raw = notional.get("amount") if isinstance(notional, dict) else notional
        try:
            amount = float(raw or 0.0)
        except (TypeError, ValueError):
            amount = 0.0
    try:
        avg_price = float(order.get("average_price") or 0.0)
    except (TypeError, ValueError):
        avg_price = 0.0
    if amount <= 0 and avg_price > 0:
        amount = avg_price * quantity
    price = amount / quantity if amount > 0 else avg_price
    if not (0 < price < math.inf and 0 < amount < math.inf):
        return None  # nothing priceable actually executed

    # Symbol: raw orders carry an instrument URL, never a symbol key.
    symbol = order.get("symbol")
    if not symbol:
        url = order.get("instrument")
        symbol = resolve_symbol(url) if url else None
    if not symbol:
        logger.warning(f"Order {order_id[:8]}...: could not resolve instrument to a symbol")
        return None

    stamps = [x.get("timestamp") for x in executions if isinstance(x, dict) and x.get("timestamp")]
    if not stamps:
        stamps = [order.get("last_transaction_at")]
    try:
        parsed = [datetime.fromisoformat(str(ts).replace("Z", "+00:00")) for ts in stamps]
        if any(ts.tzinfo is None for ts in parsed):
            logger.warning(
                f"Order {order_id[:8]}...: naive execution timestamp (no timezone) — skipped"
            )
            return None
        latest = max(parsed).astimezone(timezone.utc)
    except (ValueError, OverflowError):
        logger.warning(
            f"Order {order_id[:8]}...: missing or unparseable execution timestamp — skipped"
        )
        return None
    executed_at = latest.isoformat(timespec="microseconds").replace("+00:00", "Z")

    return BrokerFill(
        order_id=order_id,
        symbol=str(symbol),
        side=side,
        quantity=quantity,
        price=price,
        amount=amount,
        executed_at=executed_at,
        source="robinhood",
    )


class _PaginationFilter:
    """Text stream that swallows robin_stocks' per-page progress lines."""

    _NOISE = ("Loading page ", "Found Additional pages.")

    def __init__(self, inner) -> None:
        self._inner = inner
        self._drop_newline = False

    def write(self, text: str) -> int:
        # print() writes the message and its newline as two separate calls.
        if any(text.startswith(n) for n in self._NOISE):
            self._drop_newline = True
            return len(text)
        if self._drop_newline and text == "\n":
            self._drop_newline = False
            return 1
        self._drop_newline = False
        return self._inner.write(text)

    def flush(self) -> None:
        self._inner.flush()


class _Unanswered(NamedTuple):
    """An order that was sent, got no answer and was not found at the broker."""

    symbol: str
    side: str
    dollars: float  # held back from cash
    sent_at: datetime
    ref_id: str | None  # ours; None if the library did not take it


class RobinhoodBroker(BrokerAdapter):
    """Live broker backed by robin_stocks."""

    def __init__(self) -> None:
        try:
            import robin_stocks.robinhood as rb

            self._rb = rb
        except ImportError as e:
            raise RuntimeError("robin_stocks not installed") from e
        self._orders_cache: list | None = None
        self._install_default_request_timeout()
        self._quiet_pagination_output()

    # robin_stocks issues every GET as SESSION.get(url) with NO timeout, so one
    # half-open connection blocks forever (2026-12-22: quote batch 36 hung for four
    # hours and no snapshot was written). POSTs already pass timeout=16.
    _DEFAULT_REQUEST_TIMEOUT_S: float = 30.0

    def _quiet_pagination_output(self) -> None:
        """Drop robin_stocks' "Found Additional pages." / "Loading page N ..." chatter.

        The library prints one line per page through its own output stream; a full
        order-history read is 14+ such lines that carry no information. Everything
        else it prints (login prompts, ticker warnings) still reaches the terminal.
        """
        helper = getattr(self._rb, "helper", None)
        if helper is None or isinstance(helper.get_output(), _PaginationFilter):
            return
        helper.set_output(_PaginationFilter(helper.get_output()))

    def _install_default_request_timeout(self) -> None:
        try:
            session = self._rb.helper.SESSION
        except AttributeError:
            return
        if getattr(session, "_di_default_timeout", False):
            return
        _request = session.request
        _timeout = self._DEFAULT_REQUEST_TIMEOUT_S

        def _request_with_timeout(method, url, **kwargs):
            if kwargs.get("timeout") is None:
                kwargs["timeout"] = _timeout
            return _request(method, url, **kwargs)

        session.request = _request_with_timeout
        session._di_default_timeout = True

    # Robinhood pays fractional orders from cash (never margin) and validates
    # quantity × ask at submission. robin_stocks converts dollars to a share count
    # rounded to 0.01 sh and the ask drifts between quote and order, so a $40.00
    # order into $40.00 of cash lands at $40.02 and is rejected with "You can only
    # purchase N shares of X" (2026-09-16 BWLP/HMY/B). Robinhood's own N in that
    # message is floor(cash / price) — no collar hold on whole shares — so 2% covers
    # rounding (≤0.5%) plus normal intra-second drift without stranding a share.
    buy_cash_buffer_pct: float = 0.02

    # After placement an order is "unconfirmed"; Robinhood may still reject it a
    # few seconds later (2026-09-16: a $40 QQQ order logged as placed was rejected
    # and the sleeve accounting never noticed). Poll briefly for a terminal state.
    _ORDER_SETTLE_TIMEOUT_S: float = 8.0
    _ORDER_SETTLE_POLL_S: float = 2.0
    _ORDER_FAILED_STATES: frozenset[str] = frozenset(
        {"rejected", "cancelled", "canceled", "failed"}
    )

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------

    def login(
        self, username: str | None, password: str | None, mfa_secret: str | None = None
    ) -> None:
        if not username or not password:
            raise ValueError("Missing required env vars: RB_ACCT and RB_CREDS must be set in .env")

        import pyotp

        mfa_code = None
        if mfa_secret:
            mfa_secret = mfa_secret.strip().replace(" ", "").replace("-", "").upper()
            # Base32 alphabet is A-Z and 2-7 ONLY. Name the offending characters so
            # the .env can actually be fixed — the generic pyotp error ("Non-base32
            # digit found") doesn't say what's wrong. Common causes: pasted a
            # recovery/backup code or hex string instead of the TOTP setup key, or
            # OCR-style confusions (0 vs O, 1 vs I, 8 vs B).
            _bad = sorted({c for c in mfa_secret if c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"})
            if _bad:
                logger.error(
                    f"RB_MFA_SECRET contains non-base32 character(s) {_bad} — base32 "
                    f"uses only A-Z and 2-7. Use the TOTP *setup key* from Robinhood's "
                    f"authenticator-app enrollment (not a backup/recovery code). "
                    f"Login will rely on the cached session until this is fixed."
                )
            else:
                try:
                    mfa_code = pyotp.TOTP(mfa_secret).now()
                    logger.info("MFA code generated from RB_MFA_SECRET")
                except Exception as e:
                    logger.error(
                        f"MFA generation failed: {e} — check RB_MFA_SECRET in .env (must be plain base32)"
                    )

        # robin_stocks PRINTS "Login failed..." and returns normally when the
        # device-approval challenge times out — success must be VERIFIED, not
        # assumed, or every downstream call dies with "can only be called when
        # logged in" while the log claims we authenticated.
        def _verify(resp, context: str) -> None:
            if not (isinstance(resp, dict) and resp.get("access_token")):
                raise RuntimeError(
                    f"Robinhood login did not produce an authenticated session "
                    f"({context}: device-approval timeout or bad credentials/MFA)"
                )

        try:
            resp = self._login_with_deadline(username, password, mfa_code)
            _verify(resp, "automatic login")
            logger.info("Logged in to Robinhood")
        except Exception as e:
            if "mfa_required" in str(e).lower() and not mfa_code:
                from core.progress import read_input

                mfa_code = read_input("Enter MFA code: ").strip()
                resp = self._rb.login(
                    username=username, password=password, mfa_code=mfa_code, store_session=True
                )
                _verify(resp, "manual MFA login")
                logger.info("Logged in with manual MFA code")
            else:
                raise

    # A device-approval challenge lives 5 minutes; past that it can never validate.
    _LOGIN_DEADLINE_S: int = 330

    def _login_with_deadline(self, username: str, password: str, mfa_code: str | None):
        """rb.login with a hard deadline.

        robin_stocks polls the push-approval status in a `while True` that only
        exits on "validated" — an "expired" challenge spins forever (2026-12-02).
        The expired challenge came from a stale ~/.tokens/robinhood.pickle: its
        old device token goes into the login payload and Robinhood answers with
        that device's dead challenge. On deadline, move the pickle aside so the
        next run starts from a fresh device token and a fresh prompt.
        """
        import signal
        import threading

        def _call():
            return self._rb.login(
                username=username, password=password, mfa_code=mfa_code, store_session=True
            )

        if threading.current_thread() is not threading.main_thread() or not hasattr(
            signal, "SIGALRM"
        ):
            return _call()

        # BaseException, not TimeoutError: robin_stocks wraps the approval poll in
        # `except Exception: print(...)` and returns None, and urllib3 turns a
        # builtin TimeoutError raised mid-read into a ReadTimeout — either way the
        # cleanup below never ran. `fired` also covers a deadline that is swallowed.
        class _LoginDeadline(BaseException):
            pass

        fired = False

        def _on_deadline(_signum, _frame):
            nonlocal fired
            fired = True
            raise _LoginDeadline("device approval was not validated in time")

        previous = signal.signal(signal.SIGALRM, _on_deadline)
        signal.alarm(self._LOGIN_DEADLINE_S)
        try:
            resp = _call()
            if not fired:
                return resp
            raise _LoginDeadline("device approval was not validated in time")
        except _LoginDeadline as e:
            pickle_path = os.path.join(os.path.expanduser("~"), ".tokens", "robinhood.pickle")
            if os.path.isfile(pickle_path):
                os.replace(pickle_path, pickle_path + ".stale")
            raise RuntimeError(
                f"Robinhood login timed out after {self._LOGIN_DEADLINE_S}s ({e}). "
                f"Any stale session file was moved aside — re-run and approve the "
                f"NEW prompt in the Robinhood app within 5 minutes."
            ) from e
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)

    # ------------------------------------------------------------------
    # Internal retry helper
    # ------------------------------------------------------------------

    def _retry(self, fn, *args, max_retries: int = 3, retry_on_none: bool = False, **kwargs):
        import random

        for attempt in range(max_retries):
            try:
                result = fn(*args, **kwargs)
            except Exception as exc:
                msg = str(exc).lower()
                if "429" in msg or "too many requests" in msg or "throttle" in msg:
                    wait = (2**attempt) * (1.0 + random.random())
                    logger.warning(
                        f"Rate-limited on {fn.__name__} (attempt {attempt + 1}/{max_retries}), "
                        f"sleeping {wait:.1f}s"
                    )
                    time.sleep(wait)
                    continue
                raise
            if result is None and retry_on_none and attempt < max_retries - 1:
                wait = (2**attempt) * (1.0 + random.random())
                logger.warning(
                    f"{fn.__name__} returned None (possible 429) — "
                    f"attempt {attempt + 1}/{max_retries}, sleeping {wait:.1f}s"
                )
                time.sleep(wait)
                continue
            return result
        return fn(*args, **kwargs)  # final attempt — let it raise

    # ------------------------------------------------------------------
    # Placing an order
    # ------------------------------------------------------------------

    _unanswered: tuple[_Unanswered, ...] = ()
    _LOOK_FOR_ORDER_S: tuple[float, ...] = (2.0, 4.0, 8.0)  # pauses before each look

    def _submit(self, fn, symbol: str, side: str, size, dollars: float | None = None, **kw):
        """Send one order: the broker's answer, or None when nobody knows what became of it.

        A refusal that is clearly one (429 and most other 4xx) is tried again. A time-out, a broken
        connection or a 5xx is not: the order may exist. We look for it at the broker by our own
        ref_id, and never send it again if it is not there either.
        """
        import random

        self._settle_unanswered()
        if any((o.symbol, o.side) == (symbol, side) for o in self._unanswered):
            logger.error(f"{symbol}: an earlier {side} order has no answer yet, sending no other")
            return {"detail": "an earlier order has no answer yet"}

        refused: dict = {}
        for attempt in range(3):
            if attempt:
                time.sleep((2 ** (attempt - 1)) * (1.0 + random.random()))
            sent_at = datetime.now(timezone.utc)
            try:
                # jsonify=False hands back the HTTP response; otherwise a time-out, a 5xx and
                # a 429 would all be None.
                answer, ref_id = self._with_own_ref_id(fn, symbol, size, jsonify=False, **kw)
            except Exception as exc:  # raised while preparing; request_post itself never raises
                text = str(exc).lower()
                if attempt < 2 and ("429" in text or "too many" in text or "throttle" in text):
                    logger.warning(f"{symbol}: rate-limited before the {side} order was sent")
                    continue
                raise
            status = getattr(answer, "status_code", None)
            if status is not None and 404 <= status < 500 and status != 408:
                refused = {"detail": f"refused with HTTP {status}"}
                logger.warning(
                    f"{symbol}: {side} order {refused['detail']}, try {attempt + 1} of 3"
                )
                continue
            info = self._order_info(answer)
            if info is None:
                if dollars is None:
                    dollars = self._cost(symbol, size) if side == "buy" else 0.0
                lost = _Unanswered(symbol, side, dollars, sent_at, ref_id)
                logger.warning(f"{symbol}: no answer to the {side} order, looking for it")
                info = self._look_for(lost)
                if info is None:
                    self._unanswered += (lost,)
                    logger.error(
                        f"{symbol}: {side.upper()} ORDER UNKNOWN. The answer was lost and the order "
                        "was not found. It counts as placed and is not sent again. Check the app."
                    )
                    return None
            return info
        return refused

    def _with_own_ref_id(self, fn, *args, **kw):
        """(answer, the ref_id the order carried). robin_stocks calls uuid4() for it while it puts
        the order together, and has no argument for one of ours, so for this one call its `uuid4`
        gives our value. If the library stops asking for it, the order still goes out, but an
        error says so, and a lost order of that kind is then never matched to anything."""
        orders, ref_id, asked = self._rb.orders, str(uuid4()), []
        theirs = getattr(orders, "uuid4", None)
        if theirs is not None:
            orders.uuid4 = lambda: asked.append(1) or ref_id
        try:
            answer = fn(*args, **kw)
        finally:
            if theirs is not None:
                orders.uuid4 = theirs
        if len(asked) == 1:
            return answer, ref_id
        logger.error(
            "robin_stocks no longer takes our ref_id. Orders still work, but one without an "
            "answer cannot be recognised at the broker. Check the installed version."
        )
        return answer, None

    @staticmethod
    def _order_info(answer) -> dict | None:
        """The JSON of an answer; None when it does not tell whether an order exists."""
        if isinstance(answer, dict):
            return answer
        status = getattr(answer, "status_code", 500)
        if status >= 500 or status == 408:
            return None
        try:
            info = answer.json()
        except ValueError:
            info = None
        if isinstance(info, dict):
            return info
        return {"detail": f"refused with HTTP {status}"} if status >= 400 else None

    def _find_order(self, lost: _Unanswered) -> dict | None:
        """The order if the broker lists it. None proves nothing: the list may lag or fail.

        Only our ref_id counts. Name, side, time and even the share count can be those of an
        order the owner placed by hand."""
        from robin_stocks.robinhood.urls import orders_url

        if lost.ref_id is None:
            return None
        day_before = lost.sent_at - timedelta(days=1)  # the filter takes dates, their clock
        url = orders_url(start_date=day_before.strftime("%Y-%m-%d"))
        try:
            while url:
                page = self._rb.helper.request_get(url, "regular")
                for order in page["results"]:
                    if order.get("ref_id") == lost.ref_id:
                        return order
                url = page.get("next")
        except Exception as exc:
            logger.warning(f"Could not read the order list: {exc}")
        return None

    def _cost(self, symbol: str, quantity: float) -> float:
        """What a whole-share purchase costs at the latest price; unlimited if that is unknown."""
        try:
            return float(self._rb.get_latest_price(symbol)[0]) * quantity
        except Exception:
            return math.inf

    def _look_for(self, lost: _Unanswered) -> dict | None:
        for pause in self._LOOK_FOR_ORDER_S:
            time.sleep(pause)
            order = self._find_order(lost)
            if order is not None:
                logger.warning(f"{lost.symbol}: the {lost.side} order exists, id={order['id']}")
                return order
        return None

    def _settle_unanswered(self) -> None:
        """Look again for orders without an answer; one that is found needs no reserve."""
        for lost in self._unanswered:
            order = self._find_order(lost)
            if order is not None:
                logger.warning(f"{lost.symbol}: the {lost.side} order exists, id={order['id']}")
                self._register_bot_order(order, lost.symbol, lost.side)
                self._unanswered = tuple(o for o in self._unanswered if o is not lost)
                self._orders_cache = None  # the cash figure must see it

    @staticmethod
    def _unknown_order(symbol: str, side: Literal["buy", "sell"], amount: float, quantity: float):
        detail = "answer lost, order not found at the broker"
        return OrderResult(symbol, side, amount, quantity, True, None, "unknown", detail)

    # ------------------------------------------------------------------
    # Buy orders
    # ------------------------------------------------------------------

    @staticmethod
    def _register_bot_order(res, symbol: str, side: str) -> None:
        """Persist a submitted order id in the bot-order registry so the
        manual-action scanner (portfolio.manual_actions) can attribute the
        fill to the bot. Lives at the placement sites — not in OrderObserver —
        because order observation is gated on an active progress scope and the
        registry must catch EVERY bot order. record_bot_order never raises."""
        if isinstance(res, dict) and res.get("id"):
            record_bot_order(str(res["id"]), symbol, side)

    def _report_order(self, method, *args, **kwargs):
        # Isolate reporting even when an adapter is reused between commands.
        try:
            scope = progress.observation_scope()
            if scope is None:
                return
            observer = getattr(self, "_order_observer", None)
            if observer is None or observer.scope is not scope:
                observer = self._order_observer = OrderObserver(scope)
            getattr(observer, method)(*args, **kwargs)
        except Exception:
            progress.observe(
                "outcome", status="COMPLETED WITH WARNINGS", reason="Order observation unavailable"
            )

    def reconcile_run_orders(self):
        poll = getattr(getattr(self._rb, "orders", None), "get_stock_order_info", None)
        self._report_order("reconcile", poll)
        self._settle_unanswered()
        for lost in self._unanswered:
            logger.error(
                f"{lost.symbol}: {lost.side} order of {lost.sent_at:%H:%M} UTC is still UNKNOWN. "
                "Check in the app whether it exists."
            )
        self._unanswered = ()
        self._order_observer = None

    def _await_order_state(self, order_id: str, initial_state: str) -> tuple[str, str]:
        """Poll a just-placed order until it reaches a terminal state or the
        settle timeout expires. Returns (state, detail); detail is non-empty only
        when the broker rejected/cancelled the order. A missing poll endpoint or a
        transport error leaves the initial state untouched (never a false failure)."""
        poll = getattr(getattr(self._rb, "orders", None), "get_stock_order_info", None)
        if poll is None:
            return initial_state, ""
        state = initial_state or "unconfirmed"
        detail = ""
        deadline = time.monotonic() + self._ORDER_SETTLE_TIMEOUT_S
        while True:
            try:
                info = poll(order_id) or {}
            except Exception as exc:  # read-only probe — never fail the order on it
                logger.debug(f"order {order_id[:8]} state poll failed: {exc}")
                break
            self._report_order("update", order_id, info)
            state = str(info.get("state") or state)
            if state == "filled":
                break
            if state in self._ORDER_FAILED_STATES:
                detail = str(info.get("reject_reason") or state)
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(self._ORDER_SETTLE_POLL_S)
        return state, detail

    def buy_fractional(self, symbol: str, amount: float) -> OrderResult:
        res = None
        try:
            if amount < 1:  # robin_stocks would answer None without sending anything
                res = {"detail": "below the $1 minimum"}
            else:
                res = self._submit(
                    self._rb.orders.order_buy_fractional_by_price, symbol, "buy", amount, amount
                )
        except Exception as e:
            logger.error(f"{symbol}: fractional buy exception: {e}")
            return OrderResult(symbol, "buy", amount, 0.0, False, None, "error", str(e))
        finally:
            self._register_bot_order(res, symbol, "buy")
            self._report_order("submitted", symbol, "buy", res, amount=amount)
            time.sleep(1.5)
        if res is None:
            return self._unknown_order(symbol, "buy", amount, 0.0)

        if res and res.get("id"):
            state, reject = self._await_order_state(res["id"], res.get("state", "confirmed"))
            if reject:
                logger.warning(
                    f"{symbol}: fractional buy ${amount:.2f} placed then {state} — {reject}"
                )
                return OrderResult(symbol, "buy", amount, 0.0, False, res["id"], state, reject)
            logger.info(f"Buy {symbol} ${amount:.2f}: state={state}, id={res['id'][:8]}...")
            return OrderResult(
                symbol=symbol,
                side="buy",
                amount=amount,
                quantity=0.0,
                success=True,
                order_id=res["id"],
                state=state,
            )

        detail = (res.get("detail") or repr(res)) if res else "None response"
        logger.warning(f"{symbol}: fractional buy rejected — {detail}")
        return OrderResult(symbol, "buy", amount, 0.0, False, None, "rejected", detail)

    def buy_whole(self, symbol: str, quantity: int) -> OrderResult:
        res = None
        try:
            res = self._submit(self._rb.orders.order_buy_market, symbol, "buy", quantity)
        except Exception as e:
            logger.error(f"{symbol}: whole-share market order failed: {e}")
            return OrderResult(symbol, "buy", 0.0, float(quantity), False, None, "error", str(e))
        finally:
            self._register_bot_order(res, symbol, "buy")
            self._report_order("submitted", symbol, "buy", res, quantity=quantity)
            time.sleep(1.5)
        if res is None:
            return self._unknown_order(symbol, "buy", 0.0, float(quantity))

        if res and res.get("id"):
            state, reject = self._await_order_state(res["id"], res.get("state", "confirmed"))
            if reject:
                logger.warning(
                    f"{symbol}: whole-share buy x{quantity} placed then {state} — {reject}"
                )
                return OrderResult(
                    symbol, "buy", 0.0, float(quantity), False, res["id"], state, reject
                )
            logger.info(f"Buy {symbol} {quantity} share(s): state={state}, id={res['id'][:8]}...")
            return OrderResult(
                symbol=symbol,
                side="buy",
                amount=0.0,
                quantity=float(quantity),
                success=True,
                order_id=res["id"],
                state=state,
            )

        detail = (res.get("detail") if res else "None response") or "rejected"
        logger.warning(f"{symbol}: whole-share order rejected — {detail}")
        return OrderResult(symbol, "buy", 0.0, float(quantity), False, None, "rejected", detail)

    # ------------------------------------------------------------------
    # Sell orders
    # ------------------------------------------------------------------

    def sell(self, symbol: str, quantity: float) -> OrderResult:
        # Re-fetch live position to guard against a stale holdings snapshot.
        # Raw position dicts carry an instrument URL, not a symbol, so resolve the
        # symbol's instrument URL first and match positions on it.
        try:
            inst_url: str | None = None
            try:
                instruments = self._rb.get_instruments_by_symbols(symbol) or []
                inst_url = next(
                    (
                        i["url"]
                        for i in instruments
                        if i and i.get("url") and i.get("symbol") == symbol
                    ),
                    None,
                )
            except Exception as e:
                logger.warning(f"Instrument URL resolution failed for {symbol}: {e}")

            # Prefer open positions (cheaper; get_all_positions includes every
            # position ever traded, with qty 0 for closed ones).
            get_positions = (
                getattr(self._rb, "get_open_stock_positions", None) or self._rb.get_all_positions
            )
            live_positions = get_positions() or []
            live_pos = next(
                (
                    p
                    for p in live_positions
                    if (inst_url is not None and p.get("instrument") == inst_url)
                    or p.get("symbol") == symbol  # fallback for sources that include it
                ),
                None,
            )
            if live_pos is None and inst_url is None:
                # Could not resolve the instrument and nothing matched — cannot
                # verify; fall through to the cached quantity rather than skip.
                raise RuntimeError("instrument URL unresolved and no position matched")
            live_qty = float(live_pos.get("quantity", 0)) if live_pos else 0.0
            if live_qty <= 0:
                logger.warning(
                    f"Skipping sell for {symbol}: position already closed (live qty={live_qty})"
                )
                return OrderResult(
                    symbol, "sell", 0.0, 0.0, False, None, "skipped", "position already closed"
                )
            quantity = min(quantity, live_qty)  # clamp trims; never sell more than held
        except Exception as e:
            logger.warning(
                f"Could not verify live position for {symbol}: {e} — using cached quantity"
            )

        is_fractional = quantity != int(quantity)
        res = None
        try:
            if is_fractional:
                res = self._submit(
                    self._rb.orders.order_sell_fractional_by_quantity, symbol, "sell", quantity
                )
            else:
                res = self._submit(
                    self._rb.order_sell_market, symbol, "sell", int(quantity), timeInForce="gfd"
                )
        except Exception as e:
            logger.error(f"Sell order exception for {symbol}: {e}")
            return OrderResult(symbol, "sell", 0.0, quantity, False, None, "error", str(e))
        finally:
            self._register_bot_order(res, symbol, "sell")
            self._report_order("submitted", symbol, "sell", res, quantity=quantity)
            time.sleep(1.5)
        if res is None:
            return self._unknown_order(symbol, "sell", 0.0, quantity)

        if not res:
            logger.warning(f"Sell order returned None for {symbol}")
            return OrderResult(
                symbol, "sell", 0.0, quantity, False, None, "rejected", "None response"
            )

        order_id = res.get("id")
        if not order_id:
            detail = res.get("detail") or repr(res)
            logger.error(f"Sell rejected for {symbol}: {detail}")
            return OrderResult(symbol, "sell", 0.0, quantity, False, None, "rejected", detail)

        # Same confirmation the buy path does: an order id only means "accepted".
        state, reject = self._await_order_state(order_id, res.get("state", "confirmed"))
        if reject:
            logger.warning(f"{symbol}: sell qty={quantity} placed then {state} — {reject}")
            return OrderResult(symbol, "sell", 0.0, quantity, False, order_id, state, reject)
        logger.info(
            f"Sell order placed for {symbol}: qty={quantity}, state={state}, id={order_id[:8]}..."
        )
        return OrderResult(
            symbol=symbol,
            side="sell",
            amount=0.0,
            quantity=quantity,
            success=True,
            order_id=order_id,
            state=state,
        )

    # ------------------------------------------------------------------
    # Account queries
    # ------------------------------------------------------------------

    _HOLDINGS_TRIES: int = 3
    _HOLDINGS_RETRY_S: float = 2.0
    _short_before: tuple[str, ...] | None = ()  # what the last list still lacked after all tries

    def get_holdings(self) -> dict:
        """All open positions, or `ShortHoldings` when the list stays incomplete.

        build_holdings() silently leaves out a position when any request for it fails, so the
        result is compared with the open-positions list. A name that was lacking after every try
        gets one try per later call, so a position without a quote cannot multiply the requests.
        """
        holdings: dict = {}
        missing: dict[str, dict] | None = None
        for attempt in range(self._HOLDINGS_TRIES):
            if attempt:
                time.sleep(self._HOLDINGS_RETRY_S * attempt)
            try:
                fetched = self._rb.build_holdings() or {}
            except Exception as e:
                logger.warning(f"Could not fetch holdings: {e}")
                fetched = {}
            earlier, holdings = holdings, fetched
            missing = self._missing_holdings(holdings)
            if missing:  # two tries can each lack another name
                holdings |= {s: earlier[s] for s in missing if s in earlier}
                missing = {s: row for s, row in missing.items() if s not in earlier}
            if missing == {}:
                self._short_before = ()
                return holdings
            if (missing and tuple(missing)) == self._short_before:
                break
        self._short_before = tuple(missing) if missing else None
        if missing is None:
            logger.error(
                "HOLDINGS NOT CHECKED: the list of open positions could not be read — "
                f"{len(holdings)} holding(s) known, others may be missing"
            )
        else:
            for symbol, row in missing.items():
                row["reason"] = self._why_missing(symbol)
            names = ", ".join(f"{s} ({row['reason']})" for s, row in missing.items())
            logger.error(f"HOLDINGS INCOMPLETE: no data for {names}")
        return ShortHoldings(holdings, missing or {})

    def _why_missing(self, symbol: str) -> str:
        """"no price" also covers a quote request that failed; weeks of it are another matter."""
        if symbol.startswith("instrument "):
            return "name unknown"
        try:
            price = self._rb.get_latest_price(symbol)[0]
            return "no price" if price is None else "a request failed"
        except Exception:
            return "no price"

    def _open_positions(self) -> list[dict] | None:
        """Every open position, or None when any page of the list could not be read.

        get_open_stock_positions() answers [] both for an empty account and for a failed
        request, and keeps quiet about a lost second page."""
        from robin_stocks.robinhood.urls import positions_url

        url, query, rows = positions_url(), {"nonzero": "true"}, []
        while url:
            page = self._rb.helper.request_get(url, "regular", query)
            if not isinstance(page, dict) or not isinstance(page.get("results"), list):
                return None
            rows += page["results"]
            url, query = page.get("next"), None
        return rows

    def _missing_holdings(self, holdings: dict) -> dict[str, dict] | None:
        """Open positions absent from `holdings`; None when the positions list is unreadable."""
        try:
            positions = self._open_positions()
            if positions is None:
                return None
            held_ids = {str(h.get("id")) for h in holdings.values()}
            missing = {}
            for row in sorted(positions, key=lambda p: str(p["instrument"])):
                url = str(row["instrument"])
                instrument_id = url.rstrip("/").rsplit("/", 1)[-1]
                if float(row.get("quantity") or 0) <= 0 or instrument_id in held_ids:
                    continue
                symbol = self.resolve_instrument_symbol(url) or f"instrument {instrument_id}"
                if symbol not in holdings:
                    missing[symbol] = {k: row.get(k) for k in ("quantity", "average_buy_price")}
            return missing
        except Exception as e:
            logger.warning(f"Could not read the open positions: {e}")
            return None

    def get_cash(self) -> float:
        """Return cash minus committed-but-not-settled buy orders."""
        self.cash_unknown = False
        try:
            cash = self._read_cash()
        except Exception as e:
            return self._unknown_cash(f"the balance could not be read ({e})")

        try:
            committed, order = 0.0, None
            open_orders = self.get_open_orders()
            if self._orders_cache is None:
                raise ValueError("the open orders could not be read")
            for order in open_orders:
                if order.get("side") != "buy":
                    continue
                if order.get("state") not in ("confirmed", "queued", "unconfirmed"):
                    continue
                order_type = order.get("type")
                if order_type == "market" and order.get("extended_hours", False):
                    continue
                if order_type == "market":
                    for field in ("executed_notional", "total_notional", "dollar_based_amount"):
                        nested = order.get(field) or {}
                        amt = nested.get("amount")
                        if amt:
                            committed += float(amt)
                            break
                elif order_type == "limit":
                    committed += float(order.get("quantity", 0)) * float(order.get("price", 0))

            available = cash - committed
            progress.observe(
                "allocation", phase="update", cash=max(0.0, available), committed=committed
            )
        except Exception as e:
            progress.observe(
                "health", source="Cash", status="degraded", detail="Pending commitments unavailable"
            )
            why = self._uncounted(order) if order else str(e)
            return self._unknown_cash(
                f"${cash:,.2f} in the account, but not how much of it waiting purchases take ({why})"
            )

        if self._unanswered:
            held_back = sum(o.dollars for o in self._unanswered if o.side == "buy")
            logger.warning(f"${held_back:,.2f} held back for purchases without an answer")
            available = max(0.0, available - held_back)
        logger.info(
            f"Cash: ${available:,.2f} available "
            f"(total=${cash:,.2f}, pending=${cash - available:,.2f})"
        )
        return max(0.0, available)

    _CASH_TRIES: int = 3
    _CASH_RETRY_S: float = 2.0
    cash_read_failures: int = 0  # balances that stayed unreadable after all tries
    cash_unknown: bool = False  # the last answer of get_cash(); the manager then buys nothing

    def _unknown_cash(self, why: str) -> float:
        from .base import UnknownCash

        self.cash_unknown = True
        self.cash_read_failures += 1
        logger.error(f"CASH UNKNOWN: {why}. Nothing is spent.")
        unknown = UnknownCash()
        progress.observe("allocation", phase="update", cash=unknown)
        return unknown

    def _read_cash(self) -> float:
        """The account's cash; raises when it stays unreadable. build_user_profile() leaves the key
        out when the account request failed, which is not the same as no money."""
        for attempt in range(self._CASH_TRIES):
            if attempt:
                time.sleep(self._CASH_RETRY_S * attempt)
            try:
                cash = float(self._rb.account.build_user_profile()["cash"])
                if math.isfinite(cash):
                    return cash
            except Exception as e:
                logger.warning(f"Could not fetch cash ({type(e).__name__}: {e})")
        raise ValueError(f"no balance after {self._CASH_TRIES} tries")

    def get_portfolio_value(self) -> float:
        try:
            return float(self._rb.account.build_user_profile().get("equity", 0) or 0)
        except Exception as e:
            logger.warning(f"Could not fetch portfolio value: {e}")
            return 0.0

    def get_order_history(self, since: str | None = None) -> list[BrokerFill]:
        """Executed fills from the account's full stock-order history.

        `since` (ISO date/datetime) is passed to Robinhood as an
        updated_at[gte] filter and re-applied client-side on the execution
        date (an old order can be `updated_at`-bumped without new executions).
        """
        try:
            orders = self._retry(
                self._rb.orders.get_all_stock_orders, start_date=since, retry_on_none=True
            )
            if not isinstance(orders, list) or any(not isinstance(o, dict) for o in orders):
                raise ValueError("Missing or invalid order history")
        except Exception as e:
            raise RuntimeError("Could not read Robinhood order history. No trades imported.") from e

        fills: list[BrokerFill] = []
        for order in orders:
            # The ledger uses final order IDs, not incremental execution IDs. A live
            # partial could grow later; defer it until filled or cancelled.
            if str(order.get("state", "")).lower() == "partially_filled":
                logger.warning("Deferring a partially filled open order until it closes.")
                continue
            fill = normalize_robinhood_order(order, self.resolve_instrument_symbol)
            if fill is None:
                continue
            # ISO-8601 strings: date-prefix comparison is chronological.
            if since and fill.executed_at and fill.executed_at[:10] < str(since)[:10]:
                continue
            fills.append(fill)
        fills.sort(key=lambda f: f.executed_at)
        return fills

    def get_open_orders(self) -> list[dict]:
        self._settle_unanswered()
        if getattr(self, "_orders_cache", None) is None:
            self._orders_cache = self._read_open_orders()
        return self._orders_cache or []

    _ORDERS_TRIES: int = 3
    _ORDERS_RETRY_S: float = 2.0
    _orders_unread: bool = False

    def _read_open_orders(self) -> list[dict] | None:
        """None when the list cannot be read: that is not the same as no open order. After one
        such failure a later look gets one try, so a long outage does not hold up the sales."""
        for attempt in range(1 if self._orders_unread else self._ORDERS_TRIES):
            if attempt:
                time.sleep(self._ORDERS_RETRY_S * attempt)
            try:
                orders = list(self._rb.orders.get_all_open_stock_orders() or [])
                self._orders_unread = False
                return orders
            except Exception as e:
                logger.warning(f"Could not fetch open orders: {e}")
        self._orders_unread = True
        return None

    def _uncounted(self, order: dict) -> str:
        """Names the waiting purchase whose dollar amount cannot be told, and the way out."""
        symbol = order.get("symbol") or self.resolve_instrument_symbol(str(order.get("instrument")))
        return (
            f"the waiting {order.get('type')} order to buy {symbol or 'an unknown name'}, placed "
            f"{str(order.get('created_at') or 'at an unknown time')[:10]}, shows no usable price or "
            "share count. By hand: cancel it in the app, or place it again with shares and a price"
        )

    def clear_orders_cache(self) -> None:
        self._orders_cache = None

    def resolve_instrument_symbol(self, url: str) -> str | None:
        """Resolve an instrument URL to its ticker symbol (cached per adapter).

        Raw order/position payloads carry an `instrument` URL, never a `symbol`
        key — anything matching orders to symbols must go through here."""
        cache = getattr(self, "_instrument_symbol_cache", None)
        if cache is None:
            cache = self._instrument_symbol_cache = {}
        if url in cache:
            return cache[url]
        try:
            inst = self._rb.get_instrument_by_url(url)
            sym = (inst or {}).get("symbol") or None
        except Exception as e:
            logger.warning(f"Could not resolve instrument {url}: {e}")
            sym = None
        cache[url] = sym
        return sym

    # ------------------------------------------------------------------
    # Fund management
    # ------------------------------------------------------------------

    def add_funds(self, target_amount: float) -> dict | None:
        """Initiate an ACH deposit for target_amount from the linked bank account.

        The caller owns the decision (prompt or auto-approve) and the amount; this
        only moves the money. The source is the first linked bank unless
        RB_DEPOSIT_BANK names one by nickname (several linked accounts were found
        on 2026-09-21, and an automated pull must not pick one by list order).
        Returns the broker's transfer record (``state`` is 'pending' on success)
        or None when nothing was requested.
        """
        try:
            accounts = list(self._rb.get_linked_bank_accounts() or [])
            wanted = (os.getenv("RB_DEPOSIT_BANK") or "").strip().lower()
            if wanted:
                accounts = [
                    a
                    for a in accounts
                    if str(a.get("bank_account_nickname", "")).strip().lower() == wanted
                ]
                if not accounts:
                    logger.error(
                        f"RB_DEPOSIT_BANK={wanted!r} matches no linked bank account — cannot deposit"
                    )
                    return None
            bank = accounts[0] if accounts else {}
            ach = bank.get("url")
            if not ach:
                logger.warning("No linked bank account found — cannot deposit")
                return None
            amount = round(float(target_amount), 2)
            resp = self._rb.deposit_funds_to_robinhood_account(ach, amount) or {}
            state = resp.get("state") if isinstance(resp, dict) else None
            logger.info(
                f"Deposit requested: ${amount:,.2f} from "
                f"{bank.get('bank_account_nickname') or 'linked bank'} — state={state}"
            )
            if not state:
                logger.error(f"Deposit response carried no state: {resp!r}")
                return None
            return resp
        except Exception as e:
            logger.error(f"Deposit failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Dividend data
    # ------------------------------------------------------------------

    def get_dividends(self) -> pd.DataFrame:
        """Fetch dividend history and resolve instrument URLs to symbols."""
        import pandas as pd

        dividends = self._rb.get_dividends() or []
        if not dividends:
            return pd.DataFrame()

        instrument_urls = list({d.get("instrument") for d in dividends if d.get("instrument")})
        url_to_symbol: dict[str, str] = {}
        for url in instrument_urls:
            try:
                inst = self._rb.get_instrument_by_url(url)
                if inst and inst.get("symbol"):
                    url_to_symbol[url] = inst["symbol"]
            except Exception:
                pass

        rows = []
        for d in dividends:
            url = d.get("instrument", "")
            symbol = url_to_symbol.get(url, "")
            amount = float(d.get("amount") or 0)
            rows.append(
                {
                    "symbol": symbol,
                    "record_date": d.get("record_date", ""),
                    "paid_at": d.get("paid_at", ""),
                    "state": d.get("state", ""),
                    "amount": amount,
                }
            )

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Holdings enrichment
    # ------------------------------------------------------------------

    def enrich_holdings_created_at(self, holdings: dict) -> None:
        """Add 'created_at' (position open date) to each holdings entry in-place.

        Two-phase lookup:
          Phase 1 — get_open_stock_positions(): fast, but Robinhood returns null
                     created_at for old / migrated positions.
          Phase 2 — get_all_stock_orders(): finds the earliest filled buy order
                     per symbol for anything Phase 1 missed.
        """
        if not holdings:
            return

        url_to_symbol: dict[str, str] = {}
        try:
            instruments = self._rb.get_instruments_by_symbols(list(holdings.keys())) or []
            for inst in instruments:
                if inst and inst.get("url") and inst.get("symbol"):
                    url_to_symbol[inst["url"]] = inst["symbol"]
            if not url_to_symbol:
                logger.warning("enrich_holdings_created_at: instrument resolution returned no data")
        except Exception as exc:
            logger.warning(f"Instrument URL resolution failed: {exc}")

        if url_to_symbol:
            try:
                positions = self._rb.get_open_stock_positions() or []
                phase1 = 0
                for pos in positions:
                    inst_url = pos.get("instrument")
                    created_at = pos.get("created_at")
                    if not inst_url or not created_at:
                        continue
                    symbol = url_to_symbol.get(inst_url)
                    if symbol and symbol in holdings:
                        holdings[symbol]["created_at"] = created_at
                        phase1 += 1
                logger.info(
                    f"Phase 1 (positions): enriched {phase1}/{len(holdings)} holdings with open date"
                )
            except Exception as exc:
                logger.warning(f"Phase 1 (positions) enrichment failed: {exc}")

        missing: set[str] = {s for s in holdings if not holdings[s].get("created_at")}
        if not missing:
            return

        logger.info(
            f"Phase 2 (order history): resolving open date for "
            f"{len(missing)} symbol(s): {sorted(missing)}"
        )
        try:
            all_orders = self._rb.get_all_stock_orders() or []
            first_buy: dict[str, str] = {}
            for order in all_orders:
                if order.get("side") != "buy" or order.get("state") != "filled":
                    continue
                inst_url = order.get("instrument")
                if not inst_url:
                    continue
                sym = url_to_symbol.get(inst_url)
                if not sym or sym not in missing:
                    continue
                created = order.get("created_at")
                if not created:
                    continue
                if sym not in first_buy or created < first_buy[sym]:
                    first_buy[sym] = created

            phase2 = 0
            for sym, date_str in first_buy.items():
                if sym in holdings:
                    holdings[sym]["created_at"] = date_str
                    phase2 += 1

            if phase2:
                logger.info(
                    f"Phase 2: resolved {phase2}/{len(missing)} open dates from order history"
                )
            still_missing = missing - set(first_buy.keys())
            if still_missing:
                logger.warning(f"Phase 2: no buy orders found for {sorted(still_missing)}")
        except Exception as exc:
            logger.warning(f"Phase 2 (order history) enrichment failed: {exc}")
