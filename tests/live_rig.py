"""An invented Robinhood that answers at HTTP level, for tests of the live path.

The real `RobinhoodBroker`, the real `robin_stocks` and the real `PortfolioManager` / `main` run
against it. No network; conftest.py already keeps every data file in a temporary folder. Use the
`robinhood` fixture, or `rig_session()` outside pytest.
"""

from __future__ import annotations

import contextlib
import io
import json
import types
import uuid
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest
import requests

API = "https://api.robinhood.com"


class FakeRobinhood(requests.adapters.BaseAdapter):
    """Cash, positions, prices and orders of one invented account.

    `fail` is a list of [predicate(method, url, form), what]. Each entry is used once. `what` is an
    HTTP status, "lost" (the request is carried out, the answer never arrives) or "never_arrived"
    (the same time-out for the caller, but nothing is carried out)."""

    def __init__(self, cash, positions, prices):
        super().__init__()
        self.cash, self.prices = float(cash), dict(prices)
        self.pos = {s: [float(q), float(avg)] for s, (q, avg) in positions.items()}
        self.orders: list[dict] = []
        self.transfers: list[float] = []
        self.requests: list[tuple[str, str]] = []
        self.fail: list = []
        self.fill = True
        self.now = pd.Timestamp("2026-06-01T15:00:00Z")

    def equity(self):
        return self.cash + sum(q * self.prices[s] for s, (q, _) in self.pos.items())

    def log(self, *skip):
        """(side, symbol, dollars) of every order the broker accepted."""
        return [
            (o["side"], o["symbol"], round(o["dollars"], 2))
            for o in self.orders if o["symbol"] not in skip
        ]

    # ── transport ────────────────────────────────────────────────────────────
    def close(self):
        pass

    def send(self, request, **kwargs):
        body = request.body.decode() if isinstance(request.body, bytes) else (request.body or "")
        form = {k: v[0] for k, v in parse_qs(body).items()}
        self.requests.append((request.method, request.url))
        for i, (matches, what) in enumerate(self.fail):
            if matches(request.method, request.url, form):
                del self.fail[i]
                if what in ("lost", "never_arrived"):
                    if what == "lost":
                        self.route(request.method, request.url, form)
                    raise requests.exceptions.ReadTimeout("invented: no answer")
                return self._answer(request, {"detail": "invented"}, int(what))
        data = self.route(request.method, request.url, form)
        return self._answer(request, data, 200 if data is not None else 404)

    @staticmethod
    def _answer(request, data, status):
        answer = requests.Response()
        answer.status_code, answer.url, answer.request = status, request.url, request
        answer.raw, answer.reason = io.BytesIO(json.dumps(data).encode()), "invented"
        return answer

    # ── the account ──────────────────────────────────────────────────────────
    def _order(self, form):
        symbol, side, shares = form["symbol"], form["side"], float(form["quantity"])
        price, held = self.prices[symbol], self.pos.get(symbol, [0.0, 0.0])[0]
        if shares <= 0:
            return {"detail": "bad quantity"}
        if side == "buy" and shares * price > self.cash + 0.01:
            return {"detail": "You can only purchase fewer shares"}
        if side == "sell" and shares > held + 1e-9:
            return {"detail": "Not enough shares to sell."}
        self.now += pd.Timedelta(seconds=5)
        order = {
            "id": str(uuid.uuid4()), "ref_id": form.get("ref_id"), "symbol": symbol,
            "instrument": f"{API}/instruments/{symbol}/", "side": side, "quantity": str(shares),
            "price": str(price), "type": "market" if side == "sell" else "limit",
            "state": "filled" if self.fill else "confirmed", "cancel": None if self.fill else "x",
            "cumulative_quantity": str(shares) if self.fill else "0", "average_price": str(price),
            "created_at": self.now.isoformat().replace("+00:00", "Z"), "dollars": shares * price,
        }
        self.orders.append(order)
        if self.fill:
            if side == "buy":
                lot = self.pos.setdefault(symbol, [0.0, price])
                lot[1] = (lot[0] * lot[1] + shares * price) / (lot[0] + shares)
                lot[0] += shares
                self.cash -= shares * price
            else:
                self.pos[symbol][0] -= shares
                self.cash += shares * price
                if self.pos[symbol][0] < 1e-9:
                    del self.pos[symbol]
        return {**order, "state": "confirmed"}

    def route(self, method, url, form):
        parsed = urlparse(url)
        path, query = parsed.path, {k: v[0] for k, v in parse_qs(parsed.query).items()}

        def rows(items):
            return {"results": items, "next": None}

        def instrument(symbol):
            return {
                "id": symbol, "url": f"{API}/instruments/{symbol}/", "symbol": symbol,
                "type": "stock", "simple_name": symbol, "name": symbol,
            }

        if method == "POST" and path == "/orders/":
            return self._order(form)
        if method == "POST" and path == "/ach/transfers/":
            self.transfers.append(float(form["amount"]))
            self.cash += float(form["amount"])
            return {"id": "t", "state": "pending", "amount": form["amount"]}
        if path == "/orders/":
            return rows(self.orders[::-1])  # newest first, like the real one
        if path.startswith("/orders/"):
            return next((o for o in self.orders if o["id"] in path), None)
        if path.startswith("/accounts/"):
            cash = str(self.cash)
            return rows([{"url": f"{API}/accounts/X/", "portfolio_cash": cash, "cash": cash,
                          "uncleared_deposits": "0"}])
        if path.startswith("/portfolios/"):
            return rows([{"equity": str(self.equity()), "extended_hours_equity": None}])
        if path == "/dividends/":
            return rows([])
        if path == "/ach/relationships/":
            return rows([{"url": f"{API}/ach/relationships/b/", "bank_account_nickname": "x"}])
        if path == "/positions/":
            return rows([
                {"instrument": f"{API}/instruments/{s}/", "quantity": str(q),
                 "average_buy_price": str(avg), "intraday_average_buy_price": "0",
                 "created_at": "2026-01-05T15:00:00Z"}
                for s, (q, avg) in self.pos.items()
            ])
        if path == "/instruments/":
            return rows([instrument(query["symbol"])])
        if path.startswith("/instruments/"):
            return instrument(path.split("/")[2])
        if path == "/quotes/":
            return rows([
                {"symbol": s, "ask_price": str(self.prices[s]), "bid_price": str(self.prices[s]),
                 "last_trade_price": str(self.prices[s]), "last_extended_hours_trade_price": None}
                for s in query["symbols"].split(",")
            ])
        if path == "/fundamentals/":
            return rows([{"pe_ratio": "10"} for _ in query["symbols"].split(",")])
        raise AssertionError((method, url))


class Rig:
    """What a test needs: an account, a scored table, and one run."""

    def __init__(self, patch, tmp_path):
        import dotenv

        patch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)  # main.py reads .env on import
        import main
        import portfolio.manager as manager
        from execution.robinhood import RobinhoodBroker

        self.main, self.mgr, self.patch, self.tmp = main, manager, patch, tmp_path
        self.etfs = list(manager.ETFS)
        self.fake: FakeRobinhood | None = None
        self.broker = RobinhoodBroker()
        patch.setattr(main, "_broker", self.broker)
        patch.setattr(main, "_DEPOSIT_MARKER", str(tmp_path / "deposit.json"))
        patch.setattr(main, "_DIVIDEND_HISTORY_CSV", str(tmp_path / "dividends.csv"))
        patch.setattr(main, "_maybe_fill_outcomes", lambda: None)
        patch.setattr(main, "update_industry_valuations", lambda **k: None)
        patch.setattr(main, "USE_SENTIMENT_ANALYSIS", False)
        import yfinance

        def no_vendor(*args, **kwargs):
            raise OSError("the rig has no data vendor")

        patch.setattr(yfinance, "Ticker", no_vendor)
        patch.setattr(yfinance, "download", no_vendor)
        self.regime("bullish")
        clock = [1000.0]  # a pause takes no time in a test, but the deadlines must still pass

        def sleep(seconds=0.0):
            clock[0] += seconds

        import execution.robinhood as adapter

        for module in (adapter, manager, main):
            fake_time = types.SimpleNamespace(
                sleep=sleep, monotonic=lambda: clock[0], time=lambda: clock[0]
            )
            patch.setattr(module, "time", fake_time)

    def regime(self, label):
        self.patch.setattr(self.mgr, "get_current_regime", lambda *a, **k: label)
        self.patch.setattr(self.main, "get_current_regime", lambda *a, **k: label)
        self.label = label

    def etf_book(self, total=12240.0):
        """Positions and prices of an ETF core worth `total`, every fund priced at 100."""
        shares = total / len(self.etfs) / 100
        return {e: [shares, 90.0] for e in self.etfs}, dict.fromkeys(self.etfs, 100.0)

    def usual_book(self):
        """The ETF core at its target of 90%, and eight quiet stocks."""
        positions, prices = self.etf_book()
        positions |= {f"H{i}": [1.7, 90.0] for i in range(8)}
        return positions, prices | {f"H{i}": 100.0 for i in range(8)}

    def account(self, cash, positions, prices) -> FakeRobinhood:
        import robin_stocks.robinhood as rb
        from robin_stocks.robinhood import helper

        self.fake = FakeRobinhood(cash, positions, prices)
        helper.SESSION.adapters.clear()
        helper.SESSION.mount("https://", self.fake)
        for name in ("get_name_by_symbol", "get_instrument_by_url"):
            getattr(getattr(rb.stocks, name), "cache_clear", lambda: None)()
        self.broker._orders_cache = None
        return self.fake

    def scores(self, rows) -> pd.DataFrame:
        """{symbol: {column: value}} → scored table, also saved as today's agg_data."""
        from data.cache import store_data_as_csv

        base = {
            "value_metric": 0.9, "volume": 5e6, "dollar_vol_21d": 5e7, "sector": "Retail Trade",
            "industry": "X", "quality_score": 0.5, "momentum_score": 0.5, "value_score": 0.3,
            "income_score": 0.1, "instrument_type": "stock", "yield_trap_flag": False,
        }
        table = pd.DataFrame([{**base, "symbol": s, **row} for s, row in rows.items()])
        store_data_as_csv("agg_data", "", table)
        return table

    def manager(self, answers=None):
        """A PortfolioManager; `answers(question)` switches the manual mode on."""
        if answers is not None:
            self.patch.setattr(self.mgr, "_progress_read_input", answers)
        return self.mgr.PortfolioManager(
            self.broker, self.main._risk, self.main._harvest,
            auto_approve=answers is None, use_sentiment=False,
        )

    def rebalance(self, table, answers=None):
        manager = self.manager(answers)
        manager.rebalance(table, self.label)
        return manager


@contextlib.contextmanager
def rig_session(tmp_path):
    from robin_stocks.robinhood import helper

    patch = pytest.MonkeyPatch()
    adapters, output, logged_in = helper.SESSION.adapters.copy(), helper.get_output(), helper.LOGGED_IN
    try:
        helper.set_login_state(True)
        helper.set_output(io.StringIO())
        yield Rig(patch, tmp_path)
    finally:
        patch.undo()
        helper.SESSION.adapters.clear()
        helper.SESSION.adapters.update(adapters)
        helper.set_output(output)
        helper.set_login_state(logged_in)


@pytest.fixture
def robinhood(tmp_path):
    with rig_session(tmp_path) as rig:
        yield rig
