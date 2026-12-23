"""Sentiment-guard input/output quality (2026-12-23 audit).

Every fixture below is copied from the real files the audit read (news_*.csv, agg_data_*.csv,
the decision ledger and investment_bot.log) — the "before" each test names is what the live
prompt or parser did with that exact input. Nothing here touches the network or data/.
"""

from __future__ import annotations

import asyncio
import math
from datetime import date
from types import SimpleNamespace

import pytest

from data import sentiment as S
from data import social_sentiment as ss
from util import CONFIDENCE_THRESHOLD, SELL_SENTIMENT_OVERRIDE_CONFIDENCE


@pytest.fixture(autouse=True)
def _no_forward_signals(monkeypatch):
    # _forward_signals_text reads the FMP cache with allow_fetch=True; keep tests offline.
    monkeypatch.setattr(S, "_forward_signals_text", lambda symbol: "no forward signals available")


def _batch(*symbols):
    return [{"symbol": s, "fundamental_metrics": {}, "news_sentiment": {}} for s in symbols]


def _reply(*rows, sep="---\n"):
    return sep.join(
        f"STOCK: {s}\nACTION: {a}\nSENTIMENT: {m}\nCONFIDENCE: {c}%\nREASONING: {s} reasons\n"
        for s, a, m, c in rows
    )


# ---------------------------------------------------------------------------
# INPUT — fundamentals block
# ---------------------------------------------------------------------------

# agg_data_2026_05_28 row for VZ as METRIC_KEYS delivered it: the ratings fetch had failed,
# so buy_to_sell_ratio was NaN. Logged verdict that day: HOLD 60 — "uncertain analyst
# sentiment (nan buy/sell ratio)". 352 of 482 ledgered candidates were shown "=nan".
_VZ = {
    "pe_ratio": 10.2,
    "pb_ratio": 1.9,
    "dividend_yield": 0.0612,
    "volume": 18_500_000.0,
    "buy_to_sell_ratio": float("nan"),
    "yield_trap_flag": float("nan"),
    "sector": float("nan"),
    "return_1m": None,
}


def test_missing_fundamentals_never_print_as_nan_or_none():
    block = S._valuation_block("VZ", _VZ, "No news articles found")
    low = block.lower()
    assert "nan" not in low and "none" not in low
    assert "Buy/Sell Ratio=N/A" in block
    assert "YIELD_TRAP_FLAG=N/A" in block
    assert "Sector=N/A" in block
    assert "1M Return=N/A" in block


def test_sell_path_all_none_fundamentals_render_as_na():
    """sell_cycle builds soft-sell rows with every metric None when the symbol is missing
    from agg_data; the block used to read 'PE=None  PB=None ...'."""
    block = S._valuation_block("XYZ", dict.fromkeys(_VZ), "No news articles found")
    assert "None" not in block and "nan" not in block.lower()
    assert "PE=N/A  PB=N/A" in block


def test_fractions_print_with_their_unit_and_floats_are_rounded():
    # GFI, agg_data_2026_12_17_13_34: 'Dividend Yield=0.04666614', '1M Return=0.0821',
    # '52W Position=0.1631182443498199', 'PE_COMP=3.846739311422672'.
    block = S._valuation_block(
        "GFI",
        {
            "dividend_yield": 0.04666614,
            "return_1m": 0.0821,
            "position_52w": 0.1631182443498199,
            "pe_comp": 3.846739311422672,
            "volume": 3665744.788193,
            "yield_trap_flag": False,
        },
        "",
    )
    assert "Dividend Yield=4.67%" in block
    assert "1M Return=+8.2%" in block
    assert "52W Position=0.16" in block  # stays on the 0-1 scale the scoring guide uses
    assert "PE_COMP=3.85" in block
    assert "Volume=3,665,745" in block
    assert "YIELD_TRAP_FLAG=False" in block


def test_yield_trap_flag_string_false_is_not_truthy():
    assert S._fmt_flag("False") == "False"
    assert S._fmt_flag("True") == "True"
    assert S._fmt_flag(True) == "True"


def test_missing_detector_covers_every_shape_a_frame_hands_back():
    pd = pytest.importorskip("pandas")
    for v in (None, float("nan"), pd.NA, pd.NaT, "", "nan", "None", "N/A"):
        assert S._is_missing(v), v
    for v in (0, 0.0, False, "0", "Finance"):
        assert not S._is_missing(v), v
    assert S._fmt_num(float("inf")) == "N/A"


# ---------------------------------------------------------------------------
# INPUT — news selection and labelling
# ---------------------------------------------------------------------------

# news_2026_09_23_12_32.csv, symbol B (Barrick). Shown to the model that day, in this order,
# with no "today" in the prompt; the ledger records BUY 74.
_B_NEWS = [
    {
        "title": "How to invest in gold in 7 steps",
        "publisher": "Yahoo Personal Finance",
        "link": "https://finance.yahoo.com/personal-finance/how-to-invest-in-gold.html",
        "summary": "Learn how to invest in gold by considering gold's strengths.",
        "pub_date": "2024-11-20T18:16:32Z",
        "formatted_date": "11-20-2024",
        "related_symbols": [],
    },
    {
        "title": "Can Newmont's Record Free Cash Flow Momentum Carry Into Q3?",
        "publisher": "Zacks",
        "link": "https://finance.yahoo.com/a.html",
        "summary": "NEM's record free cash flow is fueling investment.",
        "pub_date": "2026-09-23T12:05:00Z",
        "formatted_date": "09-23-2026",
        "related_symbols": [],
    },
    {
        "title": "Can Agnico Eagle Sustain Its Shareholder-Friendly Capital Strategy?",
        "publisher": "Zacks",
        "link": "https://finance.yahoo.com/b.html",
        "summary": "AEM is using strong cash flow to raise dividends.",
        "pub_date": "2026-09-23T12:03:00Z",
        "formatted_date": "09-23-2026",
        "related_symbols": [],
    },
]
_B_AS_OF = date(2026, 9, 23)


def test_year_old_evergreen_piece_is_not_shown_as_news():
    out = S._format_news({"B": _B_NEWS}, "B", as_of=_B_AS_OF)
    assert "How to invest in gold" not in out
    assert "Newmont" in out and "Agnico" in out


def test_only_stale_items_says_so_instead_of_no_news():
    out = S._format_news({"B": _B_NEWS[:1]}, "B", as_of=_B_AS_OF)
    assert out == f"No recent news (1 item(s) older than {S.NEWS_MAX_AGE_DAYS} days omitted)"
    assert S._format_news({}, "B", as_of=_B_AS_OF) == "No news articles found"
    assert S._format_news({"B": []}, "B", as_of=_B_AS_OF) == "No news articles found"


def test_age_is_stated_and_stale_items_are_labelled():
    # SFD, news_2026_07_29: the three items shown were 23, 43 and 65 days old (BUY 78).
    news = [
        {"title": "Devon Energy and Smithfield Foods Hit the Casualty List", "publisher": "GuruFocus.com",
         "pub_date": "2026-07-06T12:43:27Z", "summary": "These stocks were beaten up."},
        {"title": "Top Three Dividend Stocks To Consider", "publisher": "Simply Wall St.",
         "pub_date": "2026-05-25T11:31:44Z", "summary": "The market climbed 1.1%."},
    ]
    out = S._format_news({"SFD": news}, "SFD", as_of=date(2026, 7, 29))
    assert "Date: 2026-07-06 (23d ago)" in out
    assert "Date: 2026-05-25 (65d ago — STALE)" in out
    assert 23 <= S.NEWS_STALE_DAYS < 65 <= S.NEWS_MAX_AGE_DAYS


def test_newest_first_and_duplicates_collapse():
    news = [
        {"title": "Old item", "publisher": "P", "pub_date": "2026-12-10T00:00:00Z"},
        {"title": "Fresh item", "publisher": "P", "pub_date": "2026-12-16T00:00:00Z"},
        {"title": "FRESH ITEM!", "publisher": "Q", "pub_date": "2026-12-15T00:00:00Z"},  # syndicated copy
        {"title": "No date item", "publisher": "P"},
    ]
    out = S._format_news({"X": news}, "X", as_of=date(2026, 12, 17))
    titles = [ln[2:] for ln in out.split("\n") if ln.startswith("• ")]
    assert titles == ["Fresh item", "Old item", "No date item"]
    assert "date unknown" in out


def test_yfinance_mm_dd_yyyy_date_is_parsed():
    a = {"title": "T", "publisher": "P", "formatted_date": "12-16-2026"}
    assert "Date: 2026-12-16 (1d ago)" in S._format_news({"X": [a]}, "X", as_of=date(2026, 12, 17))


# news_2026_12_17_13_34.csv, symbol GFI — the two "articles" a real BUY candidate was shown.
_GFI_NEWS = [
    {
        "title": "These 3 ETFs Can Generate 15%+ Returns, Says the AI Analyst",
        "publisher": "TipRanks",
        "link": "https://www.tipranks.com/news/article/these-3-etfs?utm_source=robinhood.com&utm_medium=referral",
        "summary": "",
        "pub_date": "2026-12-17T01:10:10Z",
        "related_symbols": [],
    },
    {
        "title": (
            "Shares of precious metals-related companies are trading lower as rising oil prices "
            "buoy dollar strength. Investors may worry the Fed will keep rates hawkish."
        ),
        "publisher": "Benzinga",
        "link": "https://www.benzinga.com/quote/NFGC",
        "summary": "",
        "pub_date": "2026-12-14T17:44:13Z",
        "related_symbols": [],
    },
]


def test_roundup_pieces_are_labelled_not_presented_as_company_news():
    out = S._format_news({"GFI": _GFI_NEWS}, "GFI", as_of=date(2026, 12, 17))
    assert out.count("Scope: multi-ticker / sector piece — not specifically about GFI") == 2
    specific = {"title": "Smith & Nephew upgraded to Buy from Hold at Deutsche Bank", "publisher": "TipRanks",
                "pub_date": "2026-12-15T10:25:37Z"}
    assert "Scope:" not in S._format_news({"SNN": [specific]}, "SNN", as_of=date(2026, 12, 17))


@pytest.mark.parametrize(
    ("title", "roundup"),
    [  # all from news_2026_12_17_13_34.csv
        ("12 Health Care Stocks Moving In Wednesday's After-Market Session", True),
        ("Want $1,835 in Passive Income? Invest Just $6,000 Into These 4 Dividend Stocks.", True),
        ("Shares of U.S.-listed Korean banking companies are trading lower after the KOSPI fell 2.36%", True),
        ("Perfect Stock Portfolio: December 2026 Edition", True),
        # company events that merely contain a number and the word stock/shares
        ("Cleveland-Cliffs CEO Celso Goncalves Purchases 50,000 Shares At $10.22 Each", False),
        ("Haleon Announces Purchase of 9,049,806 Shares Under Buyback Programme", False),
        ("Cenntro Electric Group Completes 1-for-25 Reverse Stock Split", False),
        ("Kforce Adopts Rule 10b5-1 Plan for Stock Repurchases", False),
        ("Closing Bell Movers: Oracle rises after upbeat Q2 report", False),
        ("Agilent price target raised to $205 from $195 at Barclays", False),
    ],
)
def test_roundup_detector_on_real_headlines(title, roundup):
    assert S._is_roundup({"title": title, "related_symbols": []}, "XYZ") is roundup


def test_item_tagged_with_many_other_tickers_is_a_roundup():
    a = {"title": "Dry Bulk Shipping Leaders See Strong 2027", "publisher": "Benzinga",
         "pub_date": "2026-12-15T17:47:15Z",
         "related_symbols": ["EDRY", "EHLD", "ESEA", "SB", "SHIP", "USEA"]}
    assert "Scope:" in S._format_news({"SBLK": [a]}, "SBLK", as_of=date(2026, 12, 17))


def test_headline_is_not_cut_mid_word_and_empty_summary_line_is_gone():
    out = S._format_news({"GFI": _GFI_NEWS}, "GFI", as_of=date(2026, 12, 17))
    # before: title[:100] → '...as rising oil prices buoy dollar stren' and a bare 'Summary: ' line
    assert "buoy dollar strength." in out
    assert "Summary:" not in out
    assert "utm_source" not in out and "https://www.tipranks.com/news/article/these-3-etfs" in out
    long_title = {"title": "word " * 80, "publisher": "P", "pub_date": "2026-12-16T00:00:00Z"}
    line = S._format_news({"X": [long_title]}, "X", as_of=date(2026, 12, 17)).split("\n")[0]
    assert line.endswith("…") and len(line) <= S.NEWS_TITLE_CHARS + 3


def test_social_item_fills_a_slot_only_when_news_leaves_one():
    news = [{"title": f"News {i}", "publisher": "P", "pub_date": f"2026-12-1{i}T00:00:00Z"} for i in range(3)]
    social = {"title": "MU to the moon", "publisher": "reddit_wsb", "api_source": "reddit_wsb",
              "pub_date": "2026-12-17T00:00:00Z", "summary": "calls", "engagement": {"score": 9, "num_comments": 1}}
    full = S._format_news({"MU": [*news, social]}, "MU", as_of=date(2026, 12, 17))
    assert "reddit_wsb" not in full  # fresher than every article, still ranked after news
    part = S._format_news({"MU": [*news[:2], social]}, "MU", as_of=date(2026, 12, 17))
    assert "Source: reddit_wsb" in part and "Engagement: 9 upvotes, 1 comments" in part


def test_x_item_text_is_shown_once():
    text = "MU guidance raise is the whole story here, memory pricing still climbing into next quarter " * 2
    item = ss.normalize_social_items(x_posts=[{"id": "1", "text": text, "created_at": "2026-12-16T10:00:00Z"}])[0]
    out = S._format_news({"MU": [item]}, "MU", as_of=date(2026, 12, 17))
    assert out.count("memory pricing still climbing") <= 2  # one copy of the (repeated) tweet
    assert "Summary:" not in out


def test_user_prompt_states_today_and_system_prompt_stays_static():
    batch = _batch("GFI")
    sys_a, user_a = S._build_batch_prompt(batch, "buy", "neutral", as_of=date(2026, 12, 17))
    sys_b, user_b = S._build_batch_prompt(batch, "buy", "neutral", as_of=date(2026, 12, 18))
    assert user_a.startswith("Today's date: 2026-12-17.")
    assert sys_a == sys_b and user_a != user_b
    assert "2026" not in sys_a


def test_forward_signals_survive_nan_inputs(monkeypatch):
    """A NaN estimate printed '(+nan% surprise)'; a NaN analyst count raised inside int()
    and blanked BOTH signals as 'forward signals unavailable'."""
    pd = pytest.importorskip("pandas")
    from data import fmp_client as fmp

    monkeypatch.undo()  # this test exercises the real _forward_signals_text
    frames = {
        "earnings": pd.DataFrame([{"date": "2026-11-05", "epsActual": 1.2, "epsEstimated": float("nan")}]),
        "grades-consensus": pd.DataFrame([{"strongBuy": 2, "buy": float("nan"), "hold": 3, "sell": 0, "strongSell": 0}]),
    }
    monkeypatch.setattr(fmp, "statement", lambda symbol, kind, **kw: frames[kind])
    text = S._forward_signals_text("ANY")
    assert "nan" not in text.lower()
    assert "last earnings 2026-11-05: EPS 1.2 (no estimate)" in text
    assert "analyst consensus: 2 buy / 3 hold / 0 sell" in text


# ---------------------------------------------------------------------------
# OUTPUT — parsing
# ---------------------------------------------------------------------------


def test_well_formed_reply_parses_to_the_same_dict_shape_the_manager_reads():
    out = S._parse_batch_response(_reply(("GFI", "BUY", "bullish", 72), ("EMBC", "HOLD", "neutral", 55)), _batch("GFI", "EMBC"))
    assert out["GFI"] == {"action": "BUY", "sentiment": "bullish", "confidence": 72.0, "reasoning": "GFI reasons"}
    assert out["EMBC"]["action"] == "HOLD" and out["EMBC"]["confidence"] == 55.0
    assert not any(S.is_api_error_sentinel(r) for r in out.values())


def test_missing_separators_no_longer_hand_the_first_symbol_the_last_verdict():
    """Without '---' the whole reply was one block: the first STOCK matched and every later
    ACTION/CONFIDENCE line overwrote it — GFI was given EMBC's SELL, EMBC was 'missing'."""
    raw = _reply(("GFI", "BUY", "bullish", 78), ("EMBC", "SELL", "bearish", 80), sep="\n")
    out = S._parse_batch_response(raw, _batch("GFI", "EMBC"))
    assert (out["GFI"]["action"], out["GFI"]["confidence"]) == ("BUY", 78.0)
    assert (out["EMBC"]["action"], out["EMBC"]["confidence"]) == ("SELL", 80.0)


def test_verdicts_are_keyed_by_symbol_not_position():
    raw = _reply(("EMBC", "HOLD", "neutral", 50), ("JCAP", "SELL", "bearish", 70), ("GFI", "BUY", "bullish", 80))
    out = S._parse_batch_response(raw, _batch("GFI", "EMBC", "JCAP"))
    assert [out[s]["action"] for s in ("GFI", "EMBC", "JCAP")] == ["BUY", "HOLD", "SELL"]


def test_markdown_decorated_reply_parses():
    raw = (
        "Here is my analysis.\n\n"
        "### **STOCK:** `BRK.B`\n**ACTION:** BUY\n**Sentiment:** Bullish\n- Confidence: 71 %\n"
        "**REASONING:** cheap and steady\n\n---\n\n"
        "STOCK: $GFI\nACTION: hold (for now)\nSENTIMENT: neutral\nCONFIDENCE: 58/100\nREASONING: mixed\n"
    )
    out = S._parse_batch_response(raw, _batch("BRK.B", "GFI"))
    assert out["BRK.B"] == {"action": "BUY", "sentiment": "bullish", "confidence": 71.0, "reasoning": "cheap and steady"}
    assert (out["GFI"]["action"], out["GFI"]["confidence"]) == ("HOLD", 58.0)


def test_symbol_missing_from_reply_is_a_sentinel_not_a_real_hold():
    out = S._parse_batch_response(_reply(("GFI", "BUY", "bullish", 72)), _batch("GFI", "EMBC"))
    assert not S.is_api_error_sentinel(out["GFI"])
    assert S.is_api_error_sentinel(out["EMBC"]) and out["EMBC"]["parse_error"] is True
    # still fail-closed for the symbol itself: a buy is declined, a soft sell is not vetoed
    assert out["EMBC"]["action"] == "HOLD"
    assert out["EMBC"]["confidence"] < CONFIDENCE_THRESHOLD
    assert out["EMBC"]["confidence"] < SELL_SENTIMENT_OVERRIDE_CONFIDENCE
    assert out["EMBC"]["sentiment"] != "bullish"


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "I'm sorry, I can't provide investment advice.",
        '{"GFI": {"action": "BUY", "confidence": 80}}',
        "STOCK: <SYMBOL>\nACTION: <BUY|HOLD|SELL>\nSENTIMENT: <bullish|neutral|bearish>\nCONFIDENCE: <0-100>%\n",
    ],
)
def test_unreadable_reply_is_all_sentinels_so_the_fail_closed_rule_fires(raw):
    """Before: every symbol came back as a real-looking HOLD/neutral/0.0, so the manager's
    all-sentinel check did NOT fire and the run was booked as 'Claude rejected everything'
    (leftover active-sleeve cash swept to ETFs instead of being held for a retry)."""
    out = S._parse_batch_response(raw, _batch("GFI", "EMBC", "JCAP"))
    assert set(out) == {"GFI", "EMBC", "JCAP"}
    assert all(S.is_api_error_sentinel(r) for r in out.values())


def test_block_without_a_valid_action_or_confidence_is_a_sentinel():
    raw = (
        "STOCK: GFI\nACTION: STRONG BUY\nSENTIMENT: bullish\nCONFIDENCE: 90%\nREASONING: a\n---\n"
        "STOCK: EMBC\nACTION: BUY\nSENTIMENT: bullish\nCONFIDENCE: high\nREASONING: b\n---\n"
        "STOCK: JCAP\nACTION: BUY\nSENTIMENT: bullish\nREASONING: c\n"
    )
    out = S._parse_batch_response(raw, _batch("GFI", "EMBC", "JCAP"))
    assert all(S.is_api_error_sentinel(r) for r in out.values())
    assert S.is_api_error_sentinel(S._parse_response("no fields at all"))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("72%", 72.0), ("72", 72.0), ("72.5 %", 72.5), ("72/100", 72.0), ("0.72", 72.0),
        ("0%", 0.0), ("100%", 100.0), ("1", 1.0), ("0.5%", 0.5),
        ("150%", None), ("-5", None), ("nan", None), ("high", None), ("<0-100>%", None), ("", None),
    ],
)
def test_confidence_is_validated_on_the_0_100_scale(text, expected):
    got = S._parse_confidence(text)
    assert got == expected
    if got is not None:
        assert math.isfinite(got) and 0.0 <= got <= 100.0


def test_fractional_confidence_is_not_a_silent_rejection():
    """'CONFIDENCE: 0.9' used to compare as 0.9 < threshold and decline a 90% BUY."""
    out = S._parse_batch_response("STOCK: GFI\nACTION: BUY\nSENTIMENT: bullish\nCONFIDENCE: 0.9\n", _batch("GFI"))
    assert out["GFI"]["confidence"] >= CONFIDENCE_THRESHOLD


def test_first_valid_field_wins_inside_a_block():
    raw = "STOCK: GFI\nACTION: BUY\nSENTIMENT: bullish\nCONFIDENCE: 80%\nREASONING: ok\nACTION: SELL\nCONFIDENCE: 10%\n"
    out = S._parse_batch_response(raw, _batch("GFI"))
    assert (out["GFI"]["action"], out["GFI"]["confidence"]) == ("BUY", 80.0)


def test_conflicting_duplicate_blocks_are_a_sentinel_and_agreeing_ones_are_not():
    conflict = _reply(("GFI", "BUY", "bullish", 80), ("GFI", "SELL", "bearish", 70))
    assert S.is_api_error_sentinel(S._parse_batch_response(conflict, _batch("GFI"))["GFI"])
    agree = _reply(("GFI", "BUY", "bullish", 80), ("GFI", "BUY", "bullish", 75))
    out = S._parse_batch_response(agree, _batch("GFI"))["GFI"]
    assert (out["action"], out["confidence"]) == ("BUY", 80.0)


def test_symbols_not_in_the_batch_are_ignored():
    raw = _reply(("GFI", "BUY", "bullish", 80), ("NVDA", "BUY", "bullish", 99))
    out = S._parse_batch_response(raw, _batch("GFI"))
    assert set(out) == {"GFI"}


def test_lowercase_symbol_and_alias_keys_match():
    raw = "Ticker: gfi\nAction: buy\nSentiment: Bullish\nConfidence: 70%\nReasoning: fine\n"
    assert S._parse_batch_response(raw, _batch("GFI"))["GFI"]["action"] == "BUY"


# ---------------------------------------------------------------------------
# OUTPUT — the call wrapper
# ---------------------------------------------------------------------------


class _FakeMessages:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        text = self.replies.pop(0)
        content = [SimpleNamespace(type="thinking", thinking="")]
        if text is not None:
            content.append(SimpleNamespace(type="text", text=text))
        return SimpleNamespace(content=content, stop_reason="end_turn" if text else "refusal")


def _run(monkeypatch, replies, symbols=("GFI", "EMBC")):
    fake = _FakeMessages(replies)
    monkeypatch.setattr(S, "_async_client", SimpleNamespace(messages=fake))
    out = asyncio.run(S._call_batch_async(_batch(*symbols), "buy", asyncio.Semaphore(1), "neutral"))
    return out, fake.calls


def test_wholly_unreadable_reply_is_asked_once_more(monkeypatch):
    good = _reply(("GFI", "BUY", "bullish", 72), ("EMBC", "HOLD", "neutral", 55))
    out, calls = _run(monkeypatch, [None, good])
    assert calls == 2
    assert out["GFI"]["action"] == "BUY" and not S.is_api_error_sentinel(out["GFI"])


def test_second_unreadable_reply_stands_as_sentinels(monkeypatch):
    out, calls = _run(monkeypatch, ["sorry", "still sorry"])
    assert calls == 2  # bounded: exactly one re-ask
    assert all(S.is_api_error_sentinel(r) and r.get("parse_error") for r in out.values())


def test_partially_readable_reply_is_not_re_asked(monkeypatch):
    out, calls = _run(monkeypatch, [_reply(("GFI", "BUY", "bullish", 72))])
    assert calls == 1
    assert not S.is_api_error_sentinel(out["GFI"]) and S.is_api_error_sentinel(out["EMBC"])


def test_trace_is_off_by_default_and_records_the_exchange_when_enabled(monkeypatch, tmp_path):
    import json

    monkeypatch.delenv("SENTIMENT_TRACE_DIR", raising=False)
    good = _reply(("GFI", "BUY", "bullish", 72), ("EMBC", "HOLD", "neutral", 55))
    _run(monkeypatch, [good])
    assert not (tmp_path / "trace").exists()

    monkeypatch.setenv("SENTIMENT_TRACE_DIR", str(tmp_path / "trace"))
    _run(monkeypatch, [good])
    (path,) = (tmp_path / "trace").iterdir()
    rec = json.loads(path.read_text().splitlines()[0])
    assert rec["symbols"] == ["GFI", "EMBC"] and rec["raw"] == good
    assert rec["user"].startswith("Today's date:") and "financial analyst" in rec["system"]
    assert rec["parsed"]["GFI"]["action"] == "BUY"


# ---------------------------------------------------------------------------
# SOCIAL — which stock a post is filed under
# ---------------------------------------------------------------------------

_UNIVERSE = {"S", "P", "U", "E", "T", "B", "YOU", "ARE", "EDIT", "NOW", "UK", "LIVE", "CAN",
             "SPY", "MU", "NVDA", "WEN", "DRAM", "ZS", "VVX", "DOW", "SPCX"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # real titles/bodies from the stored reddit_wsb / x items
        ('U.S.-Iran deal to end war "now in place": Pakistani PM (Axios)', []),
        ("stop buying options on SPY. You should be using the S&P and its P/E", ["SPY"]),
        ("EDIT: sold half. MU still running", ["MU"]),
        ("30k in $NOW is the time for 23k $ZS to get it's shit together", ["NOW", "ZS"]),
        ("NOW is the time to load MU", ["MU"]),
        ("Wendy's (WEN) 70x CALLS", ["WEN"]),
        ("DRAM/MU (49.5k -> 84k)", ["DRAM", "MU"]),
        ("TRUMP: WILL GIVE MOU OUT SO YOU CAN READ IT IF IRAN DEAL NOT DONE", []),
        ("WARSH PUMP OR DUMP $SPY BEFORE THE CLOSE TODAY FOLKS", ["SPY"]),
        ("long $s and $T into earnings", ["S", "T"]),
        ("i spy with my little eye", []),
    ],
)
def test_social_attribution_drops_words_and_abbreviations_but_keeps_cashtags(text, expected):
    assert ss._tickers_in(text, allowed=_UNIVERSE) == expected


def test_strict_attribution_does_not_change_the_research_mention_tally():
    """extract_ticker_mentions (single-stock research / chatter ranking) is deliberately untouched."""
    c = ss.extract_ticker_mentions(["NOW is the time to load MU"], allowed=_UNIVERSE)
    assert c["NOW"] == 1 and c["MU"] == 1


def test_unrelated_post_is_no_longer_filed_under_a_single_letter_ticker():
    """news_2026_09_23: a V2X/DOW contract post was filed under B (Barrick) and rendered in
    B's buy prompt as its third 'article'."""
    post = {"title": "Sleeper DOW supplier V2X keeps winning US Military Contracts. Another $231 Million today.",
            "selftext": "This is a 2.42 B market cap powerhouse. Ticker VVX.", "permalink": "https://reddit.com/x",
            "score": 0, "num_comments": 0, "created_utc": 1_790_000_000.0}
    by_sym = ss.social_items_by_symbol(ss.normalize_social_items(reddit_posts=[post], allowed=_UNIVERSE))
    assert "B" not in by_sym and "DOW" not in by_sym
    assert "VVX" in by_sym
