"""
data/sentiment.py — Batch async Claude sentiment analysis (buy candidates and
soft-sell hold-checks): get_batch_sentiment_recommendations().
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import random
import re
import time
from datetime import date, datetime, timezone

import anthropic
from dotenv import load_dotenv

load_dotenv()

# These imports follow load_dotenv() intentionally so env vars (ANTHROPIC_API_KEY,
# etc.) are loaded before the imported modules read them at import time.
from core.progress import observe  # noqa: E402
from core.utils import run_async  # noqa: E402

logger = logging.getLogger("investment_bot")

# ---------------------------------------------------------------------------
# Batch config
# ---------------------------------------------------------------------------

BATCH_SIZE = 6
MAX_CONCURRENT = 5
MAX_RETRIES = 5


# Model id is config-driven (app.sentiment_model) with an env override
# (SENTIMENT_MODEL) so the final guard can be pointed at a newer Claude without
# a code change. Falls back to the previous hardcoded default.
def _resolve_model() -> str:
    env = os.getenv("SENTIMENT_MODEL")
    if env:
        return env
    try:
        from util import SENTIMENT_MODEL as _SM

        if _SM:
            return str(_SM)
    except Exception:
        pass
    return "claude-opus-5-6"


_CLAUDE_MODEL = _resolve_model()

# ---------------------------------------------------------------------------
# Regime-aware guard framing
# ---------------------------------------------------------------------------
# The sentiment layer is a FINAL GUARD, not a backtested factor. It cannot be
# validated historically (no point-in-time news corpus), so we keep its logic
# conservative and transparent. The one principled enhancement: tell the analyst
# what market regime we're in, so the guard leans defensive in fear tapes and
# permissive in confirmed bull tapes — mirroring the regime-conditional scoring
# (momentum tilt in bull, caution in defensive) without inventing new dials.

_REGIME_GUIDANCE = {
    "bullish": (
        "MARKET REGIME: BULLISH (SPY above 200DMA, low VIX). Trend is up. "
        "Give momentum and growth names the benefit of the doubt; do not veto a "
        "buy purely for being extended. Only flag clear, specific red flags."
    ),
    "neutral": (
        "MARKET REGIME: NEUTRAL (mixed signals). Balance upside and downside; "
        "weight company-specific evidence over market direction."
    ),
    "defensive": (
        "MARKET REGIME: DEFENSIVE / FEAR (SPY below 200DMA or elevated VIX). "
        "Capital preservation first. Be more skeptical of new buys, weight "
        "downside risks and deteriorating theses more heavily, and require a "
        "clearly bullish, well-supported case before overriding a sell."
    ),
}


def _regime_prefix(regime: str | None) -> str:
    """Return a leading regime-guidance block for the system prompt, or ''."""
    if not regime:
        return ""
    g = _REGIME_GUIDANCE.get(str(regime).lower())
    return (g + "\n\n") if g else ""


# ---------------------------------------------------------------------------
# Client initialisation
# ---------------------------------------------------------------------------


def _make_async_client() -> anthropic.AsyncAnthropic | None:
    if not os.getenv("ANTHROPIC_API_KEY"):
        logger.warning("ANTHROPIC_API_KEY not set — sentiment analysis disabled")
        return None
    return anthropic.AsyncAnthropic()


_async_client = _make_async_client()

# ---------------------------------------------------------------------------
# Shared prompt helpers
# ---------------------------------------------------------------------------

_SCORING_GUIDE = """\
Scoring guide:
- VALUE_SCORE measures PE/PB cheapness relative to sector thresholds; higher is better.
- PE_COMP/PB_COMP > 1 indicates cheaper than sector threshold (positive signal).
- INCOME_SCORE rewards reasonable dividend yield.
- QUALITY_SCORE is a basic quality/liquidity proxy; higher is better.
- MOMENTUM_SCORE measures 52-week price-location and 1-month direction:
    position_52w < 0.15 may indicate a falling-knife risk (-0.4 base).
    position_52w 0.35–0.75 is healthy middle range (+0.3 base).
    position_52w 0.75–0.95 shows strong momentum (+0.5 base).
    position_52w > 0.95 may indicate extension near 52-week highs (+0.2 base).
    1M Return >= +5% with position_52w < 0.40 adds +0.15 (recovering from lows).
    1M Return <= -10% with position_52w < 0.40 adds -0.20 (falling knife warning).
- YIELD_TRAP_FLAG=True → dividend likely caused by price collapse (major warning).
- FINAL_VALUE_METRIC combines value + quality + income + momentum; higher is better.
- Buy/Sell Ratio > 1 supports buying; < 1 is a warning sign."""


# What the model is shown per symbol. Evidence for each rule is in the 2026-12-23 input
# audit (real news/agg files): 100% of Robinhood-sourced summaries were empty, 16.7% of
# titles were cut mid-word at 100 chars, 25% of articles were multi-ticker roundups filed
# under every ticker they mention, dates were printed with no "today" to compare against,
# and yfinance-era scrapes carried year-old evergreen pieces as the lead "news".
MAX_NEWS_ITEMS = 3
NEWS_TITLE_CHARS = 200
NEWS_SUMMARY_CHARS = 200
NEWS_STALE_DAYS = 30  # labelled STALE in the prompt
NEWS_MAX_AGE_DAYS = 90  # older items are not news; omitted (and counted) instead of shown

_SOCIAL_SOURCES = frozenset({"reddit_wsb", "x"})

# Titles that announce a list / sector move rather than a company event.
_ROUNDUP_RE = re.compile(
    # "12 Health Care Stocks Moving", "These 3 ETFs" — a small count of securities. Share
    # COUNTS ("Purchases 50,000 Shares", "Up To 375,000 Shares") are company events, not lists.
    # Plural only: "5-for-1 Stock Split" and "Rule 10b5-1 Plan for Stock Repurchases" are not.
    r"(?<![\d,.$\-])\d{1,3}\s+(?:[\w'’&%+\-]+\s+){0,4}(?:stocks|etfs|companies|names|picks)\b"
    r"|\bstocks?\s+(?:moving|to\s+(?:buy|watch|sell|consider))\b"
    r"|\b(?:top|best)\s+(?:\w+\s+){0,3}(?:stocks?|etfs?|picks)\b"
    r"|^shares\s+of\s+.{0,80}?(?:companies|stocks)\s+are\s+trading\b"
    r"|\bstock\s+portfolio\b",
    re.IGNORECASE,
)
_ROUNDUP_RELATED_MIN = 3  # an item tagged with this many OTHER tickers is a roundup


def _is_missing(v) -> bool:
    """None / NaN / NaT / empty / the strings 'nan', 'none', 'null', 'n/a'."""
    if v is None:
        return True
    if isinstance(v, str):
        return v.strip().lower() in ("", "nan", "none", "null", "n/a", "nat")
    try:
        return bool(v != v)  # NaN / NaT / pd.NA-safe without importing pandas
    except Exception:
        return True


def _as_float(v) -> float | None:
    if _is_missing(v) or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _fmt_num(v, decimals: int = 2) -> str:
    """A number for the prompt, or 'N/A'. Never 'nan' / 'None' / 16-digit floats."""
    f = _as_float(v)
    if f is None:
        return "N/A"
    return f"{f:,.{decimals}f}"


def _fmt_pct(v, signed: bool = False) -> str:
    """A FRACTION (agg_data stores dividend_yield / return_1m as fractions) as a percent."""
    f = _as_float(v)
    if f is None:
        return "N/A"
    return f"{f * 100:+.1f}%" if signed else f"{f * 100:.2f}%"


def _fmt_flag(v) -> str:
    """True / False / N/A. A CSV round-trip can hand back the STRING 'False', which is truthy."""
    if _is_missing(v):
        return "N/A"
    if isinstance(v, str):
        return str(v.strip().lower() in ("true", "1", "yes"))
    return str(bool(v))


def _fmt_text(v) -> str:
    return "N/A" if _is_missing(v) else str(v).strip()


def _parse_article_dt(a: dict) -> datetime | None:
    """Publication time (UTC) from pub_date / formatted_date; None when unparseable.
    Scrapes on disk carry ISO-8601 ('2026-12-16T12:46:06Z', with or without fractional
    seconds) and, from the yfinance path, 'MM-DD-YYYY' in formatted_date."""
    for key in ("pub_date", "formatted_date"):
        raw = a.get(key)
        if _is_missing(raw):
            continue
        txt = str(raw).strip()
        try:
            dt = datetime.fromisoformat(txt.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
        for fmt in ("%m-%d-%Y", "%Y-%m-%d"):
            try:
                return datetime.strptime(txt[:10], fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return None


def _norm_title(t: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", (t or "").lower()).split())


def _clean_link(link: str) -> str:
    """Drop tracking query strings — they are a third of each article's tokens and say
    nothing. The path is kept: it often names the ticker the piece is really about."""
    return str(link or "").split("?", 1)[0].split("#", 1)[0]


def _truncate(text: str, limit: int) -> str:
    """Cut at a word boundary and SAY it was cut, so a clipped headline is not read as whole."""
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0] or text[:limit]
    return cut + "…"


def _is_roundup(a: dict, symbol: str) -> bool:
    related = a.get("related_symbols")
    others = [s for s in related if s != symbol] if isinstance(related, list) else []
    return len(others) >= _ROUNDUP_RELATED_MIN or bool(_ROUNDUP_RE.search(str(a.get("title", ""))))


def _as_of_date(as_of=None) -> date:
    if isinstance(as_of, datetime):
        return as_of.date()
    if isinstance(as_of, date):
        return as_of
    return datetime.now(timezone.utc).date()


def _select_news(news_data: dict, symbol: str, as_of=None) -> tuple[list[dict], int]:
    """(items to show, count omitted as too old). Each shown item is the article dict plus
    `_age_days` (int | None) and `_roundup` (bool).

    Order: news before social (unchanged — social only fills slots news leaves empty),
    newest first within each. Exact-duplicate titles/links collapse to the newest copy."""
    today = _as_of_date(as_of)
    raw = news_data.get(symbol, []) if isinstance(news_data, dict) else []
    if not isinstance(raw, list):
        return [], 0
    seen: set[str] = set()
    kept: list[dict] = []
    too_old = 0
    for a in raw:
        if not isinstance(a, dict):
            continue
        title = _fmt_text(a.get("title", ""))
        pub = _fmt_text(a.get("publisher", ""))
        if title in ("N/A", "No title") or pub == "N/A":
            continue
        dt = _parse_article_dt(a)
        age = max(0, (today - dt.date()).days) if dt is not None else None
        if age is not None and age > NEWS_MAX_AGE_DAYS:
            too_old += 1
            continue
        item = dict(a)
        item["_age_days"] = age
        item["_dt"] = dt
        item["_roundup"] = _is_roundup(a, symbol)
        kept.append(item)
    kept.sort(
        key=lambda i: (
            str(i.get("api_source", "")) in _SOCIAL_SOURCES,
            i["_dt"] is None,
            -(i["_dt"].timestamp() if i["_dt"] is not None else 0.0),
        )
    )
    out: list[dict] = []
    for item in kept:
        keys = {
            k for k in (_norm_title(item.get("title", "")), _clean_link(item.get("link", ""))) if k
        }
        if keys & seen:
            continue
        seen |= keys
        out.append(item)
        if len(out) >= MAX_NEWS_ITEMS:
            break
    return out, too_old


def _format_news(news_data: dict, symbol: str, as_of=None) -> str:
    """Render up to MAX_NEWS_ITEMS items for the active-sleeve LLM. News and social (Reddit/X)
    items are rendered UNIFORMLY as articles — title, source/provenance (publisher + api_source),
    date + age, link, summary/raw text — so the model reads them as one list and judges them
    together.

    We deliberately do NOT surface a precomputed social bullish/bearish label or net score here:
    aggregation and sentiment judgement are the LLM's job, and injecting a separate social score
    would treat social differently, bias the model, and double-count it against the news. Raw
    engagement counts (upvotes/comments) are factual provenance — not a verdict — and may show.

    Every label added here is factual provenance too (age in days, "this headline names several
    tickers"), never a verdict."""
    items, too_old = _select_news(news_data, symbol, as_of)
    lines: list[str] = []
    for a in items:
        title = " ".join(str(a.get("title", "")).split())
        summary = " ".join(str(a.get("summary", "") or "").split())
        if _is_missing(summary):
            summary = ""
        # X items store the tweet twice (title = first 120 chars of the summary).
        if summary and summary.startswith(title.rstrip("…")) and len(summary) > len(title):
            title, summary = summary, ""
        if _norm_title(summary) == _norm_title(title):
            summary = ""
        age = a["_age_days"]
        if age is None:
            when = "date unknown"
        else:
            when = f"{a['_dt'].date().isoformat()} ({'today' if age == 0 else f'{age}d ago'}"
            when += " — STALE)" if age > NEWS_STALE_DAYS else ")"
        head = f"  Publisher: {a.get('publisher', '')}  Date: {when}"
        src = a.get("api_source", "")
        if src and not _is_missing(src):
            head += f"  Source: {src}"
        lines += [f"• {_truncate(title, NEWS_TITLE_CHARS)}", head]
        if a["_roundup"]:
            lines.append(f"  Scope: multi-ticker / sector piece — not specifically about {symbol}")
        # Factual provenance only (counts, not a sentiment verdict). Present on social items.
        eng = a.get("engagement")
        if isinstance(eng, dict) and ("score" in eng or "num_comments" in eng):
            lines.append(
                f"  Engagement: {eng.get('score', 0)} upvotes, "
                f"{eng.get('num_comments', 0)} comments"
            )
        link = _clean_link(a.get("link", ""))
        if link:
            lines.append(f"  Link: {link}")
        if summary:
            lines.append(f"  Summary: {_truncate(summary, NEWS_SUMMARY_CHARS)}")
    if lines:
        return "\n".join(lines)
    if too_old:
        return f"No recent news ({too_old} item(s) older than {NEWS_MAX_AGE_DAYS} days omitted)"
    return "No news articles found"


def _forward_signals_text(symbol: str) -> str:
    """Forward-looking catalyst signals the backward quant factors can't see — earnings surprise +
    analyst consensus, from FMP (cache-first, best-effort). Lets the LLM weigh whether a beaten-down
    name (negative momentum) actually has the market pricing in an inflection. Never raises."""
    try:
        from data import fmp_client as fmp

        parts: list[str] = []
        try:
            earn = fmp.statement(symbol, "earnings", allow_fetch=True)
            if earn is not None and "epsActual" in earn.columns:
                rep = earn[earn["epsActual"].notna()]
                if len(rep):
                    r = rep.iloc[0]
                    act, est = _as_float(r.get("epsActual")), _as_float(r.get("epsEstimated"))
                    # A NaN estimate is truthy: it used to print "(+nan% surprise)".
                    if act is not None and est:
                        parts.append(
                            f"last earnings {r.get('date')}: EPS {act:g} vs est {est:g} "
                            f"({(act - est) / abs(est) * 100:+.0f}% surprise)"
                        )
                    elif act is not None:
                        parts.append(f"last earnings {r.get('date')}: EPS {act:g} (no estimate)")
        except Exception:
            pass  # one bad statement must not hide the other signal

        def _count(v) -> int:
            f = _as_float(v)  # int(NaN) raises — it used to blank BOTH signals
            return int(f) if f is not None else 0

        try:
            grades = fmp.statement(symbol, "grades-consensus", allow_fetch=True)
            if grades is not None and len(grades):
                g = grades.iloc[0]
                buy = _count(g.get("strongBuy")) + _count(g.get("buy"))
                sell = _count(g.get("sell")) + _count(g.get("strongSell"))
                parts.append(
                    f"analyst consensus: {buy} buy / {_count(g.get('hold'))} hold / {sell} sell"
                )
        except Exception:
            pass
        return "; ".join(parts) if parts else "no forward signals available"
    except Exception:
        return "forward signals unavailable"


def _valuation_block(symbol: str, f: dict, news_text: str) -> str:
    """One stock's block. Missing values print as N/A (the frame's NaN used to reach the model
    as the literal token "nan": 352 of 482 ledgered candidates saw "Buy/Sell Ratio=nan"),
    fractions print as percents with their unit, and floats are rounded."""
    f = f or {}
    trap = f.get("yield_trap_flag")
    return (
        f"STOCK: {symbol}\n"
        f"FUNDAMENTAL METRICS:\n"
        f"  PE={_fmt_num(f.get('pe_ratio'))}  PB={_fmt_num(f.get('pb_ratio'))}\n"
        f"  Dividend Yield={_fmt_pct(f.get('dividend_yield'))}  "
        f"Volume={_fmt_num(f.get('volume'), 0)}\n"
        f"  Current Price={_fmt_num(f.get('current_price'))}\n"
        f"  52W Low={_fmt_num(f.get('low_52w'))}  52W High={_fmt_num(f.get('high_52w'))}\n"
        f"  52W Position={_fmt_num(f.get('position_52w'))}  "
        f"1M Return={_fmt_pct(f.get('return_1m'), signed=True)}\n"
        f"  Industry={_fmt_text(f.get('industry'))}  Sector={_fmt_text(f.get('sector'))}\n\n"
        f"FACTOR SCORES:\n"
        f"  VALUE_SCORE={_fmt_num(f.get('value_score'), 3)}  "
        f"INCOME_SCORE={_fmt_num(f.get('income_score'), 3)}\n"
        f"  QUALITY_SCORE={_fmt_num(f.get('quality_score'), 3)}  "
        f"MOMENTUM_SCORE={_fmt_num(f.get('momentum_score'), 3)}\n"
        f"  PE_COMP={_fmt_num(f.get('pe_comp'))}  PB_COMP={_fmt_num(f.get('pb_comp'))}\n"
        f"  YIELD_TRAP_FLAG={_fmt_flag(trap)}\n"
        f"  FINAL_VALUE_METRIC={_fmt_num(f.get('value_metric'), 3)}\n\n"
        f"ANALYST: Buy/Sell Ratio={_fmt_num(f.get('buy_to_sell_ratio'))}\n"
        f"FORWARD SIGNALS (catalysts the momentum factor can't see): {_forward_signals_text(symbol)}\n\n"
        f"NEWS:\n{news_text}"
    )


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


_ACTIONS = ("BUY", "HOLD", "SELL")
_SENTIMENTS = ("bullish", "neutral", "bearish")
_FIELD_KEYS = ("STOCK", "ACTION", "SENTIMENT", "CONFIDENCE", "REASONING")
# "ACTION: BUY", "**Action:** BUY", "- ACTION = BUY", "### STOCK: GFI" — one field per line.
_FIELD_RE = re.compile(
    r"^[\s>#*_`\-•]*(STOCK|SYMBOL|TICKER|ACTION|SENTIMENT|CONFIDENCE|REASONING)[\s*_`]*[:=][\s*_`]*(.*)$",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_SYMBOL_RE = re.compile(r"[A-Z0-9][A-Z0-9.\-]*")


def _split_field(line: str) -> tuple[str, str] | None:
    m = _FIELD_RE.match(line)
    if not m:
        return None
    key = m.group(1).upper()
    return ("STOCK" if key in ("SYMBOL", "TICKER") else key), m.group(2).strip()


def _parse_action(val: str) -> str | None:
    """The verdict word, or None. An echoed template ('<BUY|HOLD|SELL>') is not a verdict."""
    if "|" in val:
        return None
    m = re.match(r"[\s*_`\"'\[(]*([A-Za-z]+)", val)
    word = m.group(1).upper() if m else ""
    return word if word in _ACTIONS else None


def _parse_sentiment(val: str) -> str | None:
    if "|" in val:
        return None
    m = re.match(r"[\s*_`\"'\[(]*([A-Za-z]+)", val)
    word = m.group(1).lower() if m else ""
    return word if word in _SENTIMENTS else None


def _parse_confidence(val: str) -> float | None:
    """Confidence on the 0-100 scale the gates compare against, or None when it is not a
    usable number. '72%', '72', '72/100' → 72.0; a bare fraction ('0.72') is read as 72.0
    (the gate threshold is on the percent scale, so 0.72 would otherwise be a silent
    rejection). Out-of-range values are REJECTED, not clamped: clamping 150 to 100 would
    turn a malformed answer into a maximum-confidence verdict."""
    if "<" in val and ">" in val:  # echoed template "<0-100>%"
        return None
    m = _NUMBER_RE.search(val)
    if not m:
        return None
    x = float(m.group(0))
    if not math.isfinite(x):
        return None
    if 0.0 < x <= 1.0 and "%" not in val and "/" not in val and "." in m.group(0):
        x *= 100.0
    if x < 0.0 or x > 100.0:
        return None
    return x


def _parse_block(text: str) -> dict | None:
    """One stock's verdict from its block of lines, or None when the block does not carry a
    valid ACTION and a valid CONFIDENCE — the two fields both gates read. The FIRST valid
    value of each field wins, so trailing text can never overwrite a verdict."""
    action: str | None = None
    sentiment: str | None = None
    confidence: float | None = None
    reasoning: str | None = None
    for line in (text or "").strip().split("\n"):
        kv = _split_field(line)
        if kv is None:
            continue
        key, val = kv
        if key == "ACTION" and action is None:
            action = _parse_action(val)
        elif key == "SENTIMENT" and sentiment is None:
            sentiment = _parse_sentiment(val)
        elif key == "CONFIDENCE" and confidence is None:
            confidence = _parse_confidence(val)
        elif key == "REASONING" and reasoning is None and val:
            reasoning = val
    if action is None or confidence is None:
        return None
    return {
        "action": action,
        "sentiment": sentiment or "neutral",
        "confidence": confidence,
        "reasoning": reasoning or "No reasoning given",
    }


def _parse_response(text: str) -> dict:
    """Single-block parse. An unparseable block is a SENTINEL (see _parse_error_sentinel),
    never a real-looking neutral verdict."""
    return _parse_block(text) or _parse_error_sentinel("Could not parse response")


# ---------------------------------------------------------------------------
# Batch async path
# ---------------------------------------------------------------------------

_BUY_SYSTEM = (
    "You are a financial analyst screening buy candidates. "
    "For each stock, decide if it is worth buying now.\n"
    "Reply for EVERY stock in this EXACT format, one block per stock, nothing else:\n\n"
    "STOCK: <SYMBOL>\n"
    "ACTION: <BUY|HOLD|SELL>\n"
    "SENTIMENT: <bullish|neutral|bearish>\n"
    "CONFIDENCE: <0-100>%\n"
    "REASONING: <one sentence>\n"
    "---\n\n"
    "ACTION meanings: BUY = proceed with purchase, HOLD = skip for now, SELL = avoid/not a buy candidate.\n"
)

_SELL_SYSTEM = (
    "You are a financial analyst reviewing positions that have triggered soft sell conditions. "
    "For each, decide whether the position should be HELD (override the sell) or SOLD (confirm the sell).\n"
    "Reply for EVERY stock in this EXACT format, one block per stock, nothing else:\n\n"
    "STOCK: <SYMBOL>\n"
    "ACTION: <BUY|HOLD|SELL>\n"
    "SENTIMENT: <bullish|neutral|bearish>\n"
    "CONFIDENCE: <0-100>%\n"
    "REASONING: <one sentence>\n"
    "---\n\n"
    "ACTION meanings: HOLD = override the sell (you see a clear bullish recovery case), "
    "SELL = confirm the sell, BUY = rare strong reversal signal.\n"
    "IMPORTANT: Only return HOLD if SENTIMENT is bullish. "
    "A bearish or deteriorating thesis must result in SELL.\n"
)


def _build_batch_prompt(
    batch: list[dict], action: str, regime: str | None = None, as_of=None
) -> tuple[str, str]:
    """(system, user). `as_of` (date/datetime, default: today UTC) is stated in the USER
    turn — the model has no clock, so without it every article date is uninterpretable —
    and kept out of the system prompt so that block stays byte-stable."""
    system = (
        _regime_prefix(regime) + (_BUY_SYSTEM if action == "buy" else _SELL_SYSTEM) + _SCORING_GUIDE
    )
    today = _as_of_date(as_of)
    blocks = [
        _valuation_block(
            item["symbol"],
            item.get("fundamental_metrics", {}),
            _format_news(item.get("news_sentiment", {}), item["symbol"], as_of=today),
        )
        for item in batch
    ]
    context = "buy candidates" if action == "buy" else "soft sell candidates"
    user = (
        f"Today's date: {today.isoformat()}. Article ages below are relative to today.\n"
        f"Analyze these {len(batch)} {context}:\n\n" + "\n\n---\n\n".join(blocks)
    )
    return system, user


def _api_error_sentinel() -> dict:
    """Synthetic HOLD result emitted when the Claude API fails after all retries.

    The "api_error" marker lets callers distinguish a real HOLD from an outage:
    if EVERY result in a batch is this sentinel, the caller must treat the run
    as a sentiment failure (hold cash) rather than "all candidates rejected".
    """
    return {
        "action": "HOLD",
        "sentiment": "neutral",
        "confidence": 0.0,
        "reasoning": "API error after retries",
        "api_error": True,
    }


def _parse_error_sentinel(reason: str) -> dict:
    """Synthetic HOLD for a symbol whose verdict could not be READ (missing from the reply,
    malformed block, conflicting duplicate blocks).

    It carries the same "api_error" marker as an outage, on purpose: "the model answered
    but we could not read it" and "the model never answered" are the same fact to the
    caller — there is no verdict. So the existing fail-closed contract applies unchanged:
    a buy is declined, a soft sell proceeds, the result is not cached for the run, and a
    batch where EVERY result is unreadable holds cash instead of being booked as
    "Claude rejected every candidate". "parse_error" tells the two apart in logs."""
    return {
        "action": "HOLD",
        "sentiment": "neutral",
        "confidence": 0.0,
        "reasoning": reason,
        "api_error": True,
        "parse_error": True,
    }


def is_api_error_sentinel(result: dict | None) -> bool:
    """True when `result` is a synthetic API-error sentinel, not a real Claude verdict."""
    return bool(result) and bool(result.get("api_error", False))


def _block_symbol(val: str) -> str:
    m = _SYMBOL_RE.search(re.sub(r"[*_`<>$\[\]()]", " ", val).upper())
    return m.group(0).rstrip(".-") if m else ""


def _parse_batch_response(raw: str, batch: list[dict]) -> dict[str, dict]:
    """Verdicts keyed by SYMBOL (never by position), for exactly the symbols in `batch`.

    Blocks are delimited by their own `STOCK:` line, not by the `---` separator: when the
    model dropped the separators the whole reply used to parse as ONE block, and the first
    symbol silently received the LAST stock's verdict. Symbols the model invented are
    ignored; a symbol with no readable verdict gets a parse-error sentinel."""
    wanted = {str(item["symbol"]).upper(): item["symbol"] for item in batch}
    blocks: dict[str, list[list[str]]] = {}
    current: list[str] | None = None
    for line in (raw or "").split("\n"):
        kv = _split_field(line)
        if kv is not None and kv[0] == "STOCK":
            current = []
            blocks.setdefault(_block_symbol(kv[1]), []).append(current)
            continue
        if current is not None:
            current.append(line)

    unknown = sorted(sym for sym in blocks if sym not in wanted)
    if unknown:
        logger.warning(f"Sentiment reply named symbol(s) not in the batch — ignored: {unknown}")

    results: dict[str, dict] = {}
    for upper, sym in wanted.items():
        parsed = [_parse_block("\n".join(lines)) for lines in blocks.get(upper, [])]
        if not parsed:
            logger.warning(f"No result parsed for {sym} — parse-error sentinel")
            results[sym] = _parse_error_sentinel("Missing from Claude response")
            continue
        good = [p for p in parsed if p is not None]
        if not good:
            logger.warning(f"Unreadable verdict block for {sym} — parse-error sentinel")
            results[sym] = _parse_error_sentinel("Could not parse response")
        elif len({p["action"] for p in good}) > 1:
            logger.warning(f"Conflicting verdict blocks for {sym} — parse-error sentinel")
            results[sym] = _parse_error_sentinel("Conflicting duplicate blocks in Claude response")
        else:
            results[sym] = good[0]
    return results


def _trace_exchange(
    action: str,
    regime: str | None,
    batch: list[dict],
    system: str,
    user: str,
    raw: str,
    stop_reason,
    usage,
    parsed: dict[str, dict],
) -> None:
    """Opt-in replay record: when SENTIMENT_TRACE_DIR is set, append one JSON line per
    exchange (exact prompt, raw reply, parsed verdicts, token usage). OFF by default.

    The log keeps only the parsed verdict, so no prompt or reply the guard has ever seen
    can be re-read today; this is what a replay harness (re-ask saved prompts under a new
    model / prompt and diff the verdicts) needs. Never raises."""
    trace_dir = os.getenv("SENTIMENT_TRACE_DIR")
    if not trace_dir:
        return
    try:
        os.makedirs(trace_dir, exist_ok=True)
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": _CLAUDE_MODEL,
            "action": action,
            "regime": regime,
            "symbols": [item["symbol"] for item in batch],
            "system": system,
            "user": user,
            "raw": raw,
            "stop_reason": stop_reason,
            "usage": {
                k: getattr(usage, k, None)
                for k in ("input_tokens", "output_tokens", "cache_read_input_tokens")
            },
            "parsed": parsed,
        }
        path = os.path.join(trace_dir, f"sentiment_trace_{rec['ts'][:10]}.jsonl")
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
    except Exception as exc:  # tracing must never cost a verdict
        logger.debug(f"sentiment trace skipped: {exc}")


async def _call_batch_async(
    batch: list[dict],
    action: str,
    semaphore: asyncio.Semaphore,
    regime: str | None = None,
) -> dict[str, dict]:
    if not _async_client:
        return {}

    system_prompt, user_prompt = _build_batch_prompt(batch, action, regime)
    reasked = False
    parsed: dict[str, dict] | None = None

    for attempt in range(MAX_RETRIES):
        async with semaphore:
            try:
                started = time.monotonic()
                response = None
                try:
                    response = await _async_client.messages.create(
                        model=_CLAUDE_MODEL,
                        max_tokens=4096,
                        thinking={"type": "adaptive"},
                        system=system_prompt,
                        messages=[{"role": "user", "content": user_prompt}],
                    )
                finally:
                    usage = getattr(response, "usage", None)
                    observe(
                        "sentiment_request",
                        model=_CLAUDE_MODEL,
                        seconds=time.monotonic() - started,
                        input_tokens=getattr(usage, "input_tokens", None),
                        output_tokens=getattr(usage, "output_tokens", None),
                        retry=attempt > 0,
                        failed=response is None,
                    )
                # Adaptive thinking emits a thinking block first — scan for the
                # text block rather than assuming content[0].
                if response.stop_reason == "max_tokens":
                    logger.warning("Batch sentiment hit max_tokens — answer may be truncated")
                text = next((b.text for b in response.content if b.type == "text"), "")
                parsed = _parse_batch_response(text, batch)
                _trace_exchange(
                    action,
                    regime,
                    batch,
                    system_prompt,
                    user_prompt,
                    text,
                    response.stop_reason,
                    getattr(response, "usage", None),
                    parsed,
                )
                # A reply with NO readable verdict (empty text, refusal, prose instead of
                # the block format) is re-asked once; a second one stands as parse-error
                # sentinels, which the caller already treats as "no verdict".
                if all(is_api_error_sentinel(r) for r in parsed.values()) and not reasked:
                    reasked = True
                    logger.warning(
                        f"Sentiment reply unreadable for all {len(batch)} symbols "
                        f"(stop_reason={response.stop_reason}) — asking once more"
                    )
                    continue
                return parsed

            except anthropic.RateLimitError:
                wait = (2**attempt) * (1 + random.random())
                logger.warning(
                    f"Rate-limited (attempt {attempt + 1}/{MAX_RETRIES}), sleeping {wait:.1f}s"
                )
                await asyncio.sleep(wait)

            except (anthropic.APITimeoutError, anthropic.APIConnectionError) as exc:
                wait = (2**attempt) * (1 + random.random())
                logger.warning(f"Transient error: {exc} — sleeping {wait:.1f}s")
                await asyncio.sleep(wait)

            except Exception as exc:
                logger.error(f"Unrecoverable batch error: {exc}")
                break

    if parsed is not None:
        return parsed  # second unreadable reply: parse-error sentinels
    return {item["symbol"]: _api_error_sentinel() for item in batch}


async def _run_all_batches(
    stocks_data: list[dict], action: str, regime: str | None = None
) -> dict[str, dict]:
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    chunks = [stocks_data[i : i + BATCH_SIZE] for i in range(0, len(stocks_data), BATCH_SIZE)]
    logger.info(
        f"Dispatching {len(chunks)} batch(es) for {len(stocks_data)} stocks (regime={regime or 'n/a'})"
    )
    from core.progress import track

    # A Claude batch with adaptive thinking can take a minute or more with no output.
    with track(len(stocks_data), f"Sentiment guard ({action})", "names") as _bar:

        async def _tracked(c: list[dict]) -> dict[str, dict]:
            out = await _call_batch_async(c, action, semaphore, regime)
            _report_verdicts(c, out, action)
            _bar.advance(len(c), note=", ".join(str(i.get("symbol", "?")) for i in c[:4]))
            return out

        chunk_results = await asyncio.gather(*[_tracked(c) for c in chunks])
    merged: dict[str, dict] = {}
    for r in chunk_results:
        merged.update(r)
    return merged


def _report_verdicts(items, results, action):
    for item in items:
        symbol = item["symbol"]
        verdict = results.get(symbol) or {}
        try:
            articles = len(_select_news(item.get("news_sentiment", {}), symbol)[0])
        except Exception:
            articles = None
        observe(
            "verdict",
            symbol=symbol,
            review=action,
            action=verdict.get("action"),
            confidence=verdict.get("confidence"),
            articles=articles,
            reason=verdict.get("reasoning", ""),
            unavailable=not _async_client or not verdict or is_api_error_sentinel(verdict),
        )


NO_CLIENT_REASON = "Sentiment analysis unavailable — no API key configured"


def get_batch_sentiment_recommendations(
    stocks_data: list[dict],
    action: str = "buy",
    regime: str | None = None,
) -> dict[str, dict]:
    """Analyze multiple stocks in one async round-trip.

    `regime` ("bullish"|"neutral"|"defensive") prepends regime-specific guidance
    to the analyst system prompt: the final guard leans defensive in fear tapes
    and permissive in confirmed-bull tapes. None = regime-neutral (legacy behavior).
    """
    if not _async_client:
        # A real (non-sentinel) zero-confidence HOLD: buys are declined per symbol,
        # soft sells proceed.
        logger.warning("Async client unavailable — returning neutral HOLD for all symbols")
        results = {
            item["symbol"]: {
                "action": "HOLD",
                "sentiment": "neutral",
                "confidence": 0.0,
                "reasoning": NO_CLIENT_REASON,
            }
            for item in stocks_data
        }
        _report_verdicts(stocks_data, results, action)
        return results

    return run_async(_run_all_batches(stocks_data, action, regime))
