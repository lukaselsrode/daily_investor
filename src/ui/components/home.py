"""
ui/components/home.py — System status dashboard.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from core.display import format_age
from ui.utils import (
    CFG_PATH,
    LOG_PATH,
    data_date,
    latest_csv_path,
    load_config_raw,
    load_latest_csv,
)


def _file_age_hours(path: Path) -> float | None:
    if not path.exists():
        return None
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return (datetime.now(timezone.utc) - mtime).total_seconds() / 3600


def _freshness_color(hours: float | None) -> str:
    if hours is None:
        return "red"
    if hours < 25:
        return "green"
    if hours < 50:
        return "orange"
    return "red"


def _metric_card(col, label: str, value: str, color: str = "green") -> None:
    with col:
        icon = {"green": "✅", "orange": "⚠️", "red": "❌"}.get(color, "ℹ️")
        st.metric(label, f"{icon} {value}")


def render() -> None:
    st.title("📊 System Status")
    cfg = load_config_raw()

    # ----- Config status --------------------------------------------------
    st.subheader("Configuration")
    c1, c2, c3, c4 = st.columns(4)
    _metric_card(
        c1,
        "Config file",
        "Found" if CFG_PATH.exists() else "MISSING",
        "green" if CFG_PATH.exists() else "red",
    )
    auto_approve = cfg.get("auto_approve", False)
    _metric_card(
        c2, "Auto-approve", "ON" if auto_approve else "off", "orange" if auto_approve else "green"
    )
    sentiment = cfg.get("use_sentiment_analysis", True)
    _metric_card(
        c3, "Sentiment", "enabled" if sentiment else "disabled", "green" if sentiment else "orange"
    )
    live = st.session_state.get("live_enabled", False)
    _metric_card(
        c4, "Live execution", "ENABLED" if live else "locked off", "orange" if live else "green"
    )

    st.divider()

    # ----- Data freshness --------------------------------------------------
    st.subheader("Data freshness")
    prefixes = ["holdings", "agg_data", "robinhood_data", "news"]
    cols = st.columns(len(prefixes))
    for col, prefix in zip(cols, prefixes):
        p = latest_csv_path(prefix)
        if p:
            age = _file_age_hours(p)
            color = _freshness_color(age)
            _metric_card(col, prefix, format_age(age) if age is not None else "Unknown", color)
        else:
            _metric_card(col, prefix, "No data", "red")

    st.divider()

    # ----- Key config values -----------------------------------------------
    st.subheader("Active strategy config")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        # metric_threshold anchors the EXIT ladder; the live ENTRY gate is the
        # decoupled candidate_selection.entry_threshold_override (2026-06).
        _entry_gate = (cfg.get("candidate_selection", {}) or {}).get(
            "entry_threshold_override"
        ) or cfg.get("metric_threshold", "—")
        st.metric("entry gate (live)", _entry_gate)
        st.metric("metric_threshold (exit anchor)", cfg.get("metric_threshold", "—"))
        st.metric("index_pct", cfg.get("index_pct", "—"))
    with c2:
        sw = cfg.get("score_weights", {})
        st.metric("quality weight", sw.get("quality", "—"))
        st.metric("momentum weight", sw.get("momentum", "—"))
    with c3:
        sr = cfg.get("sell_rules", {})
        st.metric("stop_loss_pct", sr.get("stop_loss_pct", "—"))
        # Per-type trails decide while archetype_management is on; this one is the fallback.
        _typed = cfg.get("archetype_management", {}).get("enabled", False)
        st.metric(
            "trailing_stop_pct" + (" (fallback; types have their own)" if _typed else ""),
            sr.get("trailing_stop_pct", "—"),
        )
        st.metric("trailing_stop_arm_gain", sr.get("trailing_stop_arm_gain", "—"))
    with c4:
        st.metric("weekly_investment", f"${cfg.get('weekly_investment', '—')}")
        regime_cfg = cfg.get("regime", {})
        st.metric("VIX defensive threshold", regime_cfg.get("vix_defensive_threshold", "—"))

    st.divider()

    # ----- Scored universe snapshot ----------------------------------------
    st.subheader("Latest scored universe snapshot")
    df = load_latest_csv("agg_data")
    if df is None:
        st.info(
            "No agg_data found. Run `daily-investor run` or `daily-investor run --skip-data` first."
        )
    else:
        # Use the LIVE entry gate (entry_threshold_override), not the exit
        # anchor — metric_threshold (1.15) is unreachable under peer-percentile
        # scoring, so gating on it showed "Buy candidates: 0" every day.
        thresh = (cfg.get("candidate_selection", {}) or {}).get(
            "entry_threshold_override"
        ) or cfg.get("metric_threshold", 0.0)
        buy_candidates = (
            df[df["value_metric"] >= float(thresh)] if "value_metric" in df.columns else df.head(0)
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Universe size", len(df))
        c2.metric("Buy candidates", len(buy_candidates))
        c3.metric(
            "Yield traps",
            int(df["yield_trap_flag"].sum()) if "yield_trap_flag" in df.columns else "—",
        )
        if "value_metric" in df.columns:
            c4.metric("Avg composite score", f"{df['value_metric'].mean():.3f}")

        st.caption(f"Source: {data_date('agg_data')}")

    st.divider()

    # ----- Holdings snapshot -----------------------------------------------
    st.subheader("Current holdings snapshot")
    hdf = load_latest_csv("holdings")
    if hdf is None:
        st.info("No holdings data yet. Run `daily-investor run` to populate.")
    else:
        for col in ["equity", "percent_change", "equity_change"]:
            if col in hdf.columns:
                hdf[col] = pd.to_numeric(hdf[col], errors="coerce")
        etfs = cfg.get("etfs", [])
        hdf["sleeve"] = (
            hdf["symbol"].apply(lambda s: "ETF/core" if s in etfs else "active")
            if "symbol" in hdf.columns
            else "unknown"
        )
        hc1, hc2, hc3, hc4 = st.columns(4)
        hc1.metric("Positions", len(hdf))
        hc2.metric(
            "Total equity", f"${hdf['equity'].sum():,.0f}" if "equity" in hdf.columns else "—"
        )
        hc3.metric(
            "Active / ETF",
            f"{(hdf['sleeve'] == 'active').sum()} / {(hdf['sleeve'] == 'ETF/core').sum()}",
        )
        if "equity_change" in hdf.columns:
            gain = hdf["equity_change"].sum()
            hc4.metric("Unrealised P&L", f"${gain:+,.0f}")
        st.caption(f"Source: holdings {data_date('holdings')}")

        if "equity" in hdf.columns and "symbol" in hdf.columns:
            top5 = hdf.nlargest(5, "equity")[["symbol", "equity", "percent_change"]].copy()
            top5["equity"] = top5["equity"].map("${:,.2f}".format)
            top5["percent_change"] = (
                top5["percent_change"].map("{:+.2f}%".format)
                if "percent_change" in top5.columns
                else "—"
            )
            st.caption("Top 5 positions by equity")
            st.dataframe(top5.set_index("symbol"), width="stretch")

    st.divider()

    # ----- Dividend income summary -----------------------------------------
    st.subheader("Dividend income")
    div_df = load_latest_csv("dividend_history")
    if div_df is None:
        st.info("No dividend history yet. Runs automatically when the bot runs.")
    else:
        div_df["amount"] = pd.to_numeric(
            div_df.get("amount", pd.Series(dtype=float)), errors="coerce"
        ).fillna(0.0)
        paid = div_df[div_df["state"].eq("paid")] if "state" in div_df.columns else div_df
        total_paid = paid["amount"].sum()
        dc1, dc2 = st.columns(2)
        dc1.metric("Total dividends received", f"${total_paid:,.2f}")
        dc2.metric("Payments recorded", len(paid))

    st.divider()

    # ----- Log tail --------------------------------------------------------
    st.subheader("Recent log activity")
    if LOG_PATH.exists():
        lines = LOG_PATH.read_text(errors="replace").splitlines()
        tail = "\n".join(lines[-30:])
        st.code(tail, language="text")
    else:
        st.info("No log file found.")
