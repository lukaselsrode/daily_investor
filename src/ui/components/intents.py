"""
ui/components/intents.py — Order intents already on file (data/order_intents_*.csv).
Read-only: this page starts nothing.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.utils import DATA_DIR

_INTENT_COLS = [
    "symbol",
    "side",
    "sleeve",
    "amount",
    "quantity",
    "order_type",
    "reason",
    "exit_type",
    "confidence",
    "sentiment_override",
    "reliability_score",
]


def render() -> None:
    st.title("🎯 Order Intents")
    st.caption("Shows saved order_intents files. This page starts nothing and places no orders.")
    st.warning(
        "There is no dry run of the live strategy. `daily-investor run` is a real run in every "
        "mode, `safe` included: it logs in and can place orders and request a bank deposit. "
        "`safe` only asks before each step."
    )

    intents_df: pd.DataFrame | None = None
    intent_files = sorted(DATA_DIR.glob("order_intents_*.csv"))
    if intent_files:
        try:
            intents_df = pd.read_csv(intent_files[-1])
        except Exception as exc:
            st.error(f"Could not read {intent_files[-1].name}: {exc}")
            return

    if intents_df is None:
        st.info("No order_intents file in data/. The current version does not write any.")
        return

    st.caption(f"File: {intent_files[-1].name}")
    st.subheader(f"Order intents ({len(intents_df)} rows)")
    disp_cols = [c for c in _INTENT_COLS if c in intents_df.columns]

    # Group by side
    for side_label, side_val in [
        ("🔴 Hard sells", "hard_sell"),
        ("🟠 Soft sells", "soft_sell"),
        ("🟢 Buys", "buy"),
        ("🌾 Harvests", "harvest"),
        ("📊 ETF actions", "etf"),
    ]:
        if "side" in intents_df.columns:
            subset = intents_df[intents_df["side"] == side_val]
        elif side_val == "buy":
            subset = intents_df
        else:
            continue
        if subset.empty:
            continue
        with st.expander(f"{side_label} ({len(subset)})"):
            st.dataframe(subset[disp_cols] if disp_cols else subset, width="stretch")
