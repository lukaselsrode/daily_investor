"""
ui/components/execution.py — Says where live runs start. Places no orders itself.
"""

from __future__ import annotations

import streamlit as st

from ui.utils import ui_config


def render() -> None:
    st.title("⚡ Live Execution")

    if not ui_config().get("allow_live_execution"):
        st.info(
            "🔒 Live execution is locked in this panel. This is the expected setting for "
            "research and backtesting. No setup changes are needed."
        )
        return

    if not st.session_state.get("live_enabled", False):
        st.warning("🔒 Live execution toggle is OFF. Enable it in the sidebar first.")
        return

    st.info("This page places no orders. Single intents cannot be executed from the dashboard.")
    st.warning(
        "A live run starts on **Run Control** with *Full Strategy Run*, or in a terminal with "
        "`daily-investor run`. Both are real runs in every mode, `safe` included: they can place "
        "orders and request a bank deposit. `safe` only asks before each step."
    )
