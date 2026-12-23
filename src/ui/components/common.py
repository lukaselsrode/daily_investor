"""
ui/components/common.py — Shared UI utilities.

Import these helpers instead of repeating display patterns in every component.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Metric display
# ---------------------------------------------------------------------------


def metric_row(metrics: list[tuple[str, Any, str | None]], cols: int = 4) -> None:
    """Render a row of st.metric cards. Each tuple: (label, value, delta)."""
    chunks = [metrics[i : i + cols] for i in range(0, len(metrics), cols)]
    for chunk in chunks:
        columns = st.columns(len(chunk))
        for col, (label, value, delta) in zip(columns, chunk):
            col.metric(label, value, delta)


# ---------------------------------------------------------------------------
# Warning / info banners
# ---------------------------------------------------------------------------


def warn_banner(msg: str) -> None:
    st.warning(f"⚠️ {msg}")


# ---------------------------------------------------------------------------
# Empty state
# ---------------------------------------------------------------------------


def empty_state(title: str, hint: str = "") -> None:
    st.markdown(
        f"<div style='text-align:center;padding:2rem;color:#888'>"
        f"<div style='font-size:2rem'>📭</div>"
        f"<div style='font-weight:600;margin-top:0.5rem'>{title}</div>"
        f"<div style='font-size:0.85rem;margin-top:0.25rem'>{hint}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# DataFrame helpers
# ---------------------------------------------------------------------------


def df_download(df: pd.DataFrame, filename: str, label: str = "⬇ Download CSV") -> None:
    """Add a download button for a DataFrame."""
    st.download_button(label, df.to_csv(index=False), file_name=filename, mime="text/csv")


# ---------------------------------------------------------------------------
# Section divider with label
# ---------------------------------------------------------------------------


def section(title: str, caption: str = "") -> None:
    st.divider()
    st.subheader(title)
    if caption:
        st.caption(caption)
