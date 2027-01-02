"""
ui/utils.py — Shared path constants and helpers for all UI components.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import yaml

_UI_DIR = Path(__file__).resolve().parent
_SRC_DIR = _UI_DIR.parent
ROOT = _SRC_DIR.parent
DATA_DIR = ROOT / "data"
CFG_PATH = ROOT / "cfg" / "config.yaml"
LOG_PATH = ROOT / "investment_bot.log"

if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


def latest_csv_path(prefix: str) -> Path | None:
    from core.paths import csv_files

    files = csv_files(DATA_DIR, prefix)
    return files[-1] if files else None


def load_latest_csv(prefix: str) -> pd.DataFrame | None:
    p = latest_csv_path(prefix)
    if p is None:
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None


def list_csv_files() -> dict[str, Path]:
    """Return {display_name: path} for all CSV files in data/, newest first."""
    from core.paths import csv_files

    return {p.name: p for p in reversed(csv_files(DATA_DIR))}


def load_config_raw() -> dict:
    if not CFG_PATH.exists():
        return {}
    try:
        with open(CFG_PATH) as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def render_overlay_banner(cfg: dict | None = None) -> None:
    """Show an st.info banner when the regime de-risk overlay is active (frac>0).

    Shared by every backtest surface so the user always knows the overlay is on
    before running — it silently changes downturn behavior. No-op when disabled.
    """
    import streamlit as st

    if cfg is None:
        cfg = load_config_raw()
    ro = (cfg.get("regime", {}) or {}).get("defensive", {}) or {}
    frac = float(ro.get("backtest_derisk_frac", 0.0) or 0.0)
    if frac <= 0:
        return
    st.info(
        f"🛡️ **Regime de-risk overlay ACTIVE** (frac={frac:.2f}, "
        f"lag={int(ro.get('backtest_derisk_lag', 1))}d, "
        f"{float(ro.get('backtest_derisk_switch_bps', 20.0)):.0f}bps switch). "
        "On defensive-regime entry (SPY >5% below 200DMA) this fraction of the "
        "held stock book rotates into the benchmark until the regime clears. "
        "No-op in bull/neutral windows."
    )


def stream_subprocess(
    cmd: list[str], out_container, tail: int = 80, empty_msg: str = "(no output)"
) -> int:
    """Run command from src/, stream stdout+stderr to out_container. Returns exit code."""
    lines: list[str] = []

    proc = subprocess.Popen(
        cmd,
        cwd=str(_SRC_DIR),
        stdin=subprocess.DEVNULL,  # a question nobody can answer ends the run instead of hanging
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def _reader():
        for line in proc.stdout:
            lines.append(line.rstrip())

    t = threading.Thread(target=_reader, daemon=True)
    t.start()

    placeholder = out_container.empty()
    while proc.poll() is None or t.is_alive():
        placeholder.code("\n".join(lines[-tail:]) or "(waiting…)", language="text")
        time.sleep(0.4)

    t.join()
    placeholder.code("\n".join(lines) or empty_msg, language="text")
    return proc.returncode


def ui_config() -> dict:
    """Read ui: section from config, falling back to safe defaults."""
    cfg = load_config_raw()
    defaults = {
        "allow_live_execution": False,
        "allow_config_writes": False,
        "allow_force_apply": False,
        "require_confirmation_phrase": True,
        "confirmation_phrase": "EXECUTE",
        "require_preview_before_execute": True,
        "intent_ttl_minutes": 5,
        "default_select_hard_sells": True,
        "default_select_soft_sells": False,
        "default_select_buys": False,
        "default_select_harvests": False,
    }
    defaults.update(cfg.get("ui", {}))
    return defaults


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------


def data_date(prefix: str) -> str:
    p = latest_csv_path(prefix)
    return p.stem.removeprefix(f"{prefix}_") if p else "—"


def no_data_msg(prefix: str) -> str:
    return f"No `{prefix}_*.csv` found in `data/`. Use `make fetch-data` to refresh it."


MODES = {
    "Default (from config)": None,
    "Safe (manual confirm)": "safe",
    "Automated (hands-off)": "automated",
    "No-sentiment (quant only)": "no-sentiment",
}

BACKTEST_MODES = [
    "liquid_universe_full",
    "walk_forward_price_only_test",
    "current_universe_stress_test",
]

LOOKAHEAD_LABELS = {
    "liquid_universe_full": "MEDIUM — full liquid universe (liquid_all, deterministic). Fundamental scores used.",
    "walk_forward_price_only_test": "LOW — full liquid universe, price-only momentum. No fundamental scores (active sleeve gets 0 trades).",
    "current_universe_stress_test": "HIGH — full universe ranked by current score, forward-looking selection bias. Not predictive.",
}


def fmt_bin_index(counts: pd.Series) -> pd.Series:
    """Replace pd.IntervalIndex labels with 'left–right' strings for st.bar_chart."""
    import pandas as pd

    if isinstance(counts.index, pd.IntervalIndex):
        mag = max(abs(counts.index.left.max()), abs(counts.index.right.max()))
        dec = 0 if mag >= 100 else (1 if mag >= 10 else 2)
        fmt = f"{{:.{dec}f}}"
        counts = counts.copy()
        counts.index = [f"{fmt.format(i.left)}–{fmt.format(i.right)}" for i in counts.index]
    return counts


def profile_selectors(col_r, col_h, prefix: str) -> tuple[str, str]:
    """Robustness + horizon profile selectboxes. Returns (robustness, horizon)."""
    import streamlit as st

    from tuning.profiles import HORIZON_PROFILES, ROBUSTNESS_PROFILES

    with col_r:
        robustness = st.selectbox(
            "Robustness",
            list(ROBUSTNESS_PROFILES),
            index=1,  # default: standard
            format_func=lambda k: {
                "quick": "Quick — fast sanity check",
                "standard": "Standard — normal research",
                "deep": "Deep — stronger robustness",
                "exhaustive": "Exhaustive — overnight",
            }[k],
            key=f"{prefix}_robustness",
        )
    with col_h:
        horizon = st.selectbox(
            "Horizon profile",
            list(HORIZON_PROFILES),
            index=3,  # default: mixed
            format_func=lambda k: {
                "short": "Short-term (30–90d)",
                "medium": "Medium-term (90–180d)",
                "long": "Long-term (180–365d)",
                "mixed": "Mixed (30–365d)",
            }[k],
            key=f"{prefix}_horizon",
        )
    return robustness, horizon


def _nan_fmt(spec: str):
    return lambda v: format(v, spec) if not (v != v) else "—"


def fmt_horizon_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """Display-format a RobustScanResult.horizon_heatmap_df() (NaN → '—')."""
    disp = df.copy()
    for cols, spec in (
        (["median excess", "median DD", "worst-decile DD"], "+.1%"),
        (["median Sharpe", "robust score"], ".3f"),
        (["% beating"], ".0%"),
    ):
        for col in cols:
            if col in disp.columns:
                disp[col] = disp[col].map(_nan_fmt(spec))
    if "horizon (days)" in disp.columns:
        disp["horizon (days)"] = disp["horizon (days)"].astype(str) + "d"
    return disp


def fmt_seed_stability(df: pd.DataFrame) -> pd.DataFrame:
    """Display-format a RobustScanResult.seed_stability_df() (NaN → '—')."""
    disp = df.copy()
    for col in df.columns:
        if col != "seed":
            disp[col] = disp[col].map(_nan_fmt("+.1%"))
    return disp
