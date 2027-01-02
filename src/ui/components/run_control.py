"""
ui/components/run_control.py — Command center.

Builds the equivalent CLI command from UI selections, previews it, and
executes via subprocess. Never rewrites strategy logic — delegates entirely
to cli.commands and the existing pipeline.
"""

from __future__ import annotations

import sys

import streamlit as st

from ui.utils import BACKTEST_MODES, LOOKAHEAD_LABELS, MODES, stream_subprocess, ui_config


def _build_command(
    run_type: str,
    op_mode: str | None,
    skip_data: bool,
    n_days: int,
    bt_mode: str,
    objective: str,
) -> list[str]:
    base = [sys.executable, "-m", "cli"]

    if run_type == "Fetch Data":
        base.append("fetch-data")

    elif run_type == "Full Strategy Run":
        base.append("run")
        if op_mode:
            base += ["--op-mode", op_mode]
        if skip_data:
            base.append("--skip-data")

    elif run_type == "Backtest":
        base += ["backtest", str(n_days), "--mode", bt_mode]

    elif run_type == "Tune":
        base += ["tune", str(n_days), "--objective", objective, "--mode", bt_mode]

    elif run_type == "Stability Scan":
        base.append("stability-scan")
        base += ["--mode", bt_mode]

    elif run_type == "Report":
        base.append("report")

    return base


def _cmd_str(cmd: list[str]) -> str:
    parts = cmd[:]
    # Replace 'python -m cli' with 'daily-investor' for display
    if parts[:3] == [sys.executable, "-m", "cli"]:
        parts = ["daily-investor"] + parts[3:]
    return " ".join(parts)


def _start(command: str, phrase: str | None) -> None:
    """One typed phrase starts one run: it is cleared before the page is drawn again."""
    typed = st.session_state.get("run_control_confirm") or ""
    st.session_state["run_control_confirm"] = ""
    if phrase is None or typed.strip() == phrase:
        st.session_state["run_control_start"] = command


def render() -> None:
    to_start = st.session_state.pop("run_control_start", None)
    st.title("🚀 Run Control")
    st.caption(
        "Build and execute CLI commands. The equivalent shell command is shown before every run."
    )

    ui_cfg = ui_config()
    live = bool(ui_cfg.get("allow_live_execution") and st.session_state.get("live_enabled", False))

    # ---- Run type ---------------------------------------------------------
    st.subheader("A. Run type")
    run_type = st.selectbox(
        "What do you want to run?",
        [
            "Fetch Data",
            "Full Strategy Run",
            "Backtest",
            "Tune",
            "Auto-Tune",
            "Stability Scan",
            "Report",
        ],
    )

    if run_type == "Auto-Tune":
        from ui.components.tune_workspace import render as render_tuning

        render_tuning("operations-tuning-")
        return

    # ---- Fetch Data info ---------------------------------------------------
    if run_type == "Fetch Data":
        st.info(
            "Fetches fresh fundamentals, news, and saves `agg_data` CSV + snapshot. "
            "No trades are placed. Requires Robinhood credentials."
        )

    # ---- Operating mode (only relevant for Full Strategy Run) -------------
    op_mode_key = None
    if run_type == "Full Strategy Run":
        st.subheader("B. Operating mode")
        mode_label = st.radio(
            "Mode",
            list(MODES.keys()),
            horizontal=True,
            help="Overrides config for this run only. Does NOT write config.yaml.",
        )
        op_mode_key = MODES[mode_label]

        c1, c2 = st.columns(2)
        with c1:
            skip_data = st.checkbox("Skip data refresh (use cached CSVs)", value=False)
        with c2:
            if not live:
                st.warning(
                    "🔒 Live execution is OFF, so this cannot start. There is no dry run."
                )
    else:
        skip_data = False

    # ---- Backtest / tune settings -----------------------------------------
    n_days, bt_mode, objective = 90, BACKTEST_MODES[0], "sharpe"

    if run_type in ("Backtest", "Tune", "Stability Scan"):
        st.subheader("C. Simulation settings")
        c1, c2, c3 = st.columns(3)
        with c1:
            n_days = st.number_input(
                "Look-back days", min_value=30, max_value=5000, value=90, step=30
            )
        with c2:
            bt_mode = st.selectbox("Backtest mode", BACKTEST_MODES)
            st.caption(LOOKAHEAD_LABELS[bt_mode])
        with c3:
            if run_type == "Tune":
                objective = st.selectbox("Objective", ["sharpe", "calmar"])

    # ---- Command preview --------------------------------------------------
    st.divider()
    st.subheader("Equivalent CLI command")
    cmd = _build_command(
        run_type,
        op_mode_key,
        skip_data,
        n_days,
        bt_mode,
        objective,
    )
    st.code(_cmd_str(cmd), language="bash")

    # ---- Safety summary ---------------------------------------------------
    with st.expander("Run summary & safety checklist", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"- **Run type:** {run_type}")
            if run_type == "Fetch Data":
                st.markdown("- **Trades:** ❌ none — data only")
            else:
                st.markdown(f"- **Live execution:** {'✅ ON' if live else '🔒 OFF'}")
            if run_type == "Full Strategy Run":
                st.markdown(f"- **Operating mode:** {mode_label}")
        with c2:
            if run_type in ("Backtest", "Tune", "Stability Scan"):
                st.markdown(f"- **Days:** {n_days}  |  **Mode:** {bt_mode}")

    if bt_mode == "current_universe_stress_test":
        st.warning(
            "⚠️ `current_universe_stress_test` uses current fundamental scores throughout history — this is a stress test with HIGH lookahead bias. Results are not predictive."
        )

    # ---- Run button -------------------------------------------------------
    st.divider()
    needs_live_gate = run_type == "Full Strategy Run" and not live
    if needs_live_gate:
        st.button("▶ Run", disabled=True, help="Enable live execution in the sidebar first.")
        st.info("Live execution is OFF. Enable it in the sidebar to place real orders.")
    else:
        confirmed = True
        busy, phrase = False, None
        if run_type == "Full Strategy Run":
            from core.run_lock import holder, live_run_active

            busy = live_run_active()
            if busy:
                st.error(
                    f"A live run is in progress ({holder()}). Wait until it has ended, then "
                    "reload the page."
                )
            st.warning(
                "⚠️ This is a real run. It can place orders and request a bank deposit. With "
                "auto-approve on (Automated, or Default if the config says so) it does not ask. "
                "The other modes ask questions that this page cannot answer."
            )
            if ui_cfg.get("require_confirmation_phrase"):
                phrase = ui_cfg.get("confirmation_phrase") or "EXECUTE"
                typed = st.text_input(f'Type "{phrase}" to confirm:', key="run_control_confirm")
                confirmed = typed.strip() == phrase
        st.button(
            f"▶ Run: {_cmd_str(cmd)}",
            type="primary",
            disabled=busy or not confirmed,
            on_click=_start,
            args=(_cmd_str(cmd), phrase),
        )
        if to_start == _cmd_str(cmd) and not busy:
            st.session_state["last_cmd"] = _cmd_str(cmd)
            out = st.empty()
            with st.spinner(f"Running: {_cmd_str(cmd)}"):
                rc = stream_subprocess(cmd, out)
            if rc == 0:
                st.success("✅ Command completed successfully.")
            else:
                st.error(f"❌ Command exited with code {rc}.")
            st.session_state["last_run_rc"] = rc

    # Show last run result if available
    if "last_cmd" in st.session_state:
        st.caption(
            f"Last command: `{st.session_state['last_cmd']}`  |  "
            f"Exit: {st.session_state.get('last_run_rc', '?')}"
        )
