"""
ui/services — Thin orchestration layer between UI/CLI and core engines.

Available services:
  backtest_service  — run_single_backtest, run_random_windows, run_robust_scan
  tuning_service    — run_weight_tune

UI components and CLI should call these instead of importing core engines
directly (exception: config_variants.py, which needs raw run_simulation access).
"""
