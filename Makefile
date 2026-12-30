# Auto-detect venv; fall back to system tools if no venv present.
# A BROKEN venv (e.g. Homebrew upgraded/removed the Python it symlinks — happened
# 2026-12-29) is caught here and fails loud instead of dying mid-pipeline:
ifneq ($(wildcard .venv/bin/python),)
  ifeq ($(shell .venv/bin/python -c 'print("ok")' 2>/dev/null),ok)
    PYTHON       := .venv/bin/python
    DI           := .venv/bin/daily-investor
    STREAMLIT    := .venv/bin/streamlit
    LINT_IMPORTS := PYTHONPATH=$(SRC) .venv/bin/lint-imports
    RADON        := .venv/bin/radon
  else
    ifneq ($(filter-out overview help venv,$(MAKECMDGOALS)),)
      $(error .venv exists but its Python no longer runs (interpreter upgraded or removed). Fix it with: make venv)
    endif
    PYTHON       := python3
    DI           := daily-investor
    STREAMLIT    := streamlit
    LINT_IMPORTS := PYTHONPATH=$(SRC) lint-imports
    RADON        := radon
  endif
else
  PYTHON       := python3
  DI           := daily-investor
  STREAMLIT    := streamlit
  LINT_IMPORTS := PYTHONPATH=$(SRC) lint-imports
  RADON        := radon
endif

SRC := src

# ── Dashboard ─────────────────────────────────────────────────────────────────
##@ Dashboard & terminal

.PHONY: ui
ui:                          ##! Launch the Streamlit dashboard
	$(STREAMLIT) run $(SRC)/ui/streamlit_app.py

.PHONY: tui
tui:                         ##! Interactive backtest setup and charts (no trading)
	@PYTHONPATH=$(SRC) $(PYTHON) -m cli.launcher

# ── Data ──────────────────────────────────────────────────────────────────────
##@ Data

SKIP_NEWS ?=
SKIP_ACCOUNT_DATA ?=
HERMES ?= hermes
TELEGRAM_TARGET ?= telegram

.PHONY: data-status cache-status
data-status:                 ##! Check data freshness offline
	$(DI) data-status

cache-status: data-status    # alias

export REFRESH_ONLY
.PHONY: fetch-data
fetch-data:                  ##! Refresh data and notify Telegram (no trades)
	@started_at=$$(date +%s); \
	if ! $(HERMES) send --quiet --to "$(TELEGRAM_TARGET)" \
		"Daily Investor: fetch-data started."; then \
		printf '%s\n' 'Warning: could not send fetch-data start notification.' >&2; \
	fi; \
	status=0; \
	$(DI) fetch-data $(if $(filter 1 true yes,$(FORCE_REFRESH)),--force-refresh,) $(if $(REFRESH_ONLY),--refresh-only "$${REFRESH_ONLY}",) $(if $(SKIP_NEWS),--skip-fetch-news,) $(if $(SKIP_ACCOUNT_DATA),--skip-account-data,) || status=$$?; \
	elapsed=$$(($$(date +%s) - $$started_at)); \
	if [ "$$status" -eq 0 ]; then \
		message="Daily Investor: fetch-data completed successfully in $${elapsed}s."; \
	else \
		message="Daily Investor: fetch-data FAILED after $${elapsed}s (exit $${status}). Check investment_bot.log."; \
	fi; \
	if ! $(HERMES) send --quiet --to "$(TELEGRAM_TARGET)" "$$message"; then \
		printf '%s\n' 'Warning: could not send fetch-data completion notification.' >&2; \
	fi; \
	exit "$$status"

.PHONY: update-outcomes
update-outcomes:             ## Backfill return labels for calibration only
	$(DI) update-outcomes

FMP_SYMBOLS      ?= current
FMP_START        ?= 2006-01-01
FMP_END          ?= 2030-01-01
FMP_MAX          ?=
FMP_KINDS        ?= income-statement,balance-sheet-statement,cash-flow-statement
FMP_PAGES        ?= 50
FMP_MIN_ADV      ?= 500000

.PHONY: prepare-data
prepare-data:                ## Fetch and backfill historical data (resumable)
	-$(DI) fetch-data
	$(DI) fmp backfill-delisted --max-pages $(FMP_PAGES)
	$(DI) fmp backfill-prices --symbols $(FMP_SYMBOLS) --start $(FMP_START) --end $(FMP_END) $(if $(FMP_MAX),--max-symbols $(FMP_MAX),)
	$(DI) fmp build-dead-universe --start $(FMP_START) --end $(FMP_END) --min-adv $(FMP_MIN_ADV) --fetch-prices
	$(DI) fmp backfill-statements --symbols $(FMP_SYMBOLS) --kinds $(FMP_KINDS)
	$(MAKE) snapshot-backfill
	$(DI) fmp validate-cache
	@echo "prepare-data complete. (^VIX auto-fetched on first backtest/precomp build.)"

.PHONY: fmp-catch-up fmp-plan
fmp-plan:                    ## Count due FMP checks offline (latest scored universe)
	$(DI) fmp catch-up --dry-run

fmp-catch-up:                ## Top up due FMP inputs only; resumable, no scoring or trades
	$(DI) fmp catch-up

.PHONY: fmp-status
fmp-status:                  ## Check FMP cache coverage and key status
	$(DI) fmp status

# ── Live trading ──────────────────────────────────────────────────────────────
##@ Live trading

OP_MODE   ?= safe
SKIP_DATA ?=

.PHONY: run
run:                         ##! Live trading (safe mode by default)
	$(DI) run --op-mode $(OP_MODE) $(if $(SKIP_DATA),--skip-data,) $(if $(SKIP_NEWS),--skip-fetch-news,)

# ── Backtesting ───────────────────────────────────────────────────────────────
##@ Backtesting & tuning

ifneq ($(filter backtest tui menu,$(MAKECMDGOALS)),)
  ifeq ($(origin DAYA),command line)
    $(error Unknown DAYA. Use DAYS instead, for example: make backtest DAYS=720)
  endif
endif
DAYS    ?= 365
BT_MODE ?= liquid_universe_full
SCOPE   ?=
COMPARE ?=

.PHONY: backtest
backtest:                    ##! Run a backtest (DAYS=365)
	$(DI) backtest $(DAYS) --mode $(BT_MODE) $(if $(SCOPE),--scope $(SCOPE),) $(if $(COMPARE),--compare,)

# ── Parameter tuning ──────────────────────────────────────────────────────────

OBJ       ?= sharpe
TUNE_DAYS ?= 120
AUTO_DAYS ?= 90
MODE      ?=
PRESET    ?=
APPLY     ?=
LLM       ?=

.PHONY: tune
tune:                        ## Optimize one objective without changing config
	$(DI) tune $(TUNE_DAYS) --objective $(OBJ) $(if $(MODE),--mode $(MODE),) $(if $(SCOPE),--scope $(SCOPE),) $(if $(PRESET),--preset $(PRESET),)

.PHONY: auto-tune
auto-tune:                   ##! Tune and validate (no config changes by default)
	$(DI) auto-tune $(AUTO_DAYS) $(if $(MODE),--mode $(MODE),) \
	  $(if $(PRESET),--scope active_sleeve_compounding --preset $(PRESET),$(if $(SCOPE),--scope $(SCOPE),)) \
	  $(if $(filter 1,$(RESEARCH_ONLY)),--research-only,$(if $(LLM),--apply --llm-review,$(if $(APPLY),--apply,)))

.PHONY: list-presets
list-presets:                ## List presets for auto-tune
	$(DI) list-presets

# ── Research / diagnostics ────────────────────────────────────────────────────
##@ Research / diagnostics

OUTPUT_DIR ?= reports
REGIME ?= neutral

.PHONY: stability
stability:                   ## Parameter stability scan across multiple windows  (research only, no writes)
	$(DI) stability-scan $(if $(MODE),--mode $(MODE),) --output-dir $(OUTPUT_DIR)

.PHONY: interaction-screen
interaction-screen:          ## Test parameter interactions (PROFILE=quick|standard|deep)
	$(DI) interaction-screen --profile $(if $(PROFILE),$(PROFILE),standard) $(if $(MODE),--mode $(MODE),) --output-dir $(OUTPUT_DIR)

.PHONY: auto-tune-all
auto-tune-all:               ## Validate staged tuning (PROFILE=quick|standard|deep, CLUSTERS=...)
	$(DI) auto-tune-all --profile $(if $(PROFILE),$(PROFILE),standard) $(if $(MODE),--mode $(MODE),) $(if $(CLUSTERS),--clusters $(CLUSTERS),)

.PHONY: regime-sizing
regime-sizing:               ## Random-window regime sizing/exposure grid (REGIME=neutral; research only, no writes)
	PYTHONPATH=$(SRC) $(PYTHON) scripts/regime_sizing_random_window.py --regime $(REGIME) --output $(OUTPUT_DIR)/regime_sizing_$(REGIME).csv

.PHONY: report
report:                      ## Print a 90-day backtest report
	$(DI) report --output-dir $(OUTPUT_DIR)

.PHONY: sentiment-shadow
sentiment-shadow:            ## Compare frozen sentiment pairs (offline, read-only; not fills)
	$(DI) sentiment-shadow

.PHONY: regime
regime:                      ## Print current market regime  (live SPY + VIX fetch)
	$(PYTHON) -c "import sys; sys.path.insert(0, '$(SRC)'); from strategy.regimes import RegimeDetector; s = RegimeDetector().detect(); dma = f'{s.spy_vs_200dma_pct:+.2%}' if s.spy_vs_200dma_pct is not None else 'N/A'; print(f'Regime: {s.regime.upper()}  |  Confidence: {s.confidence:.0%}  |  VIX: {s.vix}  |  SPY vs 200DMA: {dma}'); print('Notes:', '  '.join(s.notes) if s.notes else 'none')"

.PHONY: snapshot-info
snapshot-info:               ## Show snapshot store status  (count + date range)
	$(PYTHON) -c "import sys; sys.path.insert(0, '$(SRC)'); from strategy.snapshots import list_snapshots; snaps = list_snapshots(); print(f'{len(snaps)} snapshots  |  {snaps[0][0]}  →  {snaps[-1][0]}' if snaps else 'No snapshots found in data/snapshots/')"

.PHONY: snapshot-backfill
snapshot-backfill:           ## Backfill parquet snapshots from existing agg_data CSVs
	$(PYTHON) -c "import sys; sys.path.insert(0, '$(SRC)'); from strategy.snapshots import backfill_from_csvs; n = backfill_from_csvs(); print(f'Backfilled {n} snapshot(s)')"

.PHONY: ic
ic:                          ## Print IC summary across default horizons  (needs ≥ 2 snapshots)
	$(PYTHON) -c "import sys; sys.path.insert(0, '$(SRC)'); from research.ic_engine import FactorResearchEngine; engine = FactorResearchEngine(); ic = engine.compute_multi_horizon_ic(); summ = engine.compute_ic_summary(ic); print(summ.sort_values(['factor','horizon_days']).to_string(index=False) if not summ.empty else 'Not enough snapshots — need ≥ 2')"

# ── Development ───────────────────────────────────────────────────────────────
##@ Development

.PHONY: check
check: test hygiene          ##! Run tests, lint and architecture checks

# The interpreter version the venv is built with (uv downloads it if missing).
VENV_PYTHON ?= 3.14

.PHONY: venv
venv:                        ## Create or rebuild .venv and install dependencies
	@if [ -d .venv ]; then \
		backup=".venv.broken_$$(date +%Y%m%d_%H%M%S)"; \
		mv .venv "$$backup"; \
		echo "Old .venv moved to $$backup (delete it once the new env works)"; \
	fi
	@if command -v uv >/dev/null 2>&1; then \
		uv venv --python $(VENV_PYTHON) .venv && \
		uv pip install -e ".[ui,dev]" --python .venv/bin/python; \
	else \
		python3 -m venv .venv && \
		.venv/bin/pip install -q -e ".[ui,dev]"; \
	fi
	@.venv/bin/python -c "import pandas, scipy, pyarrow; print('venv OK:', __import__('sys').version.split()[0])"

.PHONY: install
install:                     ## Install / reinstall package in editable mode
	$(PYTHON) -m pip install -e ".[ui,dev]" -q

.PHONY: install-system
install-system:              ## Install editable, bypassing Homebrew protection  (macOS Homebrew Python)
	$(PYTHON) -m pip install -e ".[ui,dev]" --break-system-packages -q

.PHONY: test
test:                        ## Run full test suite
	$(PYTHON) -m pytest tests/ -q

.PHONY: test-watch
test-watch:                  ## Re-run tests on file changes  (requires pytest-watch)
	$(PYTHON) -m ptw tests/ -- -q

.PHONY: lint
lint:                        ## Ruff lint over src/ and tests/  (config from pyproject.toml)
	$(PYTHON) -m ruff check $(SRC)/ tests/

.PHONY: format
format:                      ## Auto-format src/ with ruff
	$(PYTHON) -m ruff format $(SRC)/

.PHONY: type-check
type-check:                  ## MyPy type check  (non-strict; excludes ui/ and util.py)
	$(PYTHON) -m mypy src/core src/backtesting src/strategy src/portfolio src/reporting src/tuning src/config src/execution src/research

.PHONY: dead-code
dead-code:                   ## Vulture dead-code scan  (advisory — review before deleting)
	$(PYTHON) -m vulture src/ vulture_whitelist.py --min-confidence 80

.PHONY: complexity
complexity:                  ## Radon cyclomatic complexity + maintainability index
	$(RADON) cc $(SRC)/ -a -nb --total-average
	$(RADON) mi $(SRC)/ -nb

.PHONY: arch-check
arch-check:                  ## Import-linter layer boundary contracts
	$(LINT_IMPORTS)

.PHONY: pre-commit-install
pre-commit-install:          ## Install pre-commit hooks into .git/hooks
	$(PYTHON) -m pre_commit install

.PHONY: hygiene
hygiene: lint arch-check     ## Run lint and architecture checks only
	@echo "Hygiene checks passed."

# ── Help ──────────────────────────────────────────────────────────────────────

# Keep the default noninteractive and short, even without a working venv.
.DEFAULT_GOAL := overview
.PHONY: overview help
# Mark everyday commands with ##! and reference-only commands with ##.
overview:
	@printf 'Daily Investor\n\n'
	@awk -F ':.*##! ' '/^[a-zA-Z_-]+:.*##! / { printf "  make %-12s %s\n", $$1, $$2 }' $(MAKEFILE_LIST)
	@printf '\n  make help         All commands, options and examples\n'

help:
	@awk 'BEGIN {FS = ":.*##!? "} \
		/^##@/ { printf "\n%s\n", substr($$0, 5); next } \
		/^[a-zA-Z_-]+:.*##!? / { printf "  %-20s %s\n", $$1, $$2 }' $(MAKEFILE_LIST)
	@printf '\nOptions: make <target> VAR=value ...\n'
	@printf '  %-20s %s\n' \
		'fetch-data' 'FORCE_REFRESH=1  REFRESH_ONLY=prices|fundamentals  SKIP_NEWS=1  SKIP_ACCOUNT_DATA=1' \
		'prepare-data' 'FMP_SYMBOLS=current  FMP_START/FMP_END=YYYY-MM-DD  FMP_KINDS=...  FMP_MAX=N' \
		'run' 'OP_MODE=safe|automated|no-sentiment  SKIP_DATA=1  SKIP_NEWS=1' \
		'backtest' 'DAYS=365  SCOPE=active_sleeve_compounding  COMPARE=1' \
		'' 'BT_MODE=liquid_universe_full|walk_forward_price_only_test|current_universe_stress_test' \
		'tune' 'TUNE_DAYS=120  OBJ=sharpe|calmar  MODE=<universe>' \
		'auto-tune' 'AUTO_DAYS=90  PRESET=<see list-presets>  MODE=<universe>  APPLY=1  LLM=1 (implies apply)'
	@printf '\nExamples\n  %s\n' 'make fetch-data SKIP_NEWS=1'
	@printf '  %s\n' 'make backtest DAYS=365 SCOPE=active_sleeve_compounding' \
		'make auto-tune AUTO_DAYS=180 PRESET=active_core_weights'
	@printf '\nCLI: daily-investor --help\n'

# Never prompt in a pipe, CI, cron, or plain mode. Keep make help scriptable.
.PHONY: menu
menu:
	@if [ -t 0 ] && [ -t 1 ] && [ -z "$$CI$$DAILY_INVESTOR_PLAIN" ] && \
	    PYTHONPATH=$(SRC) $(PYTHON) -c 'from cli.run_dashboard import dashboard_enabled; raise SystemExit(not dashboard_enabled())' 2>/dev/null; then \
	    $(MAKE) --no-print-directory tui; \
	else $(MAKE) --no-print-directory help; fi
