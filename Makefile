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
##@ Getting started

# uv can install this interpreter; the fallback uses the local python3.
VENV_PYTHON ?= 3.14

.PHONY: setup
setup:                       ##! Install and verify Daily Investor (start here)
	@sh scripts/setup.sh "$(VENV_PYTHON)"

##@ Dashboard & terminal

.PHONY: ui
ui:                          ##! Open the browser dashboard
	@printf '%s\n' 'Opening the browser dashboard. Press Ctrl+C here to stop it.'
	@$(STREAMLIT) run $(SRC)/ui/streamlit_app.py

.PHONY: tui
tui:                         ##! Choose a backtest or tuning job in the terminal
	@PYTHONPATH=$(SRC) $(PYTHON) -m cli.launcher

# ── Data ──────────────────────────────────────────────────────────────────────
##@ Data  ·  FMP = Financial Modeling Prep

SKIP_NEWS ?=
SKIP_ACCOUNT_DATA ?=
HERMES ?= hermes
TELEGRAM_TARGET ?= telegram

.PHONY: data-status cache-status
data-status:                 ##! Check stored data without going online
	@$(DI) data-status

cache-status: data-status    # alias

export REFRESH_ONLY
.PHONY: fetch-data
fetch-data:                  ##! Refresh data and notify Telegram (no trades)
	@printf '%s\n' 'Refreshing data only. No orders or deposits.'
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
update-outcomes:             ## Measure past decisions using later prices
	@printf '%s\n' 'Checking later prices for recorded decisions. No live scores will change.'
	@$(DI) update-outcomes

.PHONY: backfill-manual
backfill-manual:             ## Preview manual trades from Robinhood or a CSV file
	@printf '%s\n' 'Classifying broker fills against the bot ledgers. Dry run: nothing is written.'
	@$(DI) backfill-manual $(if $(filter command line,$(origin SINCE)),$(if $(SINCE),--since "$(SINCE)",),) $(if $(filter command line,$(origin FROM_CSV)),$(if $(FROM_CSV),--from-csv "$(FROM_CSV)",),) $(if $(filter command line,$(origin BROKER)),$(if $(BROKER),--broker "$(BROKER)",),)

FMP_SYMBOLS      ?= current
FMP_START        ?= 2006-01-01
FMP_END          ?= 2030-01-01
FMP_MAX          ?=
FMP_KINDS        ?= income-statement,balance-sheet-statement,cash-flow-statement
FMP_PAGES        ?= 50
FMP_MIN_ADV      ?= 500000

.PHONY: prepare-data
prepare-data:                ## Download history and rebuild missing snapshots
	@printf '%s\n' 'Historical data build: downloads may take hours. No orders will be placed.'
	@-$(DI) fetch-data
	@$(DI) fmp backfill-delisted --max-pages $(FMP_PAGES)
	@$(DI) fmp backfill-prices --symbols $(FMP_SYMBOLS) --start $(FMP_START) --end $(FMP_END) $(if $(FMP_MAX),--max-symbols $(FMP_MAX),)
	@$(DI) fmp build-dead-universe --start $(FMP_START) --end $(FMP_END) --min-adv $(FMP_MIN_ADV) --fetch-prices
	@$(DI) fmp backfill-statements --symbols $(FMP_SYMBOLS) --kinds $(FMP_KINDS)
	@$(MAKE) --no-print-directory snapshot-backfill
	@$(DI) fmp validate-cache
	@echo "History build finished. Check the validation results above."

.PHONY: fmp-catch-up fmp-plan
fmp-plan:                    ## Preview checks due for scored stocks (offline)
	@$(DI) fmp catch-up --dry-run

fmp-catch-up:                ## Download due FMP updates without trading
	@printf '%s\n' 'Refreshing due FMP data only. No scoring or trading.'
	@$(DI) fmp catch-up

.PHONY: fmp-status
fmp-status:                  ## Show local coverage and whether a key is set
	@$(DI) fmp status

# ── Live trading ──────────────────────────────────────────────────────────────
##@ Live trading  ·  no mode here is a simulation

OP_MODE   ?= safe
SKIP_DATA ?=

.PHONY: run
run:                         ##! Live: real orders and deposits (asks by default)
	@printf '%s\n' 'LIVE TRADING: this run can place real orders and request bank deposits.'
	@printf '%s\n' '$(if $(filter automated,$(OP_MODE)),Automated mode: no approval prompts.,Review all prompts before approving.)'
	@$(DI) run --op-mode $(OP_MODE) $(if $(SKIP_DATA),--skip-data,) $(if $(SKIP_NEWS),--skip-fetch-news,)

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
backtest:                    ##! Simulate the portfolio (default: 365 days)
	@printf '%s\n' 'Backtest only. No orders will be placed.'
	@$(DI) backtest $(DAYS) --mode $(BT_MODE) $(if $(SCOPE),--scope $(SCOPE),) $(if $(COMPARE),--compare,)

# ── Parameter tuning ──────────────────────────────────────────────────────────

OBJ       ?= sharpe
TUNE_DAYS ?= 120
AUTO_DAYS ?= 90
MODE      ?=
PRESET    ?=
APPLY     ?=
LLM       ?=

.PHONY: tune
tune:                        ## Tune one objective without changing settings
	@printf '%s\n' 'Research only: tune one objective. No configuration changes.'
	@$(DI) tune $(TUNE_DAYS) --objective $(OBJ) $(if $(MODE),--mode $(MODE),) $(if $(SCOPE),--scope $(SCOPE),) $(if $(PRESET),--preset $(PRESET),)

# The original variables select the original recipe, even for explicit defaults
# (the job launcher passes PRESET=). Don't let an ambient ARGS launch a campaign.
auto_legacy_vars := AUTO_DAYS MODE PRESET SCOPE RESEARCH_ONLY APPLY LLM
auto_legacy_cli := $(strip $(foreach v,$(auto_legacy_vars),$(if $(filter command,$(origin $(v))),$(v))))
auto_legacy_env := $(strip $(foreach v,$(auto_legacy_vars),$(if $(filter environment,$(origin $(v))),$(v))))

.PHONY: auto-tune
auto-tune:                   ##! Evolution workbench or legacy tuning (research only)
ifeq ($(origin TUNE_DAYS),command line)
	$(error TUNE_DAYS belongs to make tune. Use make auto-tune for maximum eligible history or AUTO_DAYS=N RESEARCH_ONLY=1 for legacy comparison)
else ifeq ($(origin ARGS),command line)
ifneq ($(auto_legacy_cli),)
	$(error Use ARGS for evolution or legacy settings ($(auto_legacy_cli)), not both)
endif
# Pass one literal string: Python splits quoted arguments without executing shell syntax.
	@PYTHONPATH=$(SRC) $(PYTHON) -m cli.evolution --make-args '$(subst ','"'"',$(value ARGS))'
else ifneq ($(strip $(auto_legacy_cli) $(auto_legacy_env)),)
	@printf '%s\n' 'Research only: configuration writes disabled.'
	@$(DI) auto-tune $(AUTO_DAYS) $(if $(MODE),--mode $(MODE),) \
	  $(if $(PRESET),--scope active_sleeve_compounding --preset $(PRESET),$(if $(SCOPE),--scope $(SCOPE),)) \
	  $(if $(filter 1,$(RESEARCH_ONLY)),--research-only,$(if $(APPLY),--apply,$(if $(LLM),--llm-review,)))
else
	@PYTHONPATH=$(SRC) $(PYTHON) -m cli.evolution
endif

.PHONY: list-presets
list-presets:                ## Show which settings each preset can change
	@$(DI) list-presets $(if $(filter 1,$(DETAIL)),,--brief)

# ── Research / diagnostics ────────────────────────────────────────────────────
##@ Research and diagnostics

OUTPUT_DIR ?= reports
REGIME ?= neutral

.PHONY: stability
stability:                   ## Check which settings vary across time windows
	@printf '%s\n' 'Checking settings across time windows. No configuration changes.'
	@$(DI) stability-scan $(if $(MODE),--mode $(MODE),) --output-dir $(OUTPUT_DIR)

.PHONY: interaction-screen
interaction-screen:          ## Test which settings work better together
	@$(DI) interaction-screen --profile $(if $(PROFILE),$(PROFILE),standard) $(if $(MODE),--mode $(MODE),) --output-dir $(OUTPUT_DIR)

.PHONY: auto-tune-all
auto-tune-all:               ## Test groups of settings in stages (can take days)
	@$(DI) auto-tune-all --profile $(if $(PROFILE),$(PROFILE),standard) $(if $(MODE),--mode $(MODE),) $(if $(CLUSTERS),--clusters $(CLUSTERS),)

.PHONY: regime-sizing
regime-sizing:               ## Compare allocations in one market regime
	@PYTHONPATH=$(SRC) $(PYTHON) scripts/regime_sizing_random_window.py --regime $(REGIME) --output $(OUTPUT_DIR)/regime_sizing_$(REGIME).csv

.PHONY: report
report:                      ## Summarize a 90-day simulation
	@$(DI) report --output-dir $(OUTPUT_DIR)

.PHONY: sentiment-shadow
sentiment-shadow:            ## Compare saved sentiment decisions, not trades
	@$(DI) sentiment-shadow

.PHONY: regime
regime:                      ## Check market conditions using live SPY and VIX data
	@PYTHONPATH=$(SRC) $(PYTHON) -m cli.diagnostics $@

.PHONY: snapshot-info
snapshot-info:               ## Show snapshot count and dates
	@PYTHONPATH=$(SRC) $(PYTHON) -m cli.diagnostics $@

.PHONY: snapshot-backfill
snapshot-backfill:           ## Build missing snapshots from scored CSV files
	@PYTHONPATH=$(SRC) $(PYTHON) -m cli.diagnostics $@

.PHONY: ic
ic:                          ## Compare factor ranks with later returns
	@PYTHONPATH=$(SRC) $(PYTHON) -m cli.diagnostics $@

# ── Development ───────────────────────────────────────────────────────────────
##@ Development

.PHONY: check
check: test hygiene          ##! Run tests, code checks and import checks

.PHONY: venv
venv:                        ## Back up .venv and rebuild it from scratch
	@if [ -e .venv ] || [ -L .venv ]; then \
		backup=".venv.broken_$$(date +%Y%m%d_%H%M%S)"; \
		test ! -e "$$backup" && mv .venv "$$backup" || exit 1; \
		echo "Previous environment saved in $$backup"; \
	fi
	@sh scripts/setup.sh "$(VENV_PYTHON)"

.PHONY: install
install:                     ## Install the project in editable mode
	@printf '%s\n' 'Installing Daily Investor in editable mode.'
	@if [ "$(PYTHON)" = .venv/bin/python ] && command -v uv >/dev/null 2>&1; then \
		uv pip install --quiet --python .venv/bin/python -e ".[ui,dev]"; \
	else \
		$(PYTHON) -m pip install -e ".[ui,dev]" -q; \
	fi

.PHONY: install-system
install-system:              ## Install with system package protection bypassed
	@printf '%s\n' 'Installing with system package protection bypassed.'
	@$(PYTHON) -m pip install -e ".[ui,dev]" --break-system-packages -q

.PHONY: test
test:                        ## Run the full test suite
	@printf '%s\n' 'Running the test suite.'
	@$(PYTHON) -m pytest tests/ -q

.PHONY: test-watch
test-watch:                  ## Retest on file changes (requires pytest-watch)
	@printf '%s\n' 'Watching for changes. Press Ctrl+C to stop.'
	@$(PYTHON) -m ptw tests/ -- -q

.PHONY: lint
lint:                        ## Check code and tests with Ruff
	@printf '%s\n' 'Checking source and tests with Ruff.'
	@$(PYTHON) -m ruff check $(SRC)/ tests/

.PHONY: format
format:                      ## Rewrite source formatting with Ruff
	@printf '%s\n' 'Formatting source files in place.'
	@$(PYTHON) -m ruff format $(SRC)/

.PHONY: type-check
type-check:                  ## Check types with mypy (advisory)
	@printf '%s\n' 'Checking Python types in the core packages.'
	@$(PYTHON) -m mypy src/core src/backtesting src/strategy src/portfolio src/reporting src/tuning src/config src/execution src/research

.PHONY: dead-code
dead-code:                   ## Find possibly unused code for review
	@printf '%s\n' 'Potentially unused code. Review each finding before removing it.'
	@$(PYTHON) -m vulture src/ vulture_whitelist.py --min-confidence 80

.PHONY: complexity
complexity:                  ## Show high complexity and low grades (DETAIL=1 for more)
	@printf '%s\n' 'Complexity: A is simplest, F is most complex. F=function, M=method, C=class.'
	@printf '%s\n' '$(if $(filter 1,$(DETAIL)),Grades B to F.,Highest complexity (E and F). Use make complexity DETAIL=1 for grades B to F.)'
	@$(RADON) cc $(SRC)/ -a -n$(if $(filter 1,$(DETAIL)),B,E) --total-average
	@printf '%s\n' 'Maintainability by file: A is easiest to maintain; C needs the most review.'
	@$(RADON) mi $(SRC)/ -n$(if $(filter 1,$(DETAIL)),B,C)

.PHONY: arch-check
arch-check:                  ## Check module import rules
	@printf '%s\n' 'Checking module import rules.'
	@$(LINT_IMPORTS)

.PHONY: pre-commit-install
pre-commit-install:          ## Install Git checks that run before each commit
	@printf '%s\n' 'Installing Git hooks for this checkout.'
	@$(PYTHON) -m pre_commit install

.PHONY: hygiene
hygiene: lint arch-check     ## Run lint and import checks without tests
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
	@printf '\nOptions  ·  make <command> NAME=value\n'
	@printf '  %-19s %s\n' \
		'fetch-data' 'SKIP_NEWS=1  SKIP_ACCOUNT_DATA=1  FORCE_REFRESH=1' \
		'' 'REFRESH_ONLY=prices|fundamentals' \
		'backfill-manual' 'SINCE=YYYY-MM-DD  FROM_CSV=fills.csv  BROKER=name' \
		'prepare-data' 'FMP_SYMBOLS=current  FMP_MAX=N  FMP_KINDS=...' \
		'' 'FMP_START and FMP_END use YYYY-MM-DD' \
		'run' 'OP_MODE=safe|automated|no-sentiment' \
		'' 'Automated mode skips approval prompts.' \
		'' 'SKIP_DATA=1 or SKIP_NEWS=1 still allows trades.' \
		'backtest' 'DAYS=365  SCOPE=active_sleeve_compounding  COMPARE=1' \
		'' 'BT_MODE: liquid_universe_full (default),' \
		'' 'walk_forward_price_only_test, current_universe_stress_test' \
		'tune' 'TUNE_DAYS=120  OBJ=sharpe|calmar' \
		'auto-tune' 'Bare: interactive evolution; help in pipes and CI.' \
		'' 'ARGS="--help" for headless commands (JSON output)' \
		'auto-tune (legacy)' 'AUTO_DAYS=90  RESEARCH_ONLY=1 blocks config writes' \
		'' 'LLM=1 is advisory only. APPLY=1 is rejected.' \
		'tune / legacy' 'PRESET=name (make list-presets)  MODE=universe' \
		'list-presets' 'DETAIL=1 shows full descriptions and caveats' \
		'interaction-screen' 'PROFILE=quick|standard|deep' \
		'auto-tune-all' 'PROFILE=quick|standard|deep  CLUSTERS=name,name' \
		'regime-sizing' 'REGIME=neutral|bullish|defensive'
	@printf '\nExamples\n  %s\n' 'make fetch-data SKIP_NEWS=1'
	@printf '  %s\n' 'make backtest DAYS=365 SCOPE=active_sleeve_compounding' \
		'make auto-tune ARGS="plan --preset quick"' \
		'make auto-tune ARGS="archive list"' \
		'make auto-tune RESEARCH_ONLY=1 PRESET=active_core_weights'
	@printf '\nFull CLI reference: .venv/bin/daily-investor --help\n'

# Never prompt in a pipe, CI, cron, or plain mode. Keep make help scriptable.
.PHONY: menu
menu:
	@if [ -t 0 ] && [ -t 1 ] && [ -z "$$CI$$DAILY_INVESTOR_PLAIN" ] && \
	    PYTHONPATH=$(SRC) $(PYTHON) -c 'from cli.run_dashboard import dashboard_enabled; raise SystemExit(not dashboard_enabled())' 2>/dev/null; then \
	    $(MAKE) --no-print-directory tui; \
	else $(MAKE) --no-print-directory help; fi