# Contributing to Daily Investor

[README](README.md) · [Architecture contract](AGENTS.md) · [Research guide](docs/research.md) · [Operations guide](docs/operations.md)

You can work on scoring, charts, simulations and broker contracts without a
Robinhood account. **Don't use a live order or deposit to test a contribution.**

## Local setup

Fork the repository, clone your fork and create a branch for one change. From the
repository root, with Make and Python 3.10+ or `uv` available:

```bash
make setup                        # install dependencies and verify the setup
make data-status                  # offline; an empty cache is fine
.venv/bin/python -m pytest -q tests/test_execution.py
make check                        # full suite, Ruff and import boundaries
```

Use `make test` or `make hygiene` to repeat just one gate. `make type-check` is
advisory. If you edit the menu, run `make` and `make help` and inspect the recipe
with `make -n <target>` before running anything with side effects.

## Where a change belongs

| Change | Start here | What to verify |
| --- | --- | --- |
| Data provider or cache | [data](src/data/) | Missing, stale and partial responses; preserve the last good data. |
| Factor or regime | [strategy](src/strategy/) | Only use information available on the decision date. Check both scoring and simulation. |
| Allocation, exits or limits | [portfolio](src/portfolio/) | Cash and shares reconcile, including partial exits and rejected orders. |
| Simulation or tuning | [backtesting](src/backtesting/) and [tuning](src/tuning/) | Reuse `BacktestEngine`; compare on identical data and windows. |
| Broker integration | [execution](src/execution/) | Normalize provider responses and test failures without network calls. |
| Interface | [CLI](src/cli/) or [dashboard](src/ui/) | Delegate to the domain code. Don't put scoring or execution rules in a view. |

Read [AGENTS.md](AGENTS.md) before changing boundaries. Keep exploratory work in
[research](src/research/) read-only. Don't include production config changes in a
refactor. For a strategy proposal, report the incumbent, data coverage, fees,
windows and a disjoint holdout. Separate stock selection from whole-portfolio
results and follow the promotion criteria in the architecture contract.

## Adding a data source

If the goal is to research a new universe or get prices from another provider,
you don't need a trading adapter. Start with one dataset in `src/data/`, keep the
provider client separate from scoring, and document symbol mapping, units, time
zone, adjustment basis and the date each observation became available. For
example, a filing's quarter end is not the date an investor could read it.

Use [provider tests](tests/test_incremental_providers.py) as a starting point.
Cover an empty response, stale data, rate limiting and a revised historical bar.
Demonstrate that an offline read makes no provider calls and that a failed refresh
doesn't overwrite usable history. Explain how to opt in and which existing data
can be reused. No new broker credentials should be needed for an unrelated feed.

## Adding a broker

**What works today:** [PortfolioManager](src/portfolio/manager.py) accepts a
[BrokerAdapter](src/execution/base.py). [RobinhoodBroker](src/execution/robinhood.py)
implements the live path. [PaperBroker](src/execution/paper.py) uses in-memory
cash, holdings and a supplied price function. It doesn't simulate a provider's
order queue, authentication or settlement.

**What still needs work:** [startup](src/main.py) constructs `RobinhoodBroker`
directly. Login, dividends, funding and end-of-run reconciliation go beyond the
base adapter. Some [market data](src/data/market.py), [fundamentals](src/data/fundamentals.py)
and [exposure views](src/ui/components/exposure.py) also use Robinhood directly.
Implementing the abstract methods alone will not switch the application to another
broker. There is no broker-selection flag today.

### A first pull request: read-only account data

1. Open an issue describing the provider, account types, authentication, supported
   operations and test environment. Say which features will remain unavailable.
2. Use synthetic fixtures for cash, holdings, portfolio value and open orders.
   Normalize amounts, quantities, symbols and timestamps at the provider boundary.
   Distinguish an empty account from an unavailable account. For example, a timeout
   must not replace the last valid holdings snapshot with an empty one.
3. Test the mapping against the expectations in [the execution tests](tests/test_execution.py).
   Keep the provider client replaceable by a fake. Don't add credentials, require a
   provider login at import time or change the default broker.

A small example of the existing contract, runnable from the repository root:

```python
from execution.paper import PaperBroker

broker = PaperBroker(starting_cash=100.0, price_lookup=lambda symbol: 20.0)
result = broker.buy_fractional("DEMO", amount=30.0)
assert result.state == "filled" and result.quantity == 1.5
assert broker.get_cash() == 70.0
```

Run this in `.venv/bin/python` after `make setup`. The example changes only the
in-memory portfolio. A provider may acknowledge an order long before it fills.

### Later pull requests: execution and integration

- Implement `buy_fractional` in **dollars**, `buy_whole` and `sell` in **shares**.
  Return `OrderResult` with the provider order ID and observed state. Reject
  unsupported operations explicitly; don't silently round to a different trade.
- Test rejected, pending, partially filled, filled and cancelled orders. Simulate a
  timeout after submission: reconcile with the broker rather than submitting again.
  See [order observation](src/execution/order_observer.py) and [live guard tests](tests/test_live_execution_guards.py).
- Propose explicit broker and account selection at startup. Unknown settings must
  stop the run, not fall back to another live account. Keep provider-specific SDKs
  out of portfolio logic. Review market data and order execution separately.
- Keep funding disabled unless separately designed, tested and reviewed. A broker
  with order support need not support deposits. Document the capability matrix and
  demonstrate the full flow with fakes or a provider sandbox before proposing live use.

## Before opening a pull request

- Explain the problem and show a minimal reproduction or before/after example.
- Add a regression test, run `make check`, and report skips or known failures.
- Update the relevant guide. For command changes, keep `Makefile`, CLI help,
  README examples and dispatch tests consistent.
- Review `git diff` and `git status --short`. Keep `.env`, tokens, session files,
  real account identifiers, reports and private data out of patches and screenshots.
- Call out changes to permissions, external requests, configuration writes or
  financial side effects. Report suspected credential leaks privately, not in a public issue.
