# Daily Investor

Daily Investor is a Python toolkit for researching and running a portfolio of ETFs
and individual stocks. It ranks stocks on value, quality, income and momentum, then
lets you test the strategy against a benchmark. You can measure the stock picks
separately from the ETF allocation, so a strong ETF return doesn't hide weak picks.

**Research doesn't require a brokerage account.** Robinhood is the only live broker
currently connected. The in-memory `PaperBroker` is for development, not a mode you
can select with `make run`.

[Getting started](#getting-started) · [Research](docs/research.md) · [Data and operations](docs/operations.md) · [Contributing](#contributing)

## Getting started

You'll need Git, Make and either `uv` or Python 3.10+ with `venv` and `pip`.

```bash
git clone https://github.com/lukaselsrode/daily_investor.git
cd daily_investor
make setup
make ui
```

`make setup` creates or reuses `.venv`, installs the CLI, dashboard and development
tools, and checks the installation. No activation or account is required. It may
download Python and packages, but it doesn't fetch market data or change `.env`.

Run `make` for the short menu or `make data-status` to inspect local files.
An empty inventory is normal on first use. To rebuild a broken environment,
`make venv` moves the old one aside first.

## Try a backtest

1. **Get data.** If you don't already have local data, run
   `.venv/bin/daily-investor fetch-data --skip-account-data`. This contacts data
   providers but skips broker login and preserves existing holdings and dividend
   files. It doesn't place orders. See [data setup](docs/operations.md#first-refresh)
   for provider keys, historical coverage and refresh options.
2. **Choose a question.** Run `make tui` to preview a research command, or use
   `make backtest DAYS=365` to simulate the whole portfolio.
3. **Isolate the stock picks.** Repeat with
   `make backtest DAYS=365 SCOPE=active_sleeve_compounding`. Compare the
   contribution-adjusted returns, drawdown and trade count. Check the data and
   date range before interpreting a difference. [How to read a backtest →](docs/research.md#reading-results)

## Everyday commands

| I want to… | Command |
| --- | --- |
| Explore holdings, factors and validation in a browser | `make ui` |
| Choose a backtest or tuning job in the terminal | `make tui` |
| Refresh data and attempt Telegram notifications via Hermes | `make fetch-data` |
| Compare tuning candidates without applying changes | `make auto-tune RESEARCH_ONLY=1` |
| Run tests, lint and architecture checks | `make check` |
| See the Make reference or the full CLI | `make help` or `.venv/bin/daily-investor --help` |

> [!WARNING]
> **`make run` is live, including in `safe` mode.** It can request a bank deposit
> and place real orders. Safe mode asks for confirmation; it is not a simulation.
> Neither `SKIP_DATA=1` nor `OP_MODE=no-sentiment` disables trading.
> Read [live execution](docs/operations.md#live-execution) before using it.

## Contributing

Contributions are welcome, from a clearer error message to a new
[market-data source](CONTRIBUTING.md#adding-a-data-source). A good first contribution
is a test that reproduces an edge case without credentials.

Interested in **supporting another broker**? Start with a read-only account fixture
and a test for how it maps to the portfolio. Order submission and bank transfers
are separate decisions. See [adding a broker](CONTRIBUTING.md#adding-a-broker)
for the existing interface, Robinhood dependencies and review criteria.

Read the [contributor guide](CONTRIBUTING.md) for setup, tests and pull requests,
and the [architecture contract](AGENTS.md) for module boundaries and strategy validation.

## Security and license

Keep `.env`, account data, logs and run reports private. Use synthetic examples
in issues and pull requests. This project is for research and education, not
financial advice. Simulated results do not guarantee future performance.

License: MIT.
