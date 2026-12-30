"""
backtesting/results.py — BacktestResult: rich report wrapping BacktestReport.
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import BacktestReport


@dataclass
class BacktestResult:
    """Extended result container returned by BacktestEngine."""

    report: BacktestReport
    n_days: int
    mode: str
    dates: tuple[str, ...] = ()
    benchmark: str = "Benchmark"

    @property
    def total_return(self) -> float:
        return self.report.train_result.total_return

    @property
    def excess_return(self) -> float:
        return self.report.excess_return

    @property
    def sharpe(self) -> float:
        return self.report.train_result.sharpe

    @property
    def max_drawdown(self) -> float:
        return self.report.train_result.max_drawdown

    @property
    def universe_size(self) -> int:
        return self.report.n_symbols

    @property
    def benchmark_return(self) -> float:
        return self.report.benchmark_return

    def summary_dict(self) -> dict:
        return {
            "n_days": self.n_days,
            "mode": self.mode,
            "total_return": f"{self.total_return:+.1%}",
            "benchmark_return": f"{self.benchmark_return:+.1%}",
            "excess_return": f"{self.excess_return:+.1%}",
            "sharpe": f"{self.sharpe:.3f}",
            "calmar": f"{self.report.train_result.calmar:.3f}",
            "max_drawdown": f"{self.max_drawdown:.1%}",
            "trades": self.report.train_result.trades_made,
            "buy_count": self.report.train_result.buy_count,
            "repeat_buy_count": self.report.train_result.repeat_buy_count,
            "universe_size": self.universe_size,
        }

    def __str__(self) -> str:
        d = self.summary_dict()
        return (
            f"BacktestResult({self.n_days}d {self.mode}): "
            f"ret={d['total_return']} vs {d['benchmark_return']} "
            f"sharpe={d['sharpe']} calmar={d['calmar']} dd={d['max_drawdown']} "
            f"trades={d['trades']} stock_buys={d['buy_count']} repeat_adds={d['repeat_buy_count']}"
        )
