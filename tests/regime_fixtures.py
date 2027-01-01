"""Shared VIX series for synthetic markets (D14)."""

import numpy as np


def vix_for_falling_spy(bench: np.ndarray) -> np.ndarray:
    """VIX 35 where SPY sits 5% under its 200-day mean, else 12.

    "Defensive" needs a VIX spike, in the simulator as in live. Fixtures that build a
    defensive stretch out of a falling SPY attach this to label exactly the days they mean.
    """
    bench = np.asarray(bench, dtype=float)
    mean = np.array([bench[max(0, d - 199) : d + 1].mean() for d in range(len(bench))])
    fall = (np.arange(len(bench)) >= 200) & (bench < 0.95 * mean)
    return np.where(fall, 35.0, 12.0)
