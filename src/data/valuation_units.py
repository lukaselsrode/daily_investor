"""data/valuation_units.py — unit contract for price-over-statement valuation ratios.

Every research path that divides a LISTING price by a STATEMENT value (PE = price /
TTM EPS, PB = price x shares / book) goes through this module: the vectorized PIT
panels (backtesting.pit_precompute), the scalar as-of helper (data.pit_fundamentals)
and the historical snapshot fill (data.fundamental_features.add_valuation_ratios_asof).
The live pipeline takes PE/PB from the broker and never comes here.

The contract
------------
* Quote side: the cached close of the US listing, in LISTING_CURRENCY (USD) per listed
  unit (share or ADS).
* Statement side: `epsDiluted` and `totalStockholdersEquity` are in the statement row's
  own `reportedCurrency`. The code is read per ROW (per vintage): 129 cached filers change
  reporting currency over time, so it is never a per-symbol constant.
* A ratio is GROUNDED only when every statement row feeding it is in LISTING_CURRENCY:
  all rows of the TTM EPS window for PE, the latest balance row for PB. Then numerator
  and denominator share a currency and the ratio is used unchanged (bit-identical to the
  pre-contract value).
* Anything else is UNGROUNDED and the ratio is unavailable (NaN) with a counted reason.
  There is deliberately NO conversion here: the local cache holds no dated FX history and
  no ADR share-basis table (see CONVERSION_REQUIREMENTS). No rate is guessed, no current
  rate is back-filled, no ADS ratio is assumed, and a missing code is never read as USD.
* Conversion, when the data exists, must follow: rate direction = units of reporting
  currency per 1 LISTING_CURRENCY (USD value = local value / rate); the rate is the last
  one observed STRICTLY BEFORE the decision date and no older than
  FX_MAX_STALENESS_DAYS; statements by filing date as today; flows (EPS) at the rate of
  each fiscal period, stocks (book) at the balance-sheet date; the per-share basis is
  restated to the listed unit with the depositary ratio in force on the decision date.
* The SIGN of a single-currency TTM EPS does not depend on its currency, so a loss-making
  foreign filer keeps the negative-EPS marker the scorers key their penalty on. The
  magnitude is not carried: NEGATIVE_EPS_PE is a marker, not a ratio.
* Same-currency statement ratios (margins, ROE, leverage, accruals, dividend coverage)
  and the dividend yield (the dividend cache is in listing currency per listed unit) are
  outside this contract and unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LISTING_CURRENCY = "USD"

# Reason codes, one per derived cell. Kept as small ints so they travel through the
# numeric timeline frames and the worker pickles unchanged.
UNIT_OK = 0
UNIT_FOREIGN_CURRENCY = 1  # every row in ONE reporting currency that is not the listing's
UNIT_UNKNOWN_CURRENCY = 2  # a row with a missing/blank/malformed code, or no code column
UNIT_MIXED_CURRENCY = 3  # the rows feeding the cell span more than one currency
UNIT_REASONS = {
    UNIT_OK: "grounded_listing_currency",
    UNIT_FOREIGN_CURRENCY: "foreign_reporting_currency_no_fx",
    UNIT_UNKNOWN_CURRENCY: "unknown_reporting_currency",
    UNIT_MIXED_CURRENCY: "mixed_reporting_currencies",
}

# Marker PE for an ungrounded cell whose single-currency TTM EPS is negative.
NEGATIVE_EPS_PE = -1.0

# Staleness limit a future FX series must honour (calendar days before the decision date).
FX_MAX_STALENESS_DAYS = 7

# What a full conversion needs and the local cache does not have.
CONVERSION_REQUIREMENTS = {
    "fx": ("pair", "date", "rate_local_per_usd", "source"),
    "share_basis": ("symbol", "effective_date", "ordinary_shares_per_listed_unit", "source"),
}


def currency_ids(codes) -> np.ndarray:
    """Stable numeric id per ISO-4217 code (base-27 of its letters); 0.0 = unknown.

    Numeric so the per-filing rolling windows can carry it. Anything that is not exactly
    three ASCII letters after trimming is unknown: never a default currency.
    """
    out = np.zeros(len(codes), dtype=float)
    for i, code in enumerate(codes):
        if not isinstance(code, str):
            continue
        text = code.strip().upper()
        if len(text) == 3 and text.isascii() and text.isalpha():
            a, b, c = (ord(ch) - 64 for ch in text)
            out[i] = float((a * 27 + b) * 27 + c)
    return out


LISTING_CURRENCY_ID = float(currency_ids([LISTING_CURRENCY])[0])


def unit_reasons(lowest, highest) -> np.ndarray:
    """Reason code per cell from the lowest and highest currency id among its rows."""
    lo = np.asarray(lowest, dtype=float)
    hi = np.asarray(highest, dtype=float)
    known = np.isfinite(lo) & np.isfinite(hi) & (lo > 0)
    out = np.full(lo.shape, UNIT_UNKNOWN_CURRENCY, dtype=np.int8)
    out[known & (lo != hi)] = UNIT_MIXED_CURRENCY
    out[known & (lo == hi)] = UNIT_FOREIGN_CURRENCY
    out[known & (lo == hi) & (lo == LISTING_CURRENCY_ID)] = UNIT_OK
    return out


def reasons_or_unknown(values, shape) -> np.ndarray:
    """Reason codes from a timeline column that may be absent (absent = unknown)."""
    if values is None:
        return np.full(shape, UNIT_UNKNOWN_CURRENCY, dtype=np.int8)
    numeric = pd.to_numeric(pd.Series(np.asarray(values).ravel()), errors="coerce")
    codes = numeric.where(numeric.isin(list(UNIT_REASONS)), UNIT_UNKNOWN_CURRENCY)
    return codes.to_numpy(dtype=np.int8).reshape(shape)


def grounded(values, reasons) -> np.ndarray:
    """`values` where the unit is grounded, NaN elsewhere."""
    return np.where(np.asarray(reasons) == UNIT_OK, np.asarray(values, dtype=float), np.nan)


def loss_marker(ttm_eps, reasons) -> np.ndarray:
    """True where an UNGROUNDED cell still has a currency-invariant negative EPS sign."""
    eps = np.asarray(ttm_eps, dtype=float)
    return (np.asarray(reasons) == UNIT_FOREIGN_CURRENCY) & np.isfinite(eps) & (eps < 0)


def reason_counts(reasons, present) -> dict[str, int]:
    """Cells per reason among those whose statement input is present."""
    codes = np.asarray(reasons)[np.asarray(present, dtype=bool)]
    return {name: int((codes == code).sum()) for code, name in UNIT_REASONS.items()}
