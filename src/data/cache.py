"""
data/cache.py — DataCache: filesystem-backed CSV cache.

Module-level functions (store_data_as_csv, read_data_as_pd) are the canonical
implementations.
"""

from __future__ import annotations

import csv
import datetime
import json
import logging
import os
import tempfile
import time

import pandas as pd

from core.paths import DATA_DIRECTORY

logger = logging.getLogger(__name__)

# The absolute floor cannot see a PARTIAL collapse: a failed catalog fetch fell
# back to the Wikipedia index names and ~900-row frames entered a ~6,200-row
# history (2026-11-11, 2026-12-03). A frame must also hold at least this share
# of the previous stored snapshot's rows. Legitimate universe changes move the
# count by a few percent a day, never by 40%.
MIN_SNAPSHOT_ROW_RATIO = 0.60


def _dated_filename(dataset: str) -> str:
    dt_str = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M")
    return os.path.join(DATA_DIRECTORY, f"{dataset}_{dt_str}.csv")


def store_data_as_csv(
    dataset: str,
    schema: list[str],
    data: list[list] | pd.DataFrame,
) -> None:
    filename = _dated_filename(dataset)

    is_frame = isinstance(data, pd.DataFrame)
    if not is_frame:
        if not data:
            logger.warning("store_data_as_csv called with empty data for %s", dataset)
            return
        if len(schema) != len(data[0]):
            raise ValueError(f"Schema length {len(schema)} != data row length {len(data[0])}")
        if not all(len(row) == len(schema) for row in data):
            raise ValueError("Mismatched row lengths in data")

    # Refresh stages can be reading the previous copy in parallel. Make a CSV
    # visible only after it is complete; if serialization fails, keep the old one.
    with tempfile.NamedTemporaryFile(
        mode="w", dir=os.path.dirname(filename), prefix=f".{dataset}-", suffix=".tmp",
        newline="", encoding="utf-8", delete=False,
    ) as handle:
        temporary = handle.name
        try:
            if is_frame:
                data.to_csv(handle, index=False)
            else:
                writer = csv.writer(handle)
                writer.writerow(schema)
                writer.writerows(data)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, filename)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    logger.info("Stored %s → %s", dataset, filename)


# pandas' default missing-value tokens MINUS the bare "NA": the universe contains
# the real ticker "NA" (Nano Labs), which the default parser silently turns into
# float NaN on every cached read — crashing sorted() over the symbol set with
# "'<' not supported between instances of 'float' and 'str'" and corrupting any
# symbol-keyed merge. Our own CSVs (pandas to_csv / csv.writer) always write
# missing values as the empty string, never the token "NA", so dropping it from
# the NaN list cannot mask genuine missing data.
_NA_TOKENS = [
    "",
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NULL",
    "NaN",
    "None",
    "n/a",
    "nan",
    "null",
]

def read_data_as_pd(dataset: str) -> pd.DataFrame | None:
    """Return the most-recent matching CSV for dataset, or None if not found."""
    try:
        files = sorted(os.listdir(DATA_DIRECTORY))
    except FileNotFoundError:
        return None

    matches = [f for f in files if dataset in f and f.endswith(".csv")]
    if not matches:
        logger.debug("No CSV found for dataset '%s' in %s", dataset, DATA_DIRECTORY)
        return None

    path = os.path.join(DATA_DIRECTORY, matches[-1])
    logger.debug("Using %s as %s data", matches[-1], dataset)
    return pd.read_csv(path, keep_default_na=False, na_values=_NA_TOKENS)


def read_recent_data_as_pd(dataset: str, max_age_hours: float) -> pd.DataFrame | None:
    """Return the most-recent dataset CSV iff it is younger than ``max_age_hours``.

    Filenames are produced by ``_dated_filename`` as ``{dataset}_{YYYY_MM_DD_HH_MM}.csv``;
    the embedded timestamp is the scrape time, so age is measured from it (no reliance on
    filesystem mtime). Used to skip slow refetches within a freshness window (e.g. news).
    Returns None if no matching CSV exists or its timestamp can't be parsed.
    """
    try:
        files = sorted(os.listdir(DATA_DIRECTORY))
    except FileNotFoundError:
        return None

    suffix = ".csv"
    prefix = f"{dataset}_"
    matches = [f for f in files if f.startswith(prefix) and f.endswith(suffix)]
    if not matches:
        return None

    newest = matches[-1]
    stamp = newest[len(prefix) : -len(suffix)]
    try:
        scraped_at = datetime.datetime.strptime(stamp, "%Y_%m_%d_%H_%M")
    except ValueError:
        return None

    age_hours = (datetime.datetime.now() - scraped_at).total_seconds() / 3600.0
    if age_hours > max_age_hours:
        return None

    path = os.path.join(DATA_DIRECTORY, newest)
    logger.debug("Using recent cached %s (%.1fh old): %s", dataset, age_hours, newest)
    return pd.read_csv(path, keep_default_na=False, na_values=_NA_TOKENS)


def _json_cache_path(name: str) -> str:
    return os.path.join(DATA_DIRECTORY, f"{name}.json")


def store_json_cache(name: str, payload: object) -> None:
    """Persist a small JSON-serialisable value as data/<name>.json, stamped with
    the time it was fetched. Written to a temp file and renamed, so a reader never
    sees half a file. Failures are logged, never raised: a cache is optional."""
    path = _json_cache_path(name)
    tmp = f"{path}.tmp"
    try:
        os.makedirs(DATA_DIRECTORY, exist_ok=True)
        with open(tmp, "w") as f:
            json.dump({"fetched_at": time.time(), "payload": payload}, f)
        os.replace(tmp, path)
    except Exception as exc:
        logger.warning("Could not store %s cache: %s", name, exc)


def read_json_cache(name: str, max_age_hours: float) -> object | None:
    """The value stored by ``store_json_cache`` iff it is younger than
    ``max_age_hours``; None when absent, unreadable, too old, or stamped in the
    future (a clock change must not make a cache immortal)."""
    if max_age_hours <= 0:
        return None
    try:
        with open(_json_cache_path(name)) as f:
            doc = json.load(f)
        age_hours = (time.time() - float(doc["fetched_at"])) / 3600.0
    except Exception:
        return None
    if not 0 <= age_hours <= max_age_hours:
        return None
    return doc.get("payload")
