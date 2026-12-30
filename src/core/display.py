"""Plain-text labels shared by offline, interactive and saved reports."""

from math import isfinite

_SOURCE_NAMES = {
    "FMP balance-sheet-statement": "FMP balance sheets",
    "FMP cash-flow-statement": "FMP cash flow",
    "FMP grades-consensus": "FMP analyst ratings",
    "FMP income-statement": "FMP income statements",
    "News (tail)": "News (lower priority)",
    "Yahoo stored histories": "Yahoo price history",
}


def source_name(key: str) -> str:
    return _SOURCE_NAMES.get(key, key)


def format_age(hours: float | None) -> str:
    """Use the two largest useful units, without rounding across a day boundary."""
    if hours is None or not isfinite(hours) or hours < 0:
        return "unknown"
    if hours == 0:
        return "today"  # Some sources only record a date.
    if hours < 1 / 60:
        return "<1 min"
    if hours < 1:
        return f"{int(hours * 60)} min"
    if hours < 24:
        whole, minutes = divmod(int(hours * 60), 60)
        return f"{whole} hr" + (f" {minutes} min" if minutes else "")
    days, remainder = divmod(int(hours), 24)
    label = "1 day" if days == 1 else f"{days} days"
    return label + (f" {remainder} hr" if remainder else "")


def elapsed(seconds: float) -> str:
    """Format work durations separately from date-only cache ages."""
    if seconds < 0 or not isfinite(seconds):
        return "unknown"
    if seconds < 60:
        if seconds < 0.1 and seconds:
            return "<0.1 sec"
        return f"{seconds:.1f} sec"
    if seconds < 3600:
        minutes, rest = divmod(int(seconds), 60)
        return f"{minutes} min" + (f" {rest} sec" if rest else "")
    return format_age(seconds / 3600)
