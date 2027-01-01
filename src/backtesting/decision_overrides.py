"""Scoped strategy inputs only. Never replace global config in a worker."""

from contextlib import contextmanager
from contextvars import ContextVar

_settings = ContextVar("decision_overrides", default=None)


@contextmanager
def overrides(extras):
    grouped = {}
    for path, value in extras.items():
        section, field = path.split(".", 1)
        grouped.setdefault(section, {})[field] = value
    token = _settings.set(grouped)
    try:
        yield
    finally:
        _settings.reset(token)


def decisions(section, base):
    current = _settings.get()
    if not current or section not in current:
        return base
    return {**base, **current[section]}
