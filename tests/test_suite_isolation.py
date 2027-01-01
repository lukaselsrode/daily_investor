"""D16 — the suite-wide guard of conftest.py: no network, no real FMP cache, no write to data/."""

import os
import socket
from pathlib import Path

import pytest

from core.paths import DATA_DIRECTORY

_HOST = "financialmodelingprep.com"


def test_remote_connections_are_refused_and_recorded(isolation):
    """Names and literal addresses; cleared here, or the guard would fail this very test."""
    with pytest.raises(OSError, match="tests are offline"):
        socket.getaddrinfo(_HOST, 443)
    with socket.socket() as s, pytest.raises(OSError, match="tests are offline"):
        s.connect(("192.0.2.1", 443))
    with socket.socket() as s, pytest.raises(OSError, match="tests are offline"):
        s.connect_ex(("192.0.2.1", 443))
    assert isolation[0] == [_HOST, "192.0.2.1", "192.0.2.1"]
    isolation[0].clear()


def test_libcurl_is_refused(isolation):
    requests = pytest.importorskip("curl_cffi.requests")
    with pytest.raises(OSError, match="tests are offline"):
        requests.get(f"https://{_HOST}")
    isolation[0].clear()


def test_local_connections_still_work():
    with socket.create_server(("127.0.0.1", 0)) as server:
        with socket.create_connection(server.getsockname(), timeout=5):
            pass


def test_the_fmp_cache_is_a_temporary_directory():
    from data import fmp_client as fmp

    root = Path(os.environ["FMP_CACHE_DIR"])
    assert root.name.startswith("daily_investor_test_cache_")
    assert Path(DATA_DIRECTORY) not in root.parents
    for path in (fmp._PRICE_DIR, fmp._STMT_DIR, fmp._META_DIR, fmp._QUOTA_PATH):
        assert root in Path(path).parents


def test_a_write_into_data_is_recorded(isolation):
    path = Path(DATA_DIRECTORY) / "_isolation_probe"
    path.write_text("x")
    path.unlink()
    assert len(isolation[1]) == 2
    isolation[1].clear()
