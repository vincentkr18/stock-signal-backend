"""Derived-result cache tests.

The performance win is easy; the safety property is the part worth testing.
§5 requires that the app never presents stale data as current, so these focus
on *invalidation* — a cache that serves numbers contradicting the database is
worse than no cache at all.
"""

from __future__ import annotations

import threading
import time

import pytest

from app.db import database
from app.services import cache, data_fetch, holdings, indicators, signal_engine


@pytest.fixture(autouse=True)
def _fresh():
    cache.reset()
    yield
    cache.reset()


# ---------------------------------------------------------------------------
# Core behaviour
# ---------------------------------------------------------------------------

def test_second_call_does_not_recompute():
    calls = []

    def compute():
        calls.append(1)
        return "value"

    assert cache.get_or_compute("k", compute) == "value"
    assert cache.get_or_compute("k", compute) == "value"
    assert len(calls) == 1


def test_distinct_keys_do_not_collide():
    assert cache.get_or_compute("a", lambda: 1) == 1
    assert cache.get_or_compute("b", lambda: 2) == 2
    assert cache.get_or_compute("a", lambda: 99) == 1


def test_entry_expires_after_its_ttl():
    calls = []

    def compute():
        calls.append(1)
        return len(calls)

    assert cache.get_or_compute("k", compute, ttl=0.05) == 1
    time.sleep(0.08)
    assert cache.get_or_compute("k", compute, ttl=0.05) == 2


def test_default_ttl_is_six_hours():
    assert cache.DEFAULT_TTL_SECONDS == 6 * 60 * 60


# ---------------------------------------------------------------------------
# Invalidation — the safety property
# ---------------------------------------------------------------------------

def test_version_bump_invalidates_everything():
    """A TTL alone cannot keep the §5 promise: new prices can land one second
    after a value is cached, and a 6h entry would then be wrong for 5h59m."""
    calls = []

    def compute():
        calls.append(1)
        return len(calls)

    assert cache.get_or_compute("k", compute) == 1
    cache.bump_version()
    assert cache.get_or_compute("k", compute) == 2


def test_result_computed_against_superseded_data_is_discarded():
    """If prices change *while* a value is being computed, that value describes
    data that is already out of date and must not be stored."""
    def compute():
        cache.bump_version()  # a refresh lands mid-computation
        return "stale"

    assert cache.get_or_compute("k", compute) == "stale"  # caller still served
    # ...but nothing was cached, so the next call recomputes.
    assert cache.get_or_compute("k", lambda: "fresh") == "fresh"


def test_storing_prices_bumps_the_version(conn, ohlcv):
    """store_prices() is the single chokepoint every write path goes through —
    manual refresh, the scheduler, and indicator recomputation alike."""
    ticker_id = database.ensure_ticker(conn, "TEST")
    before = cache.get_version()
    data_fetch.store_prices(conn, ticker_id, indicators.compute_all(ohlcv))
    assert cache.get_version() > before


def test_refreshed_prices_change_the_cached_holding(conn, ohlcv):
    """End-to-end: the value a user sees must follow the database.

    Without version-based invalidation this returns the pre-refresh price for
    up to six hours, which is exactly the failure §5 exists to prevent.
    """
    ticker_id = database.ensure_ticker(conn, "TEST")
    enriched = indicators.compute_all(ohlcv)
    data_fetch.store_prices(conn, ticker_id, enriched)
    conn.execute(
        """INSERT INTO holdings (ticker_id, buy_date, buy_price, shares)
           VALUES (?, ?, ?, ?)""",
        (ticker_id, enriched.index[0].strftime("%Y-%m-%d"), 100.0, 10),
    )

    first = holdings.list_holdings(conn)[0].current_price

    corrected = enriched.copy()
    corrected.loc[corrected.index[-1], "adj_close"] = 4242.0
    data_fetch.store_prices(conn, ticker_id, corrected)

    second = holdings.list_holdings(conn)[0].current_price
    assert second == pytest.approx(4242.0), (
        f"cached value {first} survived a price refresh"
    )


def test_invalidate_by_prefix():
    cache.get_or_compute("frame_features:1", lambda: "a")
    cache.get_or_compute("frame_features:2", lambda: "b")
    cache.get_or_compute("other:1", lambda: "c")

    assert cache.invalidate("frame_features:") == 2
    assert cache.stats()["entries"] == 1


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------

def test_concurrent_readers_get_consistent_values():
    """compute() runs outside the lock, so two simultaneous misses may both
    compute. That wastes work but must never produce differing answers."""
    def compute():
        time.sleep(0.02)
        return "value"

    results: list[str] = []
    threads = [
        threading.Thread(target=lambda: results.append(cache.get_or_compute("k", compute)))
        for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results == ["value"] * 8


def test_compute_does_not_hold_the_lock():
    """Holding the lock across a multi-second pandas computation would
    serialize every request and make the cache slower than none at all."""
    started = threading.Event()

    def slow():
        started.set()
        time.sleep(0.3)
        return "slow"

    t = threading.Thread(target=lambda: cache.get_or_compute("slow", slow))
    t.start()
    started.wait(timeout=1)

    # A different key must not block behind the in-flight computation.
    began = time.monotonic()
    cache.get_or_compute("fast", lambda: "fast")
    assert time.monotonic() - began < 0.15
    t.join()


# ---------------------------------------------------------------------------
# Observability
# ---------------------------------------------------------------------------

def test_stats_track_hits_and_misses():
    cache.get_or_compute("k", lambda: 1)   # miss
    cache.get_or_compute("k", lambda: 1)   # hit
    s = cache.stats()
    assert s["misses"] == 1
    assert s["hits"] == 1
    assert s["hit_rate"] == 0.5


def test_health_endpoint_exposes_cache_stats(client):
    body = client.get("/api/health").json()
    assert "cache" in body
    assert body["cache"]["ttl_seconds"] == 6 * 60 * 60
