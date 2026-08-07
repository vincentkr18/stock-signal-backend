"""In-process TTL cache for expensive derived results.

Why this exists: the slow part of the app is not fetching, it is
*recomputing*. Prices already live in SQLite, but `prepare_features()` runs an
expanding percentile rank over full history on every request, so with ~11.5k
bars per ticker `/api/holdings` took ~4.2s and `/api/portfolio/risk` ~4.9s to
return numbers that had not changed since the last refresh.

The design rule that matters, from §5: **the app must never present stale data
as current.** A time-based TTL alone cannot promise that — new prices can land
one second after a value is cached, and a 6-hour entry would then be wrong for
5h59m. So this cache is invalidated two ways:

  1. TTL expiry (default 6h), and
  2. a **data version** bumped by `store_prices()`, the single chokepoint every
     write path goes through.

(2) is what makes it safe. Any refresh — manual, scheduled, or a single-ticker
POST — invalidates every dependent entry immediately, so a cached response can
never outlive the data it was computed from.

Not shared across processes: uvicorn with multiple workers gets one cache each.
That is fine here (§12: single-user local tool) and is strictly safer than a
shared cache, since each worker still validates against the same version.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, TypeVar

T = TypeVar("T")

# §5 pairs with STALE_AFTER_HOURS = 24. Six hours is well inside that: a cached
# value can never be presented as fresh for longer than the staleness marker
# would have flagged it anyway.
DEFAULT_TTL_SECONDS = 6 * 60 * 60


@dataclass
class _Entry:
    value: Any
    expires_at: float
    version: int


_lock = threading.RLock()
_entries: dict[str, _Entry] = {}

# Bumped by store_prices(). Any entry created under an older version is stale
# by definition, regardless of how much TTL it has left.
_data_version = 0

_hits = 0
_misses = 0


def bump_version() -> int:
    """Invalidate every cached entry. Called whenever prices are written.

    Cheaper and safer than selective eviction: it is a single integer write,
    and it cannot miss a dependency. Getting invalidation *wrong* here would
    mean serving numbers that contradict the database, so the blunt instrument
    is the correct one.
    """
    global _data_version
    with _lock:
        _data_version += 1
        return _data_version


def get_version() -> int:
    with _lock:
        return _data_version


def get_or_compute(
    key: str,
    compute: Callable[[], T],
    ttl: float = DEFAULT_TTL_SECONDS,
) -> T:
    """Return a cached value, or compute and store one.

    `compute` runs **outside** the lock. Holding it across a multi-second
    pandas computation would serialize every request in the process and make
    the cache slower than no cache at all under concurrency. The cost is that
    two simultaneous misses may both compute; that wastes work but cannot
    produce a wrong answer, since both write the same value.
    """
    global _hits, _misses
    now = time.monotonic()

    with _lock:
        entry = _entries.get(key)
        if entry and entry.expires_at > now and entry.version == _data_version:
            _hits += 1
            return entry.value
        _misses += 1
        version_at_start = _data_version

    value = compute()

    with _lock:
        # Discard the result if prices changed while we were computing — it was
        # derived from data that is already superseded.
        if version_at_start == _data_version:
            _entries[key] = _Entry(value, time.monotonic() + ttl, _data_version)

    return value


def invalidate(prefix: Optional[str] = None) -> int:
    """Drop cached entries; all of them, or those matching a key prefix."""
    with _lock:
        if prefix is None:
            n = len(_entries)
            _entries.clear()
            return n
        doomed = [k for k in _entries if k.startswith(prefix)]
        for k in doomed:
            del _entries[k]
        return len(doomed)


def stats() -> dict:
    """Exposed on /api/health so cache behaviour is observable, not guesswork."""
    with _lock:
        total = _hits + _misses
        return {
            "entries": len(_entries),
            "hits": _hits,
            "misses": _misses,
            "hit_rate": round(_hits / total, 3) if total else None,
            "data_version": _data_version,
            "ttl_seconds": DEFAULT_TTL_SECONDS,
        }


def reset() -> None:
    """Full reset including counters. For tests."""
    global _hits, _misses, _data_version
    with _lock:
        _entries.clear()
        _hits = _misses = 0
        _data_version = 0
