"""Cached loaders for hot DataFrames.

Every API endpoint used to call pd.read_parquet() per request, re-parsing the
trade_features parquet and blocking the event loop each time. These loaders
cache by (mtime_ns, size, column set) so dev-time edits still invalidate
automatically, while production requests after the first are pure memory hits.

Two rules keep the 512MB Render container inside its limit:

* Cache per column set. The trade frame has 96 columns but the dashboard
  endpoints read about ten of them; loading the other 86 costs ~75MB of RSS
  that no request ever touches.
* Return the cached frame, never a copy. A full copy of the 39k-row frame is
  ~30MB, a dashboard page load makes four to six of them, and glibc keeps the
  freed arenas, so the container's resident size ratchets upward until it hits
  the ceiling. Callers must therefore treat the returned frame as read-only:
  derive a Series or build a small working frame instead of assigning columns
  on it (see tests/test_data_cache.py, which pins this contract).

pd.read_parquet / pd.read_csv are resolved as attributes at call time so that
test suites which monkeypatch them (see tests/conftest.py) keep working.
"""

import logging
import os
import threading

import pandas as pd

logger = logging.getLogger("utils.data_cache")

_lock = threading.Lock()
_cache = {}


def _current_sig(path):
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _key(path, columns, read_kwargs):
    cols = tuple(columns) if columns is not None else None
    return (path, cols, tuple(sorted(read_kwargs.items())))


def _load(kind, path, columns=None, **read_kwargs):
    abspath = os.path.abspath(path)
    sig = _current_sig(abspath)
    key = _key(abspath, columns, read_kwargs)

    entry = _cache.get(key)
    if entry is not None and sig is not None and entry[0] == sig:
        return entry[1]

    with _lock:
        entry = _cache.get(key)
        if entry is not None and sig is not None and entry[0] == sig:
            return entry[1]

        reader = getattr(pd, f"read_{kind}")
        kwargs = dict(read_kwargs)
        if columns is not None:
            kwargs["columns"] = list(columns)
        df = reader(abspath, **kwargs)
        logger.info(
            "data_cache: loaded %s (%d rows, %d cols)",
            abspath, len(df), len(df.columns),
        )
        _cache[key] = (sig, df)
        return df


def load_parquet(path, columns=None, **read_kwargs):
    """Return the cached DataFrame for `path`, restricted to `columns`.

    Read-only: the frame is shared across requests and threads. Do not assign
    columns on it or mutate it in place; filter it (which copies) or build the
    derived Series locally instead.
    """
    return _load("parquet", path, columns=columns, **read_kwargs)


def load_csv(path, columns=None, **read_kwargs):
    """Return the cached DataFrame for `path`. Read-only, see load_parquet."""
    return _load("csv", path, columns=columns, **read_kwargs)


def clear_cache():
    """Drop all cached frames (used by tests)."""
    with _lock:
        _cache.clear()
