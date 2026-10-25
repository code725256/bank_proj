"""Bank clock with an adjustable offset for demos and tests.

The administrator's test lab can move the bank's time forward (next hour, next
day, next week) to show how daily limits reset and how the antifraud windows
expire. The offset is stored in SQLite (``app_metadata``) so the client and
the admin servers, which are separate processes, always agree on the time.
Each request reloads it with one cheap query (see ``sync``).

Time is shared by the whole bank, not per client: a transfer always involves
two clients, and both sides of the ledger must carry the same moment.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


OFFSET_KEY = "clock_offset_seconds"
_state = {"offset": 0.0}


def now() -> datetime:
    """Current bank time in UTC (real time plus the test offset)."""
    return datetime.now(timezone.utc) + timedelta(seconds=_state["offset"])


def offset_seconds() -> float:
    return _state["offset"]


def sync(repository) -> float:
    """Reload the offset from the database shared by both servers."""
    value = repository.get_metadata(OFFSET_KEY)
    try:
        _state["offset"] = float(value) if value is not None else 0.0
    except ValueError:
        _state["offset"] = 0.0
    return _state["offset"]


def set_offset(repository, seconds: float) -> float:
    repository.set_metadata(OFFSET_KEY, str(float(seconds)))
    _state["offset"] = float(seconds)
    return _state["offset"]
