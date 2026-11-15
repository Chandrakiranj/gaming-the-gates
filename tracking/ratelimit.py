"""Rate-limit backoff for the Gemini API.

Retries transient errors (429 / quota / 5xx / timeout) with exponential backoff and jitter,
and paces calls to stay under the per-minute limit. Set GTG_MIN_INTERVAL_S to change the pace.
"""

from __future__ import annotations
import random
import time

import os as _os
MIN_INTERVAL_S = float(_os.environ.get("GTG_MIN_INTERVAL_S", "0.3"))
_last_call = [0.0]


def _pace():
    """Space calls so we stay under the per-minute limit."""
    dt = time.time() - _last_call[0]
    if dt < MIN_INTERVAL_S:
        time.sleep(MIN_INTERVAL_S - dt)
    _last_call[0] = time.time()


def with_backoff(fn, max_tries: int = 6, base: float = 5.0):
    """
    Call fn(); on a rate-limit / transient error, wait and retry with exponential
    backoff. Raises the last error if all tries fail.
    """
    _pace()
    last_exc = None
    for attempt in range(max_tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - we inspect the message below
            msg = str(e).lower()
            transient = any(s in msg for s in (
                "429", "rate", "quota", "resource_exhausted", "503", "unavailable",
                "deadline", "timeout",
            ))
            last_exc = e
            if not transient or attempt == max_tries - 1:
                raise
            wait = base * (2 ** attempt) + random.uniform(0, 2)
            print(f"  [ratelimit] transient error, retry {attempt+1}/{max_tries} in {wait:.0f}s")
            time.sleep(wait)
    raise last_exc  # pragma: no cover
