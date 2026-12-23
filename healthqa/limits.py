"""Input validation and a small in-memory rate limiter."""

from __future__ import annotations

import os
import threading
import time
import unicodedata
from collections import deque

MAX_QUESTION_CHARS = 300


class InvalidQuestion(ValueError):
    pass


def validate_question(text: object) -> str:
    """Return a cleaned question or raise InvalidQuestion with a user-safe message."""
    if not isinstance(text, str):
        raise InvalidQuestion("Please type a question.")
    # Drop control characters (keep normal whitespace), collapse spaces.
    cleaned = "".join(
        ch for ch in text if ch in "\t\n " or unicodedata.category(ch)[0] != "C"
    )
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        raise InvalidQuestion("Please type a question.")
    if len(cleaned) > MAX_QUESTION_CHARS:
        raise InvalidQuestion(
            f"Questions can be at most {MAX_QUESTION_CHARS} characters "
            f"(yours has {len(cleaned)})."
        )
    return cleaned


def rate_limit_per_minute() -> int:
    try:
        return max(1, int(os.environ.get("RATE_LIMIT_PER_MINUTE", "20")))
    except ValueError:
        return 20


class RateLimiter:
    """Sliding-window limiter: at most `limit` hits per `window` seconds per key."""

    def __init__(self, limit: int, window: float = 60.0, max_keys: int = 10_000):
        self.limit = limit
        self.window = window
        self.max_keys = max_keys
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def hit(self, key: str, now: float | None = None) -> tuple[bool, int]:
        """Record one request. Returns (allowed, seconds_to_wait)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            if len(self._hits) > self.max_keys:
                self._prune(now)
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False, max(1, int(self.window - (now - q[0])) + 1)
            q.append(now)
            return True, 0

    def _prune(self, now: float) -> None:
        for k in [k for k, q in self._hits.items() if not q or now - q[-1] >= self.window]:
            del self._hits[k]
