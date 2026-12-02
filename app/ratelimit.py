"""Two limits, because they protect against different things.

PER-IP    stops one visitor monopolising the service.
GLOBAL    stops everyone together exhausting the Groq free tier, which is
          ~34 searches a day. Without this, one enthusiastic afternoon
          burns the quota and the demo is dead for everyone else.

In-process state: a restart clears it, and two web workers would each keep
their own counts. Fine for a single free-tier container; Redis is the
answer if this ever scales out.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, per_ip: int, per_ip_window: int,
                 global_per_day: int) -> None:
        self.per_ip = per_ip
        self.per_ip_window = per_ip_window
        self.global_per_day = global_per_day
        self._hits: dict[str, deque] = defaultdict(deque)
        self._global: deque = deque()
        self._lock = threading.Lock()

    @staticmethod
    def _trim(dq: deque, now: float, window: float) -> None:
        while dq and now - dq[0] > window:
            dq.popleft()

    def check(self, ip: str) -> tuple[bool, str, int]:
        """-> (allowed, message, retry_after_seconds)."""
        now = time.time()
        with self._lock:
            self._trim(self._global, now, 86400)
            if len(self._global) >= self.global_per_day:
                wait = int(86400 - (now - self._global[0])) + 1
                return (False,
                        "Daily search budget for this demo is used up "
                        "(the LLM runs on a free tier). Try again tomorrow.",
                        wait)

            hits = self._hits[ip]
            self._trim(hits, now, self.per_ip_window)
            if len(hits) >= self.per_ip:
                wait = int(self.per_ip_window - (now - hits[0])) + 1
                return (False,
                        f"Rate limit: {self.per_ip} searches per "
                        f"{self.per_ip_window // 60} minutes per visitor.",
                        wait)

            hits.append(now)
            self._global.append(now)
            return True, "", 0

    def stats(self) -> dict:
        now = time.time()
        with self._lock:
            self._trim(self._global, now, 86400)
            return {
                "searches_today": len(self._global),
                "daily_budget": self.global_per_day,
                "remaining_today": max(0, self.global_per_day - len(self._global)),
            }
