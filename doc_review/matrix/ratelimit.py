"""Client-side admission control for the Matrix executor.

A small, in-process version of the idea behind Hebbia's "Maximizer"
scheduler: never send more than the account's rate limit allows, so cells
queue locally instead of piling up 429s and retries. Two token buckets are
enforced together: requests/minute and input tokens/minute (estimated from
characters before the call, corrected with real usage after it).
"""

from __future__ import annotations

import asyncio
import time


class TokenBucket:
    def __init__(self, per_minute: float):
        self.capacity = float(per_minute)
        self.tokens = float(per_minute)
        self.rate = per_minute / 60.0
        self.updated = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now

    def wait_time(self, amount: float) -> float:
        self._refill()
        amount = min(amount, self.capacity)  # an oversized request still gets through
        if self.tokens >= amount:
            return 0.0
        return (amount - self.tokens) / self.rate

    def take(self, amount: float) -> None:
        self.tokens -= min(amount, self.capacity)

    def refund(self, amount: float) -> None:
        self.tokens = min(self.capacity, self.tokens + amount)


class RateLimiter:
    def __init__(self, requests_per_minute: int = 1000, input_tokens_per_minute: int = 2_000_000):
        self.requests = TokenBucket(requests_per_minute)
        self.input_tokens = TokenBucket(input_tokens_per_minute)
        self._lock = asyncio.Lock()

    async def acquire(self, est_input_tokens: int) -> None:
        async with self._lock:
            while True:
                wait = max(
                    self.requests.wait_time(1), self.input_tokens.wait_time(est_input_tokens)
                )
                if wait <= 0:
                    self.requests.take(1)
                    self.input_tokens.take(est_input_tokens)
                    return
                await asyncio.sleep(min(wait, 5.0))

    def settle(self, estimated: int, actual_uncached: int) -> None:
        """Cache reads don't count against the uncached-input limit on current
        models, so refund the difference once real usage is known."""
        if actual_uncached < estimated:
            self.input_tokens.refund(estimated - actual_uncached)
