"""Retry helper for transient remote failures (rate limits, 5xx, timeouts)."""

import logging
import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

log = logging.getLogger(__name__)


class TransientError(Exception):
    """Retryable failure (429, 5xx, timeout)."""


def retry_transient(
    fn: Callable[[], T],
    *,
    max_retries: int = 6,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call fn, retrying on TransientError with exponential backoff; re-raise after max_retries."""
    attempt = 0
    while True:
        try:
            return fn()
        except TransientError as exc:
            if attempt >= max_retries:
                raise
            delay = min(max_delay, base_delay * 2**attempt)
            attempt += 1
            log.warning("%s; retry %d/%d in %.0fs", exc, attempt, max_retries, delay)
            sleep(delay)
