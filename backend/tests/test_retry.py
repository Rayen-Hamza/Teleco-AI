import pytest

from spec_rag.clients.retry import TransientError, retry_transient


class Flaky:
    """Raises `error` for the first `failures` calls, then returns "ok"."""

    def __init__(self, failures: int, error: Exception | None = None) -> None:
        self.failures = failures
        self.error = error or TransientError("busy")
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return "ok"


def test_retries_with_capped_exponential_backoff() -> None:
    delays: list[float] = []
    fn = Flaky(failures=4)
    result = retry_transient(fn, base_delay=1.0, max_delay=5.0, sleep=delays.append)
    assert result == "ok"
    assert fn.calls == 5
    assert delays == [1.0, 2.0, 4.0, 5.0]


def test_gives_up_after_max_retries() -> None:
    delays: list[float] = []
    fn = Flaky(failures=10)
    with pytest.raises(TransientError):
        retry_transient(fn, max_retries=3, sleep=delays.append)
    assert fn.calls == 4
    assert len(delays) == 3


def test_other_errors_are_not_retried() -> None:
    delays: list[float] = []
    fn = Flaky(failures=1, error=ValueError("bad request"))
    with pytest.raises(ValueError):
        retry_transient(fn, sleep=delays.append)
    assert fn.calls == 1
    assert delays == []
