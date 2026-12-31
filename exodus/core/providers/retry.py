"""Thin retry helper for LLM calls.

Retries ONLY transient provider errors (rate limits, timeouts, 5xx, connection
drops) with exponential backoff + jitter, up to a bounded number of attempts.
Permanent errors (auth, bad request, not found, context-window) are re-raised
immediately so they fail fast. The error taxonomy is litellm's own, so we classify
without reinventing it.

litellm's native `num_retries` is disabled by the provider (num_retries=0) so that
retries are not multiplied by both layers.
"""

import asyncio
import random
from typing import Awaitable, Callable, Optional, TypeVar

import litellm

from exodus.logs import logger

T = TypeVar("T")


def _transient_exceptions():
    """litellm exception classes that are worth retrying. Resolved lazily and
    defensively so a missing class in some litellm version never breaks import."""
    names = (
        "RateLimitError",
        "Timeout",
        "APIConnectionError",
        "InternalServerError",
        "ServiceUnavailableError",
    )
    classes = tuple(
        getattr(litellm, n) for n in names if isinstance(getattr(litellm, n, None), type)
    )
    ### Fallback so the tuple is never empty (empty -> except () catches nothing).
    return classes or (TimeoutError, ConnectionError)


TRANSIENT_EXCEPTIONS = _transient_exceptions()


def _has_encoding_error(exc: BaseException) -> bool:
    """True if a UnicodeEncodeError is anywhere in the exception chain.

    litellm wraps it (e.g. a non-ASCII API key in a header) in classes that look
    transient, sometimes several levels deep. Retrying can never fix it.
    """
    pending = [exc]
    seen = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        if isinstance(current, UnicodeEncodeError):
            return True
        seen.add(id(current))
        pending.extend((current.__cause__, current.__context__))
    return False


async def call_with_retry(
    func: Callable[[], Awaitable[T]],
    *,
    retries: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 30.0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: Optional[Callable[[], float]] = None,
) -> T:
    """Await ``func()``; retry transient errors with exponential backoff + jitter.

    Args:
        func: zero-arg coroutine factory (call it again to retry).
        retries: max number of RETRIES after the first attempt (total tries = retries+1).
        base_delay: base backoff in seconds (attempt 1 waits ~base_delay).
        max_delay: cap for a single backoff wait.
        sleep / rng: injectable for tests (defaults: asyncio.sleep / random.random).

    Permanent (non-transient) exceptions propagate immediately without sleeping.
    """
    rng = rng or random.random
    attempt = 0
    while True:
        try:
            return await func()
        except TRANSIENT_EXCEPTIONS as exc:
            if _has_encoding_error(exc):
                logger.error(f"Permanent LLM error (encoding, {type(exc).__name__}): not retrying.")
                raise
            attempt += 1
            if attempt > retries:
                logger.error(
                    f"LLM call failed after {retries} retries "
                    f"({type(exc).__name__}): giving up."
                )
                raise
            backoff = min(base_delay * (2 ** (attempt - 1)), max_delay)
            ### Full jitter: wait a random point in [0, backoff] added to a small floor.
            delay = backoff * 0.5 + rng() * backoff * 0.5
            logger.warning(
                f"Transient LLM error ({type(exc).__name__}); "
                f"retry {attempt}/{retries} in {delay:.2f}s"
            )
            await sleep(delay)
