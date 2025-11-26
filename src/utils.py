"""Utility functions and decorators for robust error handling and retries."""

from functools import wraps
from typing import Any, Callable, TypeVar

from loguru import logger
from openai import APIConnectionError, RateLimitError
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

F = TypeVar("F", bound=Callable[..., Any])


def with_retry(
    max_attempts: int = 5,
    initial_wait: int = 2,
    exponential_base: int = 2,
) -> Callable[[F], F]:
    """Decorator that retries async functions with exponential backoff on network/rate-limit errors.

    Retries are triggered by:
    - APIConnectionError: Network connectivity issues
    - RateLimitError: API rate limit exceeded

    Uses exponential backoff strategy: wait = initial_wait * (exponential_base ^ attempt_number)

    Args:
        max_attempts: Maximum number of retry attempts (default: 5)
        initial_wait: Initial wait time in seconds before first retry (default: 2)
        exponential_base: Base for exponential backoff calculation (default: 2)

    Returns:
        Decorated function that implements retry logic

    Example:
        @with_retry(max_attempts=3, initial_wait=1)
        async def risky_operation():
            # May raise APIConnectionError or RateLimitError
            pass
    """
    def decorator(func: F) -> F:
        @retry(
            retry=retry_if_exception_type((APIConnectionError, RateLimitError)),
            wait=wait_exponential(
                multiplier=initial_wait,
                min=initial_wait,
                max=600,  # Cap at 10 minutes
            ),
            stop=stop_after_attempt(max_attempts),
            before_sleep=before_sleep_log(logger, "WARNING"),
            reraise=True,
        )
        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            return await func(*args, **kwargs)

        return async_wrapper  # type: ignore

    return decorator
