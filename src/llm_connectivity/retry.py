"""
Retry Logic with Differentiated Exponential Backoff

Pattern: instructor-inspired differentiated retry (L002 - 70% confidence)
Purpose: Intelligent retry with error-type-specific backoff strategies

Key Innovation (from instructor):
- Different backoff strategies by error type
- Rate limits get aggressive backoff (2x multiplier, up to 120s)
- Network errors get moderate backoff
- A timeout is retried once, because the provider may have done and billed the work
- Errors that the same request would raise again are not retried

Design:
1. RetryStrategy dataclass defines backoff parameters
2. get_retry_strategy() maps error type → strategy
3. retry_with_backoff() decorator applies retry logic
"""

import functools
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from llm_connectivity.errors import (
    AuthenticationError,
    ContextWindowExceededError,
    InsufficientCreditsError,
    ModelNotFoundError,
    NetworkError,
    RateLimitError,
    RequestTimeoutError,
    ValidationError,
)

logger = logging.getLogger(__name__)

# How often a timeout is retried at most, whatever max_retries allows
MAX_TIMEOUT_RETRIES = 1


@dataclass
class RetryStrategy:
    """Retry backoff strategy parameters.

    Attributes:
        multiplier: Exponential backoff multiplier (1.0 = linear, 2.0 = exponential)
        min_delay: Minimum delay between retries (seconds)
        max_delay: Maximum delay between retries (seconds)
        max_retries: Maximum number of retry attempts
    """

    multiplier: float
    min_delay: float
    max_delay: float
    max_retries: int = 3


# Differentiated strategies by error type (from L002 research)
RETRY_STRATEGIES = {
    RateLimitError: RetryStrategy(
        multiplier=2.0,  # Aggressive exponential backoff
        min_delay=1.0,
        max_delay=120.0,
        max_retries=3,
    ),
    NetworkError: RetryStrategy(
        multiplier=1.5, min_delay=2.0, max_delay=30.0, max_retries=3  # Moderate backoff
    ),
}

# Non-retryable errors
NON_RETRYABLE_ERRORS = (
    ContextWindowExceededError,  # Requires user intervention
    AuthenticationError,  # Wrong credentials won't fix themselves
    ModelNotFoundError,  # Model doesn't exist or no access
    ValidationError,  # The same request fails again
    InsufficientCreditsError,  # Requires user intervention
)


def get_retry_strategy(error: Exception) -> Optional[RetryStrategy]:
    """Get retry strategy for an error type.

    Args:
        error: Exception instance

    Returns:
        RetryStrategy if error is retryable, None otherwise
    """
    # Check non-retryable first
    if isinstance(error, NON_RETRYABLE_ERRORS):
        return None

    # Find matching strategy
    for error_type, strategy in RETRY_STRATEGIES.items():
        if isinstance(error, error_type):
            return strategy

    # Default strategy for unknown retryable errors
    return RetryStrategy(multiplier=1.5, min_delay=1.0, max_delay=30.0, max_retries=3)


def calculate_backoff(attempt: int, strategy: RetryStrategy) -> float:
    """Calculate backoff delay for retry attempt.

    Args:
        attempt: Retry attempt number (1-indexed)
        strategy: Retry strategy

    Returns:
        Delay in seconds (clamped to min_delay/max_delay)
    """
    if strategy.multiplier == 1.0:
        # Linear backoff
        delay = strategy.min_delay * attempt
    else:
        # Exponential backoff
        delay = strategy.min_delay * (strategy.multiplier ** (attempt - 1))

    # Clamp to [min_delay, max_delay]
    return max(strategy.min_delay, min(delay, strategy.max_delay))


def retry_with_backoff(func: Callable) -> Callable:
    """Decorator to add retry logic with differentiated backoff.

    Applies error-type-specific retry strategies:
    - Rate limits: Aggressive backoff (2x, up to 120s)
    - Network: Moderate backoff (1.5x, up to 30s)
    - Timeouts: As network, but only one retry
    - Non-retryable: No retry (auth, credits, model, validation, context window)

    On a method, the max_retries attribute of its object sets the number of retries.

    Usage:
        @retry_with_backoff
        def call_api():
            return api.chat(...)

    Args:
        func: Function to wrap with retry logic

    Returns:
        Wrapped function with retry logic
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        max_retries = getattr(args[0], "max_retries", None) if args else None
        retries = 0
        timeouts = 0

        while True:
            try:
                return func(*args, **kwargs)
            except Exception as e:
                strategy = get_retry_strategy(e)
                if strategy is None:
                    raise  # Non-retryable error

                limit = strategy.max_retries if max_retries is None else max_retries
                timeouts += isinstance(e, RequestTimeoutError)
                if retries >= limit or timeouts > MAX_TIMEOUT_RETRIES:
                    raise

                retries += 1
                delay = calculate_backoff(retries, strategy)
                logger.info("Retry %d/%d after %.1fs (%s)", retries, limit, delay, type(e).__name__)

            time.sleep(delay)

    return wrapper


# Retry-with-context pattern (instructor innovation - L002)
# TODO: Implement in future iteration
# This pattern feeds validation errors back to LLM for self-correction
# Example: Pydantic validation fails → Include error in next prompt → LLM fixes
def retry_with_context(func: Callable, context_builder: Optional[Callable] = None) -> Callable:
    """Retry with error context feedback (future enhancement).

    Pattern from instructor: Feed validation errors to LLM for self-correction.

    Args:
        func: Function to wrap
        context_builder: Function to build context from error

    Returns:
        Wrapped function

    Note: Placeholder for future implementation
    """
    # TODO: Implement retry-with-context pattern
    # This is an advanced pattern from instructor that feeds validation
    # errors back to the LLM to let it self-correct
    return retry_with_backoff(func)
