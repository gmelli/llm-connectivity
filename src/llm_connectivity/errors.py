"""
Unified Exception Hierarchy for LLM Connectivity

Pattern: litellm-inspired unified exceptions (L002 - 85% confidence)
Purpose: Map provider-specific exceptions to common hierarchy for provider-agnostic error handling

Design Principles:
1. Inherit from common base (LLMError)
2. Preserve provider error details (provider_error attribute)
3. Enable differentiated retry strategies (error type → backoff strategy)
4. Human-readable error messages
"""

from typing import Any, Optional


class LLMError(Exception):
    """Base exception for all LLM connectivity errors."""

    def __init__(
        self,
        message: str,
        provider: Optional[str] = None,
        provider_error: Optional[Exception] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        """Initialize LLM error with context.

        Args:
            message: Human-readable error message
            provider: Provider name (e.g., "openai", "anthropic", "google")
            provider_error: Original exception from provider SDK
            details: Additional error context (optional)

        Example:
            >>> error = LLMError(
            ...     "API request failed",
            ...     provider="openai",
            ...     provider_error=original_error
            ... )
        """
        super().__init__(message)
        self.provider = provider
        self.provider_error = provider_error
        self.details = details or {}

    def __str__(self) -> str:
        """Return formatted error message with provider context.

        Returns:
            Error message including provider name and original error if available.

        Example:
            >>> error = RateLimitError("Rate limit exceeded", provider="openai")
            >>> str(error)
            'Rate limit exceeded [Provider: openai]'
        """
        parts = [super().__str__()]
        if self.provider:
            parts.append(f"[Provider: {self.provider}]")
        if self.provider_error:
            parts.append(f"[Original: {str(self.provider_error)}]")
        return " ".join(parts)


class AuthenticationError(LLMError):
    """Invalid or missing API credentials."""

    pass


class MissingAPIKeyError(AuthenticationError, ValueError):
    """No API key was given or found in the environment.

    Also a ValueError, because the Google adapter used to raise one.
    """

    pass


class RateLimitError(LLMError):
    """API rate limit exceeded.

    Retry Strategy: Aggressive exponential backoff (2x multiplier, max 120s)
    """

    pass


class ContextWindowExceededError(LLMError):
    """Request exceeds model's context window.

    Retry Strategy: No retry (requires user intervention to reduce context)
    """

    pass


class ValidationError(LLMError):
    """Request validation failed (invalid parameters, schema mismatch).

    Retry Strategy: No retry (the same request fails again)
    """

    pass


class NetworkError(LLMError):
    """Network/connection errors (timeouts, connection refused).

    Retry Strategy: Moderate backoff (1.5x multiplier, max 30s)
    """

    pass


class RequestTimeoutError(NetworkError):
    """No reply within the timeout.

    Retry Strategy: One retry, because the provider may have done and billed the work
    """

    pass


class ProviderError(LLMError):
    """Provider-specific error that doesn't map to common categories."""

    pass


class ModelNotFoundError(LLMError):
    """Requested model not found or not accessible."""

    pass


class InsufficientCreditsError(LLMError):
    """Account has insufficient credits/quota, or has reached its spend cap.

    Retry Strategy: No retry (requires user intervention, or the next month)
    """

    pass


# Exception mapping helpers
def _status(error: Exception) -> Optional[int]:
    """Return the HTTP status code of an OpenAI or Anthropic error, if it has one."""
    return getattr(error, "status_code", None)


def map_openai_exception(error: Exception) -> LLMError:
    """Map OpenAI SDK exceptions to unified hierarchy.

    Args:
        error: OpenAI exception

    Returns:
        Unified LLMError subclass
    """
    from openai import (
        APIConnectionError,
        APITimeoutError,
        BadRequestError,
        NotFoundError,
    )
    from openai import (
        AuthenticationError as OpenAIAuthError,
    )
    from openai import (
        RateLimitError as OpenAIRateLimitError,
    )

    error_type = type(error).__name__
    error_msg = str(error)

    # Map by exception type
    if isinstance(error, OpenAIAuthError):
        return AuthenticationError(
            f"OpenAI authentication failed: {error_msg}", provider="openai", provider_error=error
        )

    # An empty account is reported as a rate limit, with a code of its own
    if getattr(error, "code", None) == "insufficient_quota" or _status(error) == 402:
        return InsufficientCreditsError(
            f"OpenAI credits or quota used up: {error_msg}", provider="openai", provider_error=error
        )

    if isinstance(error, OpenAIRateLimitError):
        return RateLimitError(
            f"OpenAI rate limit exceeded: {error_msg}", provider="openai", provider_error=error
        )

    if isinstance(error, APITimeoutError) or _status(error) in (408, 504):
        return RequestTimeoutError(
            f"OpenAI request timed out: {error_msg}", provider="openai", provider_error=error
        )

    if isinstance(error, APIConnectionError):
        return NetworkError(
            f"OpenAI connection error: {error_msg}", provider="openai", provider_error=error
        )

    if isinstance(error, NotFoundError):
        return ModelNotFoundError(
            f"OpenAI model not found: {error_msg}", provider="openai", provider_error=error
        )

    if isinstance(error, BadRequestError):
        # The code says it best. "token" in the message also names bad parameters.
        if (
            getattr(error, "code", None) == "context_length_exceeded"
            or "context" in error_msg.lower()
            or "prompt is too long" in error_msg.lower()
        ):
            return ContextWindowExceededError(
                f"OpenAI context window exceeded: {error_msg}",
                provider="openai",
                provider_error=error,
            )
        return ValidationError(
            f"OpenAI validation error: {error_msg}", provider="openai", provider_error=error
        )

    # Fallback for unmapped errors
    return ProviderError(
        f"OpenAI error ({error_type}): {error_msg}", provider="openai", provider_error=error
    )


def _anthropic_error_kind(error: Exception) -> tuple[Optional[str], Optional[str]]:
    """Return the type and code Anthropic gives in the reply, also inside a stream."""
    body = getattr(error, "body", None)
    detail = body.get("error") if isinstance(body, dict) else None
    if not isinstance(detail, dict):
        return None, None
    more = detail.get("details")
    return detail.get("type"), more.get("error_code") if isinstance(more, dict) else None


def map_anthropic_exception(error: Exception) -> LLMError:
    """Map Anthropic SDK exceptions to unified hierarchy.

    Args:
        error: Anthropic exception

    Returns:
        Unified LLMError subclass
    """
    from anthropic import (
        APIConnectionError as AnthropicConnectionError,
    )
    from anthropic import (
        APITimeoutError as AnthropicTimeoutError,
    )
    from anthropic import (
        AuthenticationError as AnthropicAuthError,
    )
    from anthropic import (
        BadRequestError as AnthropicBadRequestError,
    )
    from anthropic import (
        NotFoundError as AnthropicNotFoundError,
    )
    from anthropic import (
        RateLimitError as AnthropicRateLimitError,
    )

    error_type = type(error).__name__
    error_msg = str(error)
    api_type, api_code = _anthropic_error_kind(error)

    # Map by exception type
    if isinstance(error, AnthropicAuthError):
        return AuthenticationError(
            f"Anthropic authentication failed: {error_msg}",
            provider="anthropic",
            provider_error=error,
        )

    # The monthly spend cap is reported as a rate limit, with a code of its own
    if (
        _status(error) == 402
        or api_type == "billing_error"
        or api_code == "enforced_spend_limit_reached"
    ):
        return InsufficientCreditsError(
            f"Anthropic billing problem or spend cap: {error_msg}",
            provider="anthropic",
            provider_error=error,
        )

    if isinstance(error, AnthropicRateLimitError):
        return RateLimitError(
            f"Anthropic rate limit exceeded: {error_msg}",
            provider="anthropic",
            provider_error=error,
        )

    if (
        isinstance(error, AnthropicTimeoutError)
        or _status(error) in (408, 504)
        or api_type == "timeout_error"
    ):
        return RequestTimeoutError(
            f"Anthropic request timed out: {error_msg}", provider="anthropic", provider_error=error
        )

    if isinstance(error, AnthropicConnectionError):
        return NetworkError(
            f"Anthropic connection error: {error_msg}", provider="anthropic", provider_error=error
        )

    if isinstance(error, AnthropicNotFoundError):
        return ModelNotFoundError(
            f"Anthropic model not found: {error_msg}", provider="anthropic", provider_error=error
        )

    if isinstance(error, AnthropicBadRequestError):
        # Check for context window in message. "token" alone also names bad parameters.
        if "context" in error_msg.lower() or "prompt is too long" in error_msg.lower():
            return ContextWindowExceededError(
                f"Anthropic context window exceeded: {error_msg}",
                provider="anthropic",
                provider_error=error,
            )
        return ValidationError(
            f"Anthropic validation error: {error_msg}", provider="anthropic", provider_error=error
        )

    # Fallback for unmapped errors
    return ProviderError(
        f"Anthropic error ({error_type}): {error_msg}", provider="anthropic", provider_error=error
    )


def _google_error_reasons(error: Exception) -> set[str]:
    """Return the reasons Google gives in the reply, such as "API_KEY_INVALID"."""
    body = getattr(error, "details", None)
    detail = body.get("error", body) if isinstance(body, dict) else None
    entries = detail.get("details") if isinstance(detail, dict) else None
    if not isinstance(entries, list):
        return set()
    return {
        str(entry["reason"]) for entry in entries if isinstance(entry, dict) and "reason" in entry
    }


def _http_client_errors(error: Exception) -> set[str]:
    """Return the names of the httpx or httpx2 classes that an error belongs to.

    google-genai passes on the errors of its HTTP client. Which of the two it uses
    depends on its release and on what is installed.
    """
    return {
        cls.__name__
        for cls in type(error).__mro__
        if cls.__module__.split(".")[0] in ("httpx", "httpx2")
    }


def map_google_exception(error: Exception) -> LLMError:
    """Map google-genai exceptions to unified hierarchy.

    Args:
        error: Exception raised by google-genai or its HTTP client

    Returns:
        Unified LLMError subclass
    """
    from google.genai.errors import APIError

    error_type = type(error).__name__
    error_msg = str(error)
    code = error.code if isinstance(error, APIError) else None

    # An invalid key gets status 400, like any other bad value, but has its own reason
    if code in (401, 403) or "API_KEY_INVALID" in _google_error_reasons(error):
        return AuthenticationError(
            f"Google AI authentication failed: {error_msg}", provider="google", provider_error=error
        )

    if code == 402:
        return InsufficientCreditsError(
            f"Google AI credits used up: {error_msg}", provider="google", provider_error=error
        )

    if code == 404:
        return ModelNotFoundError(
            f"Google AI model not found: {error_msg}", provider="google", provider_error=error
        )

    if code == 429:
        return RateLimitError(
            f"Google AI rate limit exceeded: {error_msg}", provider="google", provider_error=error
        )

    if code == 400:
        # Google has no code of its own for input that is too long
        if "token count" in error_msg.lower():
            return ContextWindowExceededError(
                f"Google AI context window exceeded: {error_msg}",
                provider="google",
                provider_error=error,
            )
        return ValidationError(
            f"Google AI validation error: {error_msg}", provider="google", provider_error=error
        )

    http_errors = _http_client_errors(error)
    if code in (408, 504) or "TimeoutException" in http_errors or isinstance(error, TimeoutError):
        return RequestTimeoutError(
            f"Google AI request timed out: {error_msg}", provider="google", provider_error=error
        )

    if "TransportError" in http_errors or isinstance(error, ConnectionError):
        return NetworkError(
            f"Google AI connection error: {error_msg}", provider="google", provider_error=error
        )

    # The library raises a plain ValueError for a parameter that it cannot send, before
    # any request. Its subclasses, raised for a reply that cannot be read, may pass.
    if type(error) is ValueError:
        return ValidationError(
            f"Google AI parameters not valid: {error_msg}", provider="google", provider_error=error
        )

    # Fallback for unmapped errors
    return ProviderError(
        f"Google AI error ({error_type}): {error_msg}", provider="google", provider_error=error
    )
