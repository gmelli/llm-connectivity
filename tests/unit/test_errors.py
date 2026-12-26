"""
Unit Tests for Exception Hierarchy

Tests unified exception hierarchy and provider exception mapping.
Target: 95%+ coverage on errors.py
"""

import json

import httpx
import pydantic
import pytest
from google.genai.errors import ClientError, ServerError

import llm_connectivity
from llm_connectivity.errors import (
    AuthenticationError,
    ContextWindowExceededError,
    InsufficientCreditsError,
    LLMError,
    ModelNotFoundError,
    NetworkError,
    ProviderError,
    RateLimitError,
    RequestTimeoutError,
    ValidationError,
    map_anthropic_exception,
    map_google_exception,
    map_openai_exception,
)


# Helper function to create mock response objects
def create_mock_response():
    """Create a real response, because the SDK exceptions read its fields."""
    return httpx.Response(400, request=httpx.Request("POST", "https://api.example.com"))


class TestLLMError:
    """Test base LLMError exception."""

    def test_init_with_message_only(self):
        """Test initialization with message only."""
        error = LLMError("Test error")
        assert str(error) == "Test error"
        assert error.provider is None
        assert error.provider_error is None
        assert error.details == {}

    def test_init_with_provider(self):
        """Test initialization with provider."""
        error = LLMError("Test error", provider="openai")
        assert "Test error" in str(error)
        assert "[Provider: openai]" in str(error)

    def test_init_with_provider_error(self):
        """Test initialization with provider error."""
        original_error = ValueError("Original error")
        error = LLMError("Test error", provider="openai", provider_error=original_error)

        assert "Test error" in str(error)
        assert "[Provider: openai]" in str(error)
        assert "[Original: Original error]" in str(error)
        assert error.provider_error == original_error

    def test_init_with_details(self):
        """Test initialization with details dict."""
        details = {"retry_after": 60, "quota": "daily"}
        error = LLMError("Test error", details=details)
        assert error.details == details


class TestSpecificExceptions:
    """Test specific exception types."""

    def test_authentication_error(self):
        """Test AuthenticationError."""
        error = AuthenticationError("Invalid API key", provider="openai")
        assert isinstance(error, LLMError)
        assert "Invalid API key" in str(error)
        assert "[Provider: openai]" in str(error)

    def test_rate_limit_error(self):
        """Test RateLimitError."""
        error = RateLimitError("Rate limit exceeded", provider="anthropic")
        assert isinstance(error, LLMError)
        assert "Rate limit exceeded" in str(error)

    def test_context_window_exceeded_error(self):
        """Test ContextWindowExceededError."""
        error = ContextWindowExceededError("Context too long", provider="openai")
        assert isinstance(error, LLMError)
        assert "Context too long" in str(error)

    def test_validation_error(self):
        """Test ValidationError."""
        error = ValidationError("Invalid parameter", provider="google")
        assert isinstance(error, LLMError)
        assert "Invalid parameter" in str(error)

    def test_network_error(self):
        """Test NetworkError."""
        error = NetworkError("Connection timeout", provider="openai")
        assert isinstance(error, LLMError)
        assert "Connection timeout" in str(error)

    def test_provider_error(self):
        """Test ProviderError."""
        error = ProviderError("Unknown provider error", provider="openai")
        assert isinstance(error, LLMError)
        assert "Unknown provider error" in str(error)

    def test_model_not_found_error(self):
        """Test ModelNotFoundError."""
        error = ModelNotFoundError("Model not found", provider="anthropic")
        assert isinstance(error, LLMError)
        assert "Model not found" in str(error)

    def test_insufficient_credits_error(self):
        """Test InsufficientCreditsError."""
        error = InsufficientCreditsError("No credits", provider="openai")
        assert isinstance(error, LLMError)
        assert "No credits" in str(error)


class TestMapOpenAIException:
    """Test OpenAI exception mapping."""

    def test_map_authentication_error(self):
        """Test mapping OpenAI AuthenticationError."""
        from openai import AuthenticationError as OpenAIAuthError

        original_error = OpenAIAuthError(
            "Invalid API key", response=create_mock_response(), body=None
        )

        mapped = map_openai_exception(original_error)

        assert isinstance(mapped, AuthenticationError)
        assert "Invalid API key" in str(mapped)
        assert mapped.provider == "openai"
        assert mapped.provider_error == original_error

    def test_map_rate_limit_error(self):
        """Test mapping OpenAI RateLimitError."""
        from openai import RateLimitError as OpenAIRateLimitError

        original_error = OpenAIRateLimitError(
            "Rate limit exceeded", response=create_mock_response(), body=None
        )

        mapped = map_openai_exception(original_error)

        assert isinstance(mapped, RateLimitError)
        assert "rate limit" in str(mapped).lower()
        assert mapped.provider == "openai"

    def test_map_network_error(self):
        """Test mapping OpenAI APIConnectionError."""
        from openai import APIConnectionError

        original_error = APIConnectionError(request=create_mock_response().request)

        mapped = map_openai_exception(original_error)

        assert isinstance(mapped, NetworkError)
        assert mapped.provider == "openai"

    def test_map_model_not_found_error(self):
        """Test mapping OpenAI NotFoundError."""
        from openai import NotFoundError

        original_error = NotFoundError(
            "Model not found", response=create_mock_response(), body=None
        )

        mapped = map_openai_exception(original_error)

        assert isinstance(mapped, ModelNotFoundError)
        assert "not found" in str(mapped).lower()

    def test_map_context_window_error(self):
        """Test mapping OpenAI BadRequestError with context window."""
        from openai import BadRequestError

        original_error = BadRequestError(
            "Maximum context length exceeded", response=create_mock_response(), body=None
        )

        mapped = map_openai_exception(original_error)

        assert isinstance(mapped, ContextWindowExceededError)
        assert "context" in str(mapped).lower()

    def test_map_validation_error(self):
        """Test mapping OpenAI BadRequestError without context/token keywords."""
        from openai import BadRequestError

        original_error = BadRequestError(
            "Invalid parameter", response=create_mock_response(), body=None
        )

        mapped = map_openai_exception(original_error)

        assert isinstance(mapped, ValidationError)
        assert "validation" in str(mapped).lower()

    def test_map_unknown_error_to_provider_error(self):
        """Test mapping unknown OpenAI error to ProviderError."""
        original_error = RuntimeError("Unknown error")

        mapped = map_openai_exception(original_error)

        assert isinstance(mapped, ProviderError)
        assert "RuntimeError" in str(mapped)
        assert mapped.provider == "openai"


class TestMapAnthropicException:
    """Test Anthropic exception mapping."""

    def test_map_authentication_error(self):
        """Test mapping Anthropic AuthenticationError."""
        from anthropic import AuthenticationError as AnthropicAuthError

        original_error = AnthropicAuthError(
            "Invalid API key", response=create_mock_response(), body=None
        )

        mapped = map_anthropic_exception(original_error)

        assert isinstance(mapped, AuthenticationError)
        assert "Invalid API key" in str(mapped)
        assert mapped.provider == "anthropic"

    def test_map_rate_limit_error(self):
        """Test mapping Anthropic RateLimitError."""
        from anthropic import RateLimitError as AnthropicRateLimitError

        original_error = AnthropicRateLimitError(
            "Rate limit exceeded", response=create_mock_response(), body=None
        )

        mapped = map_anthropic_exception(original_error)

        assert isinstance(mapped, RateLimitError)
        assert mapped.provider == "anthropic"

    def test_map_network_error(self):
        """Test mapping Anthropic APIConnectionError."""
        from anthropic import APIConnectionError as AnthropicConnectionError

        original_error = AnthropicConnectionError(request=None)

        mapped = map_anthropic_exception(original_error)

        assert isinstance(mapped, NetworkError)
        assert mapped.provider == "anthropic"

    def test_map_model_not_found_error(self):
        """Test mapping Anthropic NotFoundError."""
        from anthropic import NotFoundError as AnthropicNotFoundError

        original_error = AnthropicNotFoundError(
            "Model not found", response=create_mock_response(), body=None
        )

        mapped = map_anthropic_exception(original_error)

        assert isinstance(mapped, ModelNotFoundError)
        assert mapped.provider == "anthropic"

    def test_map_context_window_error(self):
        """Test mapping Anthropic BadRequestError with context keywords."""
        from anthropic import BadRequestError as AnthropicBadRequestError

        original_error = AnthropicBadRequestError(
            "Context length exceeded", response=create_mock_response(), body=None
        )

        mapped = map_anthropic_exception(original_error)

        assert isinstance(mapped, ContextWindowExceededError)
        assert mapped.provider == "anthropic"

    def test_map_validation_error(self):
        """Test mapping Anthropic BadRequestError."""
        from anthropic import BadRequestError as AnthropicBadRequestError

        original_error = AnthropicBadRequestError(
            "Invalid request", response=create_mock_response(), body=None
        )

        mapped = map_anthropic_exception(original_error)

        assert isinstance(mapped, ValidationError)
        assert mapped.provider == "anthropic"

    @pytest.mark.parametrize(
        "body",
        [{}, {"error": "text"}, {"error": {}}, {"error": {"details": "text"}}, "text"],
    )
    def test_unusual_replies(self, body):
        """Test replies of a proxy, which have another form."""
        from anthropic import RateLimitError as AnthropicRateLimitError

        error = AnthropicRateLimitError("Slow down", response=create_mock_response(), body=body)

        assert type(map_anthropic_exception(error)) is RateLimitError

    def test_map_unknown_error_to_provider_error(self):
        """Test mapping unknown Anthropic error."""
        original_error = RuntimeError("Unknown error")

        mapped = map_anthropic_exception(original_error)

        assert isinstance(mapped, ProviderError)
        assert "RuntimeError" in str(mapped)


def google_error(code, message, reason=None):
    """Create the error that google-genai raises for a reply with this status."""
    details = [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason}]
    body = {"error": {"code": code, "message": message, "details": details if reason else []}}
    return (ServerError if code >= 500 else ClientError)(code, body)


def test_the_timeout_error_is_exported():
    """A caller can import it from the package, like the other errors."""
    assert llm_connectivity.RequestTimeoutError is RequestTimeoutError
    assert "RequestTimeoutError" in llm_connectivity.__all__


def unreadable_reply():
    """Create the error for a reply whose fields have the wrong type."""
    try:
        pydantic.TypeAdapter(int).validate_python("bad")
    except pydantic.ValidationError as e:
        return e


class TestMapGoogleException:
    """Test Google AI exception mapping."""

    @pytest.mark.parametrize(
        "error,expected",
        [
            (google_error(401, "Unauthorized"), AuthenticationError),
            (google_error(403, "Permission denied"), AuthenticationError),
            (google_error(400, "Not valid", "API_KEY_INVALID"), AuthenticationError),
            (google_error(402, "Credits depleted"), InsufficientCreditsError),
            (google_error(404, "Not found"), ModelNotFoundError),
            (google_error(429, "Quota exceeded"), RateLimitError),
            (google_error(400, "The input token count (9) exceeds"), ContextWindowExceededError),
            (google_error(400, "Bad Request"), ValidationError),
            (google_error(408, "Request timeout"), RequestTimeoutError),
            (google_error(504, "Deadline exceeded"), RequestTimeoutError),
            (google_error(500, "Internal error"), ProviderError),
            (httpx.ConnectError("Connection refused"), NetworkError),
            (httpx.ReadTimeout("The read operation timed out"), RequestTimeoutError),
            (ConnectionError("Connection reset"), NetworkError),
            (TimeoutError("Connection timeout"), RequestTimeoutError),
            (ValueError("auto_truncate parameter is not supported"), ValidationError),
            (json.JSONDecodeError("Expecting value", "", 0), ProviderError),
            (unreadable_reply(), ProviderError),
        ],
    )
    def test_map_error(self, error, expected):
        """Test mapping by status code, reason and type."""
        mapped = map_google_exception(error)

        assert type(mapped) is expected
        assert mapped.provider == "google"
        assert mapped.provider_error is error

    @pytest.mark.parametrize(
        "message",
        ["The model is overloaded", "Error 404 in the model", "Invalid API key, quota, 429"],
    )
    def test_words_in_the_text_do_not_matter(self, message):
        """Test that a server error stays a server error, whatever it says."""
        assert type(map_google_exception(google_error(503, message))) is ProviderError
        assert type(map_google_exception(RuntimeError(message))) is ProviderError

    @pytest.mark.parametrize(
        "body", [{}, {"error": "text"}, {"error": {"details": "text"}}, "text"]
    )
    def test_unusual_replies(self, body):
        """Test replies of a proxy, which have another form."""
        try:
            error = ClientError(400, body)
        except AttributeError:
            pytest.skip("This release of google-genai cannot read the reply itself")
        assert type(map_google_exception(error)) is ValidationError

    def test_map_unknown_error_to_provider_error(self):
        """Test mapping unknown Google error."""
        original_error = RuntimeError("Unknown error")

        mapped = map_google_exception(original_error)

        assert isinstance(mapped, ProviderError)
        assert "RuntimeError" in str(mapped)
        assert mapped.provider == "google"
