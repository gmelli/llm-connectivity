"""
Example: Error Handling

This example demonstrates how to handle different types of LLM errors
using the unified exception hierarchy.

Setup:
    export OPENAI_API_KEY="your-key-here"

Expected output (error texts vary; lines with token estimates and retries are left out):
    ===== Testing Different Error Scenarios =====

    Test 1: Invalid API key
    ❌ AuthenticationError: OpenAI authentication failed: ...
       (Not retried - fix your API key)

    Test 2: Excessive token request
    ❌ ValidationError: OpenAI validation error: ...
       (Retries do not help - reduce max_tokens)

    Test 3: Invalid model name
    ❌ ModelNotFoundError: OpenAI model not found: ...
       (Not retried - check model name)

    Test 4: Normal request (auto-retry enabled)
    ✅ Success: ok
       (Rate limits and network errors retry automatically with exponential backoff)
"""

from llm_connectivity import LLMClient
from llm_connectivity.errors import (
    AuthenticationError,
    ContextWindowExceededError,
    ModelNotFoundError,
    RateLimitError,
    ValidationError,
)
from llm_connectivity.providers.openai_adapter import OpenAIAdapter


def test_authentication_error():
    """Test authentication error handling."""
    print("Test 1: Invalid API key")
    try:
        adapter = OpenAIAdapter(api_key="sk-invalid-key")
        client = LLMClient(provider=adapter)
        client.chat(messages=[{"role": "user", "content": "test"}], max_tokens=1000)
    except AuthenticationError as e:
        print(f"❌ AuthenticationError: {str(e)[:50]}...")
        print("   (Not retried - fix your API key)\n")


def test_validation_error():
    """Test validation error handling."""
    print("Test 2: Excessive token request")
    try:
        client = LLMClient(model="openai/gpt-6-luna")
        client.chat(
            messages=[{"role": "user", "content": "test"}], max_tokens=10_000_000  # Way over limit
        )
    except (ValidationError, ContextWindowExceededError) as e:
        print(f"❌ {type(e).__name__}: {str(e)[:50]}...")
        print("   (Retries do not help - reduce max_tokens)\n")


def test_model_not_found():
    """Test model not found error handling."""
    print("Test 3: Invalid model name")
    try:
        client = LLMClient(model="openai/gpt-nonexistent-model")
        client.chat(messages=[{"role": "user", "content": "test"}], max_tokens=1000)
    except ModelNotFoundError as e:
        print(f"❌ ModelNotFoundError: {str(e)[:50]}...")
        print("   (Not retried - check model name)\n")


def test_rate_limit_handling():
    """
    Test rate limit handling with automatic retry.
    Note: This won't actually trigger a rate limit in normal usage.
    """
    print("Test 4: Normal request (auto-retry enabled)")
    try:
        client = LLMClient(model="openai/gpt-6-luna")
        response = client.chat(messages=[{"role": "user", "content": "Say 'ok'"}], max_tokens=1000)
        print(f"✅ Success: {response.content}")
        print("   (Rate limits and network errors retry automatically with exponential backoff)\n")
    except RateLimitError as e:
        print(f"⚠️  Rate limit still exceeded after 3 retries: {e}\n")


def main():
    print("===== Testing Different Error Scenarios =====\n")

    test_authentication_error()
    test_validation_error()
    test_model_not_found()
    test_rate_limit_handling()

    print("===== Error Handling Summary =====")
    print("✅ AuthenticationError, ContextWindowExceededError, ModelNotFoundError: Not retried")
    print("✅ RateLimitError, NetworkError, ValidationError, ProviderError: Up to 3 retries")
    print("✅ All provider errors mapped to unified exception hierarchy")


if __name__ == "__main__":
    main()
