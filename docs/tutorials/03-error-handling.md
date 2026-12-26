# Tutorial: Error Handling

**Build resilient LLM applications with proper error handling**

## What You'll Learn

- Understand the unified exception hierarchy
- Handle different error types appropriately
- Use automatic retry logic for transient failures
- Implement graceful degradation strategies

## Prerequisites

- Complete [Tutorial 01: Basic Usage](01-basic-usage.md)
- API key configured: `export OPENAI_API_KEY="your-key"`
- `llm-connectivity` installed

## The Exception Hierarchy

All errors inherit from `LLMError` and map to specific failure types:

```
LLMError (base)
├── AuthenticationError      # Wrong API key
├── RateLimitError          # Quota exceeded (retried)
├── ContextWindowExceededError  # Input too long
├── ValidationError         # Invalid parameters (retried)
├── NetworkError           # Connection issues or timeout (retried)
├── ProviderError          # Provider-specific errors (retried)
├── ModelNotFoundError     # Invalid model name
└── InsufficientCreditsError  # Reserved, not raised yet
```

## Non-Retryable Errors

These errors are raised at once, because automatic retry won't help:

### 1. AuthenticationError

```python
from llm_connectivity import LLMClient
from llm_connectivity.errors import AuthenticationError

try:
    client = LLMClient(model="openai/gpt-6-luna")  # Wrong key in OPENAI_API_KEY
    response = client.chat(messages=[{"role": "user", "content": "test"}])
except AuthenticationError as e:
    print(f"Fix your API key: {e}")
    # Action: Set correct API key in environment
```

A **missing** key does not raise `AuthenticationError`:
- OpenAI: `openai.OpenAIError` when you create the client
- Google: `ValueError` when you create the client
- Anthropic: `ProviderError` on the first request

The first two are not `LLMError`s. Check that the key is set before you create the client.

### 2. ContextWindowExceededError

The input, alone or together with `max_tokens`, does not fit the model. Shorten it, split it or lower `max_tokens`.

### 3. ModelNotFoundError

```python
from llm_connectivity.errors import ModelNotFoundError

try:
    client = LLMClient(model="openai/gpt-nonexistent")
    response = client.chat(messages=[...])
except ModelNotFoundError as e:
    print(f"Check model name: {e}")
    # Action: Use valid model string
```

Models that the provider has retired raise this error too. Replace them with a current model.

## Retryable Errors (Automatic Retry)

`client.chat()` retries these errors automatically. `client.chat_stream()` does not retry.

### 1. RateLimitError (Automatic Retry: 2x Backoff)

```python
from llm_connectivity import LLMClient

# Rate limits handled automatically!
client = LLMClient(model="openai/gpt-6-luna")

# If rate limited:
# - Attempt 1: Initial request
# - Wait 1s (2^0)
# - Attempt 2: Retry
# - Wait 2s (2^1)
# - Attempt 3: Retry
# - Wait 4s (2^2)
# - Attempt 4: Final retry
response = client.chat(messages=[...])  # Succeeds or raises after 3 retries
```

### 2. NetworkError (Automatic Retry: 1.5x Backoff)

```python
# Network issues retry automatically with moderate backoff
# - Attempt 1: Initial request
# - Wait 2s (2 * 1.5^0)
# - Attempt 2: Retry
# - Wait 3s (2 * 1.5^1)
# - Attempt 3: Retry
# - Wait 4.5s (2 * 1.5^2)
# - Attempt 4: Final retry
response = client.chat(messages=[...])
```

A timeout is a `NetworkError` too. The default timeout is 600 seconds for OpenAI and Anthropic. To wait less, use `LLMClient(model=..., timeout=120)`. The Google adapter ignores `timeout`.

### 3. ValidationError (Automatic Retry: Linear Backoff)

```python
from llm_connectivity.errors import ValidationError

try:
    client = LLMClient(model="openai/gpt-6-luna")
    response = client.chat(
        messages=[{"role": "user", "content": "test"}],
        max_tokens=10_000_000  # Exceeds model limit!
    )
except ValidationError as e:
    # Raised after 3 retries (1s, 2s, 3s)
    print(f"Fix the parameters: {e}")
    # Action: Lower max_tokens
```

The retries send the same request, so they do not help here. You have to change the request.

A `temperature` that the model does not accept also raises `ValidationError`. Many current OpenAI models accept only the default of 1.0.

### 4. ProviderError (Automatic Retry: 1.5x Backoff)

Any other provider error, such as an internal server error. The waits are 1s, 1.5s and 2.25s.

## Handling Errors Explicitly

### Catch Specific Exceptions

```python
from llm_connectivity import LLMClient
from llm_connectivity.errors import (
    AuthenticationError,
    RateLimitError,
    NetworkError,
    ModelNotFoundError,
)

def safe_chat(prompt):
    """Chat with comprehensive error handling."""
    try:
        client = LLMClient(model="openai/gpt-6-luna")
        return client.chat(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1000
        )

    except AuthenticationError:
        print("❌ Invalid API key - check environment variable")
        return None

    except ModelNotFoundError:
        print("❌ Model not found - check model string")
        return None

    except RateLimitError:
        print("❌ Rate limit exceeded even after retries")
        # Already retried 3 times automatically
        return None

    except NetworkError:
        print("❌ Network error persisted after retries")
        return None

    except Exception as e:
        # For example a missing API key
        print(f"❌ Unexpected error: {e}")
        return None

# Use it
response = safe_chat("Hello")
if response:
    print(response.content)
```

### Catch All LLM Errors

```python
from llm_connectivity.errors import LLMError

try:
    client = LLMClient(model="openai/gpt-6-luna")
    response = client.chat(messages=[...])
except LLMError as e:
    # Catches ALL llm-connectivity errors
    print(f"LLM error: {e}")
    print(f"Provider: {e.provider}")
    print(f"Original error: {e.provider_error}")
```

## Graceful Degradation

### Strategy 1: Fallback to Cheaper Model

```python
def chat_with_fallback(prompt):
    """Try expensive model, fall back to cheaper if rate limited."""
    models = [
        "openai/gpt-6.2-sol",      # Try premium model first
        "openai/gpt-6-luna",       # Fall back to cheaper
    ]

    for model in models:
        try:
            client = LLMClient(model=model)
            return client.chat(messages=[{"role": "user", "content": prompt}])
        except RateLimitError:
            print(f"{model} rate limited, trying next...")
            continue

    raise RuntimeError("All models rate limited!")
```

### Strategy 2: Fallback to Different Provider

```python
import os

def chat_with_provider_fallback(prompt):
    """Try primary provider, fall back to alternatives."""
    providers = [
        ("OPENAI_API_KEY", "openai/gpt-6-luna"),
        ("GOOGLE_AI_API_KEY", "google/models/gemini-3.5-flash-lite"),
        ("ANTHROPIC_API_KEY", "anthropic/claude-haiku-5-5"),
    ]

    for key, model in providers:
        if not os.getenv(key):
            continue  # Without a key the client raises an error
        try:
            client = LLMClient(model=model)
            return client.chat(messages=[{"role": "user", "content": prompt}])
        except (RateLimitError, NetworkError, AuthenticationError):
            print(f"{model} failed, trying next...")
            continue

    raise RuntimeError("All providers failed!")
```

### Strategy 3: Retry with Reduced Tokens

```python
from llm_connectivity.errors import ContextWindowExceededError

def chat_with_auto_truncate(prompt, max_tokens=16000):
    """Retry with reduced tokens if context exceeded."""
    client = LLMClient(model="openai/gpt-6-luna")

    while max_tokens >= 1000:  # Less leaves no room for thinking
        try:
            return client.chat(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens
            )
        except ContextWindowExceededError:
            max_tokens //= 2  # Halve token limit
            print(f"Retrying with max_tokens={max_tokens}")

    raise ValueError("Cannot fit request even with minimal tokens")
```

## Complete Working Example

See [`docs/examples/error_handling.py`](../examples/error_handling.py) for demonstrations of all error types.

Run it from a copy of the repository, because `pip install` does not include the examples:
```bash
git clone https://github.com/gmelli/llm-connectivity.git
cd llm-connectivity
python docs/examples/error_handling.py
```

## Retry Configuration

Retry behavior is built-in and differentiated by error type:

| Error Type | Retries | Backoff | Max Delay |
|-----------|---------|---------|-----------|
| `RateLimitError` | 3 | 2x (aggressive) | 120s |
| `NetworkError` | 3 | 1.5x (moderate) | 30s |
| `ValidationError` | 3 | 1x (linear) | 10s |
| `ProviderError` | 3 | 1.5x (moderate) | 30s |
| Non-retryable | 0 | N/A | N/A |

## Key Takeaways

✅ **Unified hierarchy**: All errors inherit from `LLMError`
✅ **Automatic retry**: Rate limit, network, validation and provider errors retry up to 3 times
✅ **Non-retryable**: Auth, context window and model errors are raised at once
✅ **Graceful degradation**: Implement fallback strategies for resilience

## Next Steps

- [Tutorial 04: Streaming](04-streaming.md) - Real-time token-by-token responses
- [Tutorial 05: Cost Optimization](05-cost-optimization.md) - Minimize API costs

---

**Previous**: [Tutorial 02: Provider Switching](02-provider-switching.md)
**Next**: [Tutorial 04: Streaming](04-streaming.md)
