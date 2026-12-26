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
├── AuthenticationError      # Wrong or missing API key
├── RateLimitError          # Too many requests (retried)
├── ContextWindowExceededError  # Input too long
├── ValidationError         # Invalid parameters
├── NetworkError           # Connection issues (retried)
│   └── RequestTimeoutError  # Timeout (retried once)
├── ProviderError          # Provider-specific errors (retried)
├── ModelNotFoundError     # Invalid model name
└── InsufficientCreditsError  # Account without credits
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

A **missing** key raises `AuthenticationError` too, already when you create the client.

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

### 4. ValidationError

```python
from llm_connectivity.errors import ValidationError

try:
    client = LLMClient(model="openai/gpt-6-luna")
    response = client.chat(
        messages=[{"role": "user", "content": "test"}],
        max_tokens=10_000_000  # Exceeds model limit!
    )
except ValidationError as e:
    print(f"Fix the parameters: {e}")
    # Action: Lower max_tokens
```

A `temperature` that the model does not accept also raises `ValidationError`. Many current OpenAI models accept only the default of 1.0. For Google, a blocked prompt raises it too.

### 5. InsufficientCreditsError

Your account with the provider has no credits or quota left, or has reached its monthly spend cap. Add credits, raise the cap, or use another provider. A limit that you set yourself in the Claude Console raises `ValidationError` instead, because Anthropic reports it with status 400.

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

A timeout raises `RequestTimeoutError`, which is a `NetworkError` too. It is retried only once, because the provider may bill you for both requests. The default timeout is 600 seconds. To wait less, use `LLMClient(model=..., timeout=120)`.

### 3. ProviderError (Automatic Retry: 1.5x Backoff)

Any other provider error, such as an internal server error or an overloaded model. The waits are 1s, 1.5s and 2.25s.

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
            continue  # Without a key the client raises AuthenticationError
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

Retry behavior is built-in and differentiated by error type. These are the defaults:

| Error Type | Retries | Backoff | Max Delay |
|-----------|---------|---------|-----------|
| `RateLimitError` | 3 | 2x (aggressive) | 120s |
| `NetworkError` | 3 | 1.5x (moderate) | 30s |
| `RequestTimeoutError` | 1 | 1.5x (moderate) | 30s |
| `ProviderError` | 3 | 1.5x (moderate) | 30s |
| Non-retryable | 0 | N/A | N/A |

To change the number, use `LLMClient(model=..., max_retries=1)`. With `max_retries=0` nothing is retried.

Retries are written to the log, not to the screen. To see them:

```python
import logging

logging.basicConfig()
logging.getLogger("llm_connectivity").setLevel(logging.INFO)
```

## Key Takeaways

✅ **Unified hierarchy**: All errors inherit from `LLMError`
✅ **Automatic retry**: Rate limit, network and provider errors retry up to 3 times, timeouts once
✅ **Non-retryable**: Auth, credits, context window, validation and model errors are raised at once
✅ **Graceful degradation**: Implement fallback strategies for resilience

## Next Steps

- [Tutorial 04: Streaming](04-streaming.md) - Real-time token-by-token responses
- [Tutorial 05: Cost Optimization](05-cost-optimization.md) - Minimize API costs

---

**Previous**: [Tutorial 02: Provider Switching](02-provider-switching.md)
**Next**: [Tutorial 04: Streaming](04-streaming.md)
