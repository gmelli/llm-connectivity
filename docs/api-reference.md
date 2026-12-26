# API Reference

Complete reference for the `llm-connectivity` public API.

## Table of Contents

- [LLMClient](#llmclient) - Main client interface
- [Response Objects](#response-objects) - ChatResponse, StreamChunk, EmbeddingResponse
- [Exceptions](#exceptions) - Error handling
- [Retry Strategies](#retry-strategies) - Automatic retry configuration

---

## LLMClient

The main entry point for all LLM operations. Supports multiple providers with a unified interface.

### Initialization

```python
from llm_connectivity import LLMClient

# Approach 1: Model string (recommended)
client = LLMClient(model="provider/model-name")

# Approach 2: Provider object (advanced)
from llm_connectivity.providers.openai_adapter import OpenAIAdapter
adapter = OpenAIAdapter(api_key="...", timeout=120)
client = LLMClient(provider=adapter)
```

#### Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `model` | `str` (optional) | Model string in format `"provider/model-name"` |
| `provider` | `Adapter` (optional) | Pre-configured provider adapter instance |
| `**kwargs` | `Any` | Additional arguments passed to provider adapter |

**Supported Providers:**
- `openai/*` - OpenAI models (`gpt-6-luna`, `gpt-6.2-sol`, etc.)
- `google/models/*` - Google Gemini models
- `anthropic/*` - Anthropic Claude models

**Raises:** `ValueError` if neither `model` nor `provider` specified. For OpenAI and Google, a missing API key also raises an error here, see [AuthenticationError](#authenticationerror)

**`timeout`:** Seconds to wait for a reply. The default is 600 for OpenAI and Anthropic, because models that think can take minutes. After a timeout the request is sent again, up to 3 times, before `NetworkError` is raised. The Google adapter accepts `timeout` but ignores it.

```python
client = LLMClient(model="openai/gpt-6-luna", timeout=120)
```

---

### chat()

Send a chat completion request.

```python
response = client.chat(
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=1000
)
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `messages` | `list[dict]` | *required* | Chat messages in OpenAI format |
| `model` | `str` (optional) | `None` | Override model (if using provider object). Without it, a provider object uses its adapter's default |
| `max_tokens` | `int` (optional) | `None` | Maximum completion tokens, including the ones the model spends thinking. When not set, Claude gets 16000 and the other providers get no limit from this package |
| `temperature` | `float` (optional) | `1.0` | Sampling temperature. Depends on the provider, see below |

**Default models** (provider object, no `model`): `gpt-6-luna` (OpenAI), `claude-opus-5-6` (Anthropic), `models/gemini-3.8-flash` (Google).

**`max_tokens`:** Current models think before they answer, and thinking counts against the limit. With a small limit the reply can be cut off before any text appears. Use 1000 or more, and check `finish_reason`. OpenAI models get the limit as `max_completion_tokens`; other models behind your own `base_url` get it as `max_tokens`.

**`temperature`:**

| Provider | Values other than `1.0` |
|----------|-------------------------|
| OpenAI | Passed on. Many current models accept only `1.0`; the call then raises `ValidationError` |
| Anthropic | Ignored, with a `UserWarning`. Claude no longer accepts a temperature |
| Google | Passed on (0.0-2.0) |

**Message Format:**
```python
[
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "User message"},
    {"role": "assistant", "content": "Previous response"}
]
```

Put system messages first. This works for all providers: Claude gets them in its `system` parameter, and Google gets them at the start of the prompt.

**Returns:** `ChatResponse` - See [Response Objects](#response-objects)

**Raises:** `LLMError` and subclasses - See [Exceptions](#exceptions)

---

### chat_stream()

Stream chat completion response token-by-token.

```python
for chunk in client.chat_stream(
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=1000
):
    print(chunk.content, end='', flush=True)
```

#### Parameters

Same as [`chat()`](#chat)

**Returns:** `Iterator[StreamChunk]` - Iterator of stream chunks

**Raises:** `LLMError` and subclasses

---

### embed()

Generate embeddings for text (OpenAI and Google only).

```python
embedder = LLMClient(model="openai/text-embedding-3-small")
response = embedder.embed("Hello world")  # or list of texts
```

#### Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `texts` | `str` or `list[str]` | Text(s) to embed |
| `model` | `str` (optional) | Override embedding model. Needed when the client was created with a chat model |

**Default models** (provider object, no `model`): `text-embedding-3-small` (OpenAI), `models/gemini-embedding-001` (Google).

**Returns:** `EmbeddingResponse` - See [Response Objects](#response-objects)

**Raises:** `AttributeError` if provider doesn't support embeddings (Anthropic)

---

## Response Objects

### ChatResponse

Returned by `chat()` method.

```python
@dataclass
class ChatResponse:
    content: str                # Response text
    model: str                  # Model that generated response
    usage: dict[str, int]       # Token usage stats
    cost: Optional[float]       # Estimated cost in USD, None if the price is not known
    provider: str               # Provider name
    raw_response: Any           # Raw provider response
    finish_reason: Optional[str]  # Why the reply ended
```

**Finish Reason:** The provider's own word for why the reply ended.

| Provider | Finished normally | Cut off by `max_tokens` |
|----------|-------------------|-------------------------|
| OpenAI | `"stop"` | `"length"` |
| Anthropic | `"end_turn"` | `"max_tokens"` |
| Google | `"stop"` | `"max_tokens"` |

A reply that was cut off may be empty, because the model can use up the limit while thinking. If Google blocks a reply, `finish_reason` is `"safety"` or a similar word, and `content` holds a `[Response blocked by Google safety filters: ...]` message instead of text.

**Usage Dict:**
```python
{
    "prompt_tokens": 10,
    "completion_tokens": 20,
    "total_tokens": 30
}
```

**Example:**
```python
response = client.chat(messages=[...])
print(response.content)        # "Hello! How can I help?"
print(response.usage)          # {"prompt_tokens": 10, ...}
print(f"{response.cost:.6f}")  # 0.000011 (10 + 20 tokens on gpt-6-luna)
print(response.finish_reason)  # "stop"
```

**Cost:** Calculated from a built-in price list. It is `None` for a model that is not listed, such as `gemini-2.5-flash`, so check for `None` before you format it or add it up. A dated version, such as `gpt-4o-mini-2024-07-18`, gets the price of the listed model.

**Cost for Google:** Google token counts are estimated from the length of the text. They leave out thinking, so the real cost can be higher than `response.cost`.

---

### StreamChunk

Yielded by `chat_stream()` iterator.

```python
@dataclass
class StreamChunk:
    content: str                    # Token(s) in this chunk
    finish_reason: Optional[str]    # "stop", "max_tokens", etc. (final chunk only)
    raw_chunk: Any                  # Raw provider chunk
```

**Finish Reason when streaming:** The final chunk carries the reason, in the same words as [`ChatResponse`](#chatresponse). Its `content` may be empty.

**Example:**
```python
for chunk in client.chat_stream(messages=[...]):
    if chunk.content:
        print(chunk.content, end='')
    if chunk.finish_reason:
        print(f"\nFinished: {chunk.finish_reason}")
```

---

### EmbeddingResponse

Returned by `embed()` method.

```python
@dataclass
class EmbeddingResponse:
    embeddings: list[list[float]]   # List of embedding vectors
    model: str                      # Embedding model used
    usage: dict[str, int]           # Token usage
    cost: Optional[float]           # Estimated cost in USD
    provider: str                   # Provider name
```

**Example:**
```python
embedder = LLMClient(model="openai/text-embedding-3-small")
response = embedder.embed("Hello world")
print(len(response.embeddings))          # 1 (single text)
print(len(response.embeddings[0]))       # 1536 (text-embedding-3-small), 3072 (gemini-embedding-001)
```

---

## Exceptions

All exceptions inherit from `LLMError` base class.

### Exception Hierarchy

```
LLMError (base)
├── AuthenticationError         # Wrong API key
├── RateLimitError             # Quota exceeded (retried)
├── ContextWindowExceededError # Input too long
├── ValidationError            # Invalid parameters (retried)
├── NetworkError               # Connection issues or timeout (retried)
├── ProviderError              # Generic provider error (retried)
├── ModelNotFoundError         # Invalid model name
└── InsufficientCreditsError   # Reserved, not raised yet
```

### LLMError (Base Class)

```python
class LLMError(Exception):
    def __init__(
        self,
        message: str,
        provider: Optional[str] = None,
        provider_error: Optional[Exception] = None,
        details: Optional[dict] = None
    )
```

Use `str(e)` for the error text.

**Attributes:**
- `provider` (`str`) - Provider name ("openai", "google", "anthropic")
- `provider_error` (`Exception`) - Original provider exception
- `details` (`dict`) - Additional error context

### Retryable Errors

`chat()` and `embed()` retry these errors automatically. `chat_stream()` does not retry.

#### RateLimitError

```python
from llm_connectivity.errors import RateLimitError

try:
    response = client.chat(messages=[...])
except RateLimitError as e:
    # Already retried 3 times automatically
    print(f"Rate limit: {e}")
```

**Retry Behavior:** 3 retries, 2x exponential backoff (1s, 2s, 4s)

#### NetworkError

```python
from llm_connectivity.errors import NetworkError

try:
    response = client.chat(messages=[...])
except NetworkError as e:
    # Already retried 3 times automatically
    print(f"Network error: {e}")
```

**Retry Behavior:** 3 retries, 1.5x exponential backoff (2s, 3s, 4.5s)

#### ValidationError

Invalid parameters, such as a `max_tokens` above the model's limit or a `temperature` that the model does not accept. The retries send the same request, so they do not help. Fix the parameters.

**Retry Behavior:** 3 retries, linear backoff (1s, 2s, 3s)

#### ProviderError

Any other provider error, such as an internal server error.

**Retry Behavior:** 3 retries, 1.5x exponential backoff (1s, 1.5s, 2.25s)

### Non-Retryable Errors

These errors are raised at once:

#### AuthenticationError

Wrong API key - check environment variable. A missing key raises a different error:

| Provider | Error when the key is missing |
|----------|-------------------------------|
| OpenAI | `openai.OpenAIError` when you create the client. Not an `LLMError` |
| Google | `ValueError` when you create the client. Not an `LLMError` |
| Anthropic | `ProviderError` on the first request |

#### ContextWindowExceededError

The input, alone or together with `max_tokens`, does not fit the model - shorten it or lower `max_tokens`.

#### ModelNotFoundError

Invalid model name - check model string format. Models that the provider has retired raise this error too.

### Catching All LLM Errors

```python
from llm_connectivity.errors import LLMError

try:
    response = client.chat(messages=[...])
except LLMError as e:
    print(f"Provider: {e.provider}")
    print(f"Error: {e}")
    print(f"Original: {e.provider_error}")
```

---

## Retry Strategies

Automatic retry with differentiated exponential backoff.

### Retry Configuration

| Error Type | Max Retries | Backoff Multiplier | Min Delay | Max Delay |
|-----------|-------------|-------------------|-----------|-----------|
| `RateLimitError` | 3 | 2.0 (aggressive) | 1s | 120s |
| `NetworkError` | 3 | 1.5 (moderate) | 2s | 30s |
| `ValidationError` | 3 | 1.0 (linear) | 1s | 10s |
| `ProviderError` | 3 | 1.5 (moderate) | 1s | 30s |
| Non-retryable | 0 | N/A | N/A | N/A |

### Backoff Calculation

**Exponential backoff formula:**
```
delay = min_delay * (multiplier ** (attempt - 1))
delay = min(delay, max_delay)  # Clamp to maximum
```

With a multiplier of 1.0 the delay is `min_delay * attempt`.

**Example (RateLimitError):**
- Attempt 1: `1.0 * (2.0 ** 0)` = 1.0s delay
- Attempt 2: `1.0 * (2.0 ** 1)` = 2.0s delay
- Attempt 3: `1.0 * (2.0 ** 2)` = 4.0s delay
- Total: 3 retries over 7 seconds

### Disabling Retry

Retry is built-in and cannot be disabled per-request. To implement custom retry logic, catch the exception and handle it yourself.

---

## Model String Format

All models use the pattern: `{provider}/{model-name}`

### OpenAI Models

```python
"openai/gpt-6.3-astra"
"openai/gpt-6.2-sol"
"openai/gpt-6-luna"
"openai/text-embedding-3-small"  # Embeddings
"openai/text-embedding-3-large"  # Embeddings
```

### Google Models

```python
"google/models/gemini-3.8-flash"
"google/models/gemini-3.5-flash-lite"
"google/models/gemini-embedding-001"  # Embeddings
```

### Anthropic Models

```python
"anthropic/claude-opus-5-6"
"anthropic/claude-sonnet-5-6"
"anthropic/claude-haiku-5-5"
```

---

## Environment Variables

API keys are loaded from environment variables:

```bash
# OpenAI
export OPENAI_API_KEY="sk-..."

# Google
export GOOGLE_AI_API_KEY="AIza..."

# Anthropic
export ANTHROPIC_API_KEY="sk-ant-..."
```

Alternatively, pass API keys explicitly:

```python
from llm_connectivity.providers.openai_adapter import OpenAIAdapter

adapter = OpenAIAdapter(api_key="sk-...")
client = LLMClient(provider=adapter)
```

---

## Complete Examples

See the [`examples/`](examples/) directory for working code samples:

- [`basic_chat.py`](examples/basic_chat.py) - Basic usage
- [`provider_switching.py`](examples/provider_switching.py) - Provider switching
- [`error_handling.py`](examples/error_handling.py) - Exception handling
- [`streaming.py`](examples/streaming.py) - Streaming responses
- [`cost_optimization.py`](examples/cost_optimization.py) - Cost optimization

---

## Additional Resources

- [Tutorial 01: Basic Usage](tutorials/01-basic-usage.md)
- [Tutorial 02: Provider Switching](tutorials/02-provider-switching.md)
- [Tutorial 03: Error Handling](tutorials/03-error-handling.md)
- [Tutorial 04: Streaming](tutorials/04-streaming.md)
- [Tutorial 05: Cost Optimization](tutorials/05-cost-optimization.md)

---

**Version:** v0.1.0-alpha
**Last Updated:** 2026-12-25
