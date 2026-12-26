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

**Raises:** `ValueError` if neither `model` nor `provider` specified. [`AuthenticationError`](#authenticationerror) if the API key is missing

**Options of all adapters:** Pass these to `LLMClient` together with a model string, or to the adapter.

| Option | Default | Description |
|--------|---------|-------------|
| `api_key` | from the environment | See [Environment Variables](#environment-variables) |
| `base_url` | the provider's API | Address of a proxy or of your own server |
| `timeout` | `600.0` | Seconds to wait for a reply. Models that think can take minutes. After a timeout, `chat()` and `embed()` send the request once more unless retries are off, and the provider may bill both. Then `NetworkError` is raised. `chat_stream()` sends it once |
| `max_retries` | `3` | How often a failed request is sent again. `0` turns retries off. See [Retry Strategies](#retry-strategies) |

```python
client = LLMClient(model="openai/gpt-6-luna", timeout=120, max_retries=1)
```

**Closing:** `client.close()` closes the connections to the provider. A `with` statement does it for you:

```python
with LLMClient(model="openai/gpt-6-luna") as client:
    response = client.chat(messages=[{"role": "user", "content": "Hello!"}])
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
| `model` | `str` (optional) | `None` | Override model (if using provider object). Without it, a provider object uses its adapter's default. See [Model String Format](#model-string-format) |
| `max_tokens` | `int` (optional) | `None` | Maximum completion tokens, including the ones the model spends thinking. When not set, Claude gets 16000 and the other providers get no limit from this package |
| `temperature` | `float` (optional) | `1.0` | Sampling temperature. Depends on the provider, see below |
| `**kwargs` | `Any` | | Further parameters of the provider's own API, see below |

**Default models** (provider object, no `model`): `gpt-6-luna` (OpenAI), `claude-opus-5-6` (Anthropic), `models/gemini-3.8-flash` (Google).

**`max_tokens`:** Current models think before they answer, and thinking counts against the limit. With a small limit the reply can be cut off before any text appears. Use 1000 or more, and check `finish_reason`. OpenAI models get the limit as `max_completion_tokens`; other models behind your own `base_url` get it as `max_tokens`.

**`temperature`:**

| Provider | Values other than `1.0` |
|----------|-------------------------|
| OpenAI | Passed on. Many current models accept only `1.0`; the call then raises `ValidationError` |
| Anthropic | Ignored, with a `UserWarning`. Claude no longer accepts a temperature |
| Google | Passed on (0.0-2.0) |

`1.0` itself is the default of the current models, so it is not sent to them.

**Further parameters:** OpenAI and Anthropic get them as they are. For Google they are the fields of `google.genai.types.GenerateContentConfig`. This is how you ask Google for JSON:

```python
client = LLMClient(model="google/models/gemini-3.8-flash")
response = client.chat(
    messages=[{"role": "user", "content": "Name a city in Italy"}],
    response_mime_type="application/json",
    response_schema={"type": "OBJECT", "properties": {"name": {"type": "STRING"}}},
)
```

Python functions that you pass to Google as `tools` are described to the model but not called. Read the model's request from `response.raw_response.function_calls`.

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

**Raises:** `LLMError` and subclasses - See [Exceptions](#exceptions). `ValueError` if `model` names another provider than the client's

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
| `model` | `str` (optional) | Override embedding model |
| `**kwargs` | `Any` | Further parameters of the provider's own API, see below |

**Default models** (no `model`, and the client was created with a provider object or a chat model of OpenAI or Google): `text-embedding-3-small` (OpenAI), `models/gemini-embedding-001` (Google).

**Further parameters:** OpenAI gets them as they are. For Google they are the fields of `google.genai.types.EmbedContentConfig`:

```python
embedder = LLMClient(model="google/models/gemini-embedding-001")
response = embedder.embed(
    ["First text", "Second text"],
    task_type="RETRIEVAL_DOCUMENT",
    output_dimensionality=768,
    http_options={"timeout": 30000},  # Milliseconds, for this call only
)
```

Give a per-call `http_options` timeout of at least `10000`. The library tells Google the limit, and users report that Google refuses one below 10 seconds.

`task_type` must be a full name, in upper or lower case. It is sent in uppercase.

**Long lists:** For Google, a list of more than 100 texts is sent in several requests of up to 100 texts, one after the other. Each request is retried on its own. An empty list sends no request and returns no embeddings. For OpenAI, the list is sent as it is.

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

**Thinking:** The tokens that a model spends thinking are part of `completion_tokens`, and are billed as output.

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
    raw_response: Any               # Raw provider response
```

**Example:**
```python
embedder = LLMClient(model="openai/text-embedding-3-small")
response = embedder.embed("Hello world")
print(len(response.embeddings))          # 1 (single text)
print(len(response.embeddings[0]))       # 1536 (text-embedding-3-small), 3072 (gemini-embedding-001)
```

**Usage for Google:** The token count is estimated from the length of the text, unless the `google-genai` library reports one. Its releases for Python 3.9 and 3.10 do not.

**Raw response for Google:** After more than 100 texts, `raw_response` is a list with one reply per request.

---

## Exceptions

All exceptions inherit from `LLMError` base class.

### Exception Hierarchy

```
LLMError (base)
├── AuthenticationError         # Wrong or missing API key
├── RateLimitError             # Too many requests (retried)
├── ContextWindowExceededError # Input too long
├── ValidationError            # Invalid parameters
├── NetworkError               # Connection issues (retried)
│   └── RequestTimeoutError    # Timeout (retried once)
├── ProviderError              # Generic provider error (retried)
├── ModelNotFoundError         # Invalid model name
└── InsufficientCreditsError   # Account without credits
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

A timeout raises `RequestTimeoutError`, which is a `NetworkError`. It is retried once at most. HTTP status 408 and 504 count as timeouts too.

#### ProviderError

Any other provider error, such as an internal server error or an overloaded model.

**Retry Behavior:** 3 retries, 1.5x exponential backoff (1s, 1.5s, 2.25s)

### Non-Retryable Errors

These errors are raised at once:

#### AuthenticationError

Wrong or missing API key - check environment variable. A missing key raises the error when you create the client, a wrong key on the first request.

The error for a missing key is also a `ValueError`, so older code that catches one for Google still works.

#### ValidationError

Invalid parameters, such as a `max_tokens` above the model's limit or a `temperature` that the model does not accept. Google also raises it for a prompt that it blocks. Fix the request.

#### InsufficientCreditsError

The account has no credits or quota left, or has reached its spend cap. It is raised for OpenAI's code `insufficient_quota`, for Anthropic's `billing_error` and monthly spend cap (code `enforced_spend_limit_reached`), and for HTTP status 402. Google reports a used-up quota as a rate limit, so that raises `RateLimitError`.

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

These are the defaults:

| Error Type | Max Retries | Backoff Multiplier | Min Delay | Max Delay |
|-----------|-------------|-------------------|-----------|-----------|
| `RateLimitError` | 3 | 2.0 (aggressive) | 1s | 120s |
| `NetworkError` | 3 | 1.5 (moderate) | 2s | 30s |
| `RequestTimeoutError` | 1 | 1.5 (moderate) | 2s | 30s |
| `ProviderError` | 3 | 1.5 (moderate) | 1s | 30s |
| Non-retryable | 0 | N/A | N/A | N/A |

### Backoff Calculation

**Exponential backoff formula:**
```
delay = min_delay * (multiplier ** (attempt - 1))
delay = min(delay, max_delay)  # Clamp to maximum
```

**Example (RateLimitError):**
- Attempt 1: `1.0 * (2.0 ** 0)` = 1.0s delay
- Attempt 2: `1.0 * (2.0 ** 1)` = 2.0s delay
- Attempt 3: `1.0 * (2.0 ** 2)` = 4.0s delay
- Total: 3 retries over 7 seconds

### Changing or Disabling Retry

Set `max_retries` when you create the client. With `0` every error is raised at once, so you can use your own retry logic:

```python
client = LLMClient(model="openai/gpt-6-luna", max_retries=0)
```

A higher number applies to all retried errors except timeouts, which are retried once at most.

### Seeing Retries

The package itself prints nothing. Retries are logged at level `INFO`, and estimated prompt tokens at level `DEBUG`:

```python
import logging

logging.basicConfig()
logging.getLogger("llm_connectivity").setLevel(logging.INFO)
```

The libraries of the providers can still write warnings of their own. Two are known for `google-genai`:

- On Python 3.9 it can warn about "non-text parts" when you use `response_schema`. The reply is complete all the same.
- On Python 3.9 and 3.10 it warns when both `GOOGLE_API_KEY` and `GEMINI_API_KEY` are set. This package uses neither of them.

---

## Model String Format

All models use the pattern: `{provider}/{model-name}`

In `chat()`, `chat_stream()` and `embed()` you can leave out the provider. Only `openai/`, `anthropic/` and `google/` are taken as a provider. Any other prefix is part of the name, such as `meta-llama/Llama-3.3-70B` on your own server. A model of another provider than the client's raises `ValueError`.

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
