# Tutorial: Basic Usage

**Get started with llm-connectivity in 5 minutes**

## What You'll Learn

- How to initialize an LLM client
- How to make your first chat completion request
- How to understand the response structure
- How to track usage and costs

## Prerequisites

- Python 3.9+ installed
- API key for at least one provider:
  ```bash
  export OPENAI_API_KEY="your-key-here"
  # OR
  export GOOGLE_AI_API_KEY="your-key-here"
  # OR
  export ANTHROPIC_API_KEY="your-key-here"
  ```
- Install llm-connectivity:
  ```bash
  pip install "llm-connectivity @ git+https://github.com/gmelli/llm-connectivity"
  ```

## Quick Start (5 Lines of Code)

```python
from llm_connectivity import LLMClient

client = LLMClient(model="openai/gpt-6-luna")
response = client.chat(messages=[{"role": "user", "content": "Hello!"}])

print(response.content)  # "Hello! How can I help you today?"
```

**That's it!** You've just made your first LLM API call.

## Step-by-Step Guide

### Step 1: Import and Initialize

```python
from llm_connectivity import LLMClient

# Initialize with model string (format: provider/model-name)
client = LLMClient(model="openai/gpt-6-luna")
```

**Model string format**: `{provider}/{model-name}`
- OpenAI: `"openai/gpt-6-luna"`
- Google: `"google/models/gemini-3.5-flash-lite"`
- Anthropic: `"anthropic/claude-haiku-5-5"`

### Step 2: Make a Chat Request

```python
response = client.chat(
    messages=[
        {"role": "user", "content": "Explain Python in one sentence"}
    ],
    max_tokens=1000  # Limit thinking and answer together
)
```

**Do not set `max_tokens` too low.** Current models think before they answer, and thinking counts against the limit. With a limit of 50 the model can run out before it writes any text, and the reply comes back empty. Use 1000 or more. To get a short answer, ask for one in the prompt.

**Message format**: List of dictionaries with `role` and `content`
- `role`: "user", "assistant", or "system" (put system messages first)
- `content`: Your message text

### Step 3: Access the Response

```python
# Get response text
print(response.content)
# Output: "Python is a high-level programming language..."

# Check which model responded
print(response.model)
# Output: "gpt-6-luna"

# Check provider
print(response.provider)
# Output: "openai"

# Check why the reply ended
print(response.finish_reason)
# Output: "stop"
```

**Finish reason**: Each provider uses its own word when `max_tokens` cut the reply off:
- OpenAI: `"length"`
- Anthropic and Google: `"max_tokens"`

If you see one of these, the text is incomplete or missing. Raise `max_tokens` and try again:

```python
if response.finish_reason in ("length", "max_tokens"):
    print("The reply was cut off - raise max_tokens")
```

### Step 4: Monitor Usage and Costs

```python
# Token usage
print(response.usage)
# Output: {
#   "prompt_tokens": 12,
#   "completion_tokens": 18,
#   "total_tokens": 30
# }

# API cost (in USD)
print(f"Cost: ${response.cost:.6f}")
# Output: "Cost: $0.000010"
```

## Complete Example

```python
from llm_connectivity import LLMClient

def ask_llm(question):
    """Ask a question and get detailed response info."""
    # Initialize client
    client = LLMClient(model="openai/gpt-6-luna")

    # Make request
    response = client.chat(
        messages=[{"role": "user", "content": question}],
        max_tokens=1000
    )

    # Display results
    print(f"Question: {question}")
    print(f"Answer: {response.content}")
    print(f"Provider: {response.provider}")
    print(f"Tokens: {response.usage['total_tokens']}")
    print(f"Cost: ${response.cost:.6f}")

    return response

# Use it
ask_llm("What is machine learning?")
```

## Configuration Options

### API Key Sources

```python
# Option 1: Environment variable (recommended)
import os
os.environ["OPENAI_API_KEY"] = "your-key"
client = LLMClient(model="openai/gpt-6-luna")

# Option 2: Direct initialization (provider object)
from llm_connectivity.providers.openai_adapter import OpenAIAdapter

adapter = OpenAIAdapter(api_key="your-key")
client = LLMClient(provider=adapter)
```

### Request Parameters

```python
response = client.chat(
    messages=[...],

    # Optional parameters:
    max_tokens=1000,       # Limit thinking and answer together
)
```

There is also a `temperature` parameter. Leave it out unless you know that the model accepts it. Claude ignores it with a `UserWarning`. Many current OpenAI models accept only the default of 1.0 and raise `ValidationError` for any other value.

## Common Response Fields

Every `ChatResponse` includes:

| Field | Type | Description |
|-------|------|-------------|
| `content` | str | The response text |
| `model` | str | Model that generated response |
| `provider` | str | Provider name ("openai", "google", "anthropic") |
| `usage` | dict | Token counts (prompt, completion, total) |
| `cost` | float or None | Estimated cost in USD. `None` if the package has no price for the model |
| `finish_reason` | str | Why the reply ended (see Step 3) |

## Working Example

See [`docs/examples/basic_chat.py`](../examples/basic_chat.py) for a complete, runnable example.

Run it from a copy of the repository, because `pip install` does not include the examples:
```bash
git clone https://github.com/gmelli/llm-connectivity.git
cd llm-connectivity
python docs/examples/basic_chat.py
```

## Key Takeaways

✅ **Simple initialization**: `LLMClient(model="provider/model-name")`
✅ **Unified API**: Same `.chat()` method for all providers
✅ **Rich responses**: Content, usage, cost, provider info
✅ **Error handling**: Built-in exception types and retry logic

## Next Steps

- [Tutorial 02: Provider Switching](02-provider-switching.md) - Switch providers with <1 line change
- [Tutorial 03: Error Handling](03-error-handling.md) - Handle failures gracefully
- [Tutorial 05: Cost Optimization](05-cost-optimization.md) - Minimize API costs

---

**Next**: [Tutorial 02: Provider Switching](02-provider-switching.md)
