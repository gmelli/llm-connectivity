# Tutorial: Cost Optimization

**Minimize LLM API costs while maintaining quality**

## What You'll Learn

- Choose the most cost-effective models
- Set appropriate token limits
- Monitor and track spending
- Optimize prompts for lower costs

## Prerequisites

- Complete [Tutorial 01: Basic Usage](01-basic-usage.md)
- API keys for multiple providers (for price comparison)
- `llm-connectivity` installed

## Understanding LLM Pricing

LLM APIs charge per token (roughly 4 characters = 1 token):

### Price Comparison (as of 2026-12-25)

| Model | Input (per 1M tokens) | Output (per 1M tokens) | Relative Cost |
|-------|---------------------|----------------------|---------------|
| `gpt-6.3-astra` | $8.00 | $40.00 | Very High |
| `gpt-6.2-sol` | $2.00 | $10.00 | High |
| **`gpt-6-luna`** | **$0.10** | **$0.50** | **Lowest** ⭐ |
| `claude-opus-5-6` | $4.00 | $20.00 | Very High |
| `claude-sonnet-5-6` | $2.00 | $10.00 | High |
| **`claude-haiku-5-5`** | **$0.10** | **$0.50** | **Lowest** ⭐ |
| `gemini-3.8-flash` (price from 2027-01-01) | $1.50 | $7.50 | Medium |
| **`gemini-3.5-flash-lite`** | **$0.30** | **$2.50** | **Low** ⭐ |

**Key Insight**: Per token, the cheapest models cost 20-80x less than the high-priced ones!

These models think before they answer, and thinking is part of the output tokens. A model that thinks longer costs more for the same answer.

## Strategy 1: Choose Cost-Effective Models

### Use Case-Appropriate Models

```python
from llm_connectivity import LLMClient

# Simple tasks: Use cheapest models
def simple_task(prompt):
    """Classification, extraction, simple Q&A"""
    client = LLMClient(model="openai/gpt-6-luna")  # Cheapest!
    return client.chat(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1000
    )

# Complex tasks: Use capable but not premium
def complex_task(prompt):
    """Reasoning, analysis, creative writing"""
    client = LLMClient(model="google/models/gemini-3.5-flash-lite")  # Still low cost
    return client.chat(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=4000
    )

# Critical tasks only: Premium models
def critical_task(prompt):
    """Mission-critical, high-stakes decisions"""
    client = LLMClient(model="openai/gpt-6.2-sol")  # Use sparingly!
    return client.chat(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=4000
    )
```

### Cost Comparison Example

```python
def compare_costs():
    """See actual cost differences."""
    prompt = "Explain AI in one sentence"
    models = [
        "openai/gpt-6-luna",                    # Cheapest
        "google/models/gemini-3.5-flash-lite",  # Low cost
        "openai/gpt-6.2-sol",                   # Premium
    ]

    for model in models:
        client = LLMClient(model=model)
        response = client.chat(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1000
        )
        print(f"{model}: ${response.cost:.6f}")

    # Prints one cost per model.
    # Per token, gpt-6.2-sol costs 20x as much as gpt-6-luna.
```

The Google cost can be too low in this comparison. The package estimates Google token counts from the length of the text and leaves out thinking.

## Strategy 2: Limit Token Usage

### Set Appropriate max_tokens

```python
client = LLMClient(model="openai/gpt-6-luna")

# Bad: No limit (cost is open-ended)
response = client.chat(messages=[...])

# Bad: Limit too small (thinking uses it up, the reply can be empty)
response = client.chat(messages=[...], max_tokens=50)

# Good: Room for thinking and answer, and a ceiling on the cost
response = client.chat(messages=[...], max_tokens=1000)
# 1000 output tokens on gpt-6-luna cost at most $0.0005

if response.finish_reason in ("length", "max_tokens"):
    print("The reply was cut off - raise max_tokens")
```

`max_tokens` is a ceiling, not a way to get a short answer. You still pay for the tokens used before the cut-off. To get a short answer, ask for one in the prompt.

`finish_reason` tells you that the limit was reached: `"length"` for OpenAI, `"max_tokens"` for Anthropic and Google.

### Token Limit Guidelines

| Task Type | Recommended max_tokens |
|-----------|----------------------|
| Yes/No questions, single sentence, paragraph | 1000 or more |
| Short article | 2000 or more |
| Long content | 4000 or more |

These are starting points, not measurements. How much a model thinks depends on the model and the task. Raise the limit if `finish_reason` shows that replies are cut off.

### Monitor Token Usage

`response.cost` is `None` for a model that is not in the package's price list. The examples in this tutorial use listed models. With other models, check for `None` first.

```python
def chat_with_budget(prompt, budget_usd=0.01):
    """Only proceed if within budget."""
    client = LLMClient(model="openai/gpt-6-luna")

    response = client.chat(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1000
    )

    if response.cost > budget_usd:
        print(f"⚠️  Cost ${response.cost:.6f} exceeds budget ${budget_usd}")
    else:
        print(f"✅ Cost ${response.cost:.6f} within budget")

    return response
```

## Strategy 3: Optimize Prompts

### Be Concise

```python
# Bad: Verbose prompt (wastes tokens)
prompt_verbose = """
I would like you to please explain to me, in great detail if possible,
what exactly machine learning is, including all of the various aspects
and components that make up this field of study, and please be as
thorough as you can possibly be in your explanation. Thank you!
"""

# Good: Concise prompt (saves tokens)
prompt_concise = "Explain machine learning in 2 sentences"

# The concise version uses far fewer prompt tokens,
# and it asks for a short answer, which saves output tokens too
```

### Keep Conversations Short

Every request is billed for all of `messages`: the system message and every earlier question and answer. Send independent questions as separate requests, and keep the system message short.

## Strategy 4: Track and Monitor Costs

### Session-Level Tracking

```python
class CostTracker:
    """Track costs across multiple requests."""

    def __init__(self):
        self.total_cost = 0.0
        self.request_count = 0

    def chat(self, model, messages, max_tokens=1000):
        client = LLMClient(model=model)
        response = client.chat(messages=messages, max_tokens=max_tokens)

        self.total_cost += response.cost
        self.request_count += 1

        return response

    def report(self):
        print(f"Total requests: {self.request_count}")
        print(f"Total cost: ${self.total_cost:.6f}")
        print(f"Average cost: ${self.total_cost / self.request_count:.6f}")

# Usage
tracker = CostTracker()

tracker.chat("openai/gpt-6-luna", [{"role": "user", "content": "Hello"}])
tracker.chat("openai/gpt-6-luna", [{"role": "user", "content": "Goodbye"}])

tracker.report()
# Prints the number of requests, the total cost and the average cost
```

### Daily Budget Enforcement

```python
class BudgetEnforcer:
    """Enforce daily spending limits."""

    def __init__(self, daily_budget_usd=1.00):
        self.daily_budget = daily_budget_usd
        self.daily_spend = 0.0

    def chat(self, model, messages, max_tokens=1000):
        client = LLMClient(model=model)
        response = client.chat(messages=messages, max_tokens=max_tokens)

        self.daily_spend += response.cost

        if self.daily_spend > self.daily_budget:
            raise RuntimeError(
                f"Daily budget ${self.daily_budget} exceeded! "
                f"Current spend: ${self.daily_spend:.6f}"
            )

        print(f"Remaining budget: ${self.daily_budget - self.daily_spend:.6f}")
        return response

# Usage
enforcer = BudgetEnforcer(daily_budget_usd=0.50)
response = enforcer.chat("openai/gpt-6-luna", [{"role": "user", "content": "test"}])
```

## Strategy 5: Dynamic Model Selection

### Choose Cheapest Available Provider

```python
import os

def get_cheapest_model():
    """Select cheapest available provider."""
    if os.getenv("OPENAI_API_KEY"):
        return "openai/gpt-6-luna"  # $0.10 in / $0.50 out per 1M tokens
    elif os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic/claude-haiku-5-5"  # Same price
    elif os.getenv("GOOGLE_AI_API_KEY"):
        return "google/models/gemini-3.5-flash-lite"  # $0.30 in / $2.50 out
    else:
        raise ValueError("No API keys configured!")

# Always use cheapest option
client = LLMClient(model=get_cheapest_model())
```

### Tier-Based Selection

```python
def get_model_for_task(complexity="simple"):
    """Select model based on task complexity."""
    tiers = {
        "simple": "openai/gpt-6-luna",                    # $0.10/1M input
        "medium": "google/models/gemini-3.5-flash-lite",  # $0.30/1M input
        "complex": "anthropic/claude-sonnet-5-6",         # $2.00/1M input (only when needed!)
    }
    return tiers.get(complexity, tiers["medium"])

# Use appropriate tier
client = LLMClient(model=get_model_for_task("simple"))
response = client.chat(messages=[...])
```

## Complete Working Example

See [`docs/examples/cost_optimization.py`](../examples/cost_optimization.py) for comprehensive cost optimization demonstrations.

Run it from a copy of the repository, because `pip install` does not include the examples:
```bash
git clone https://github.com/gmelli/llm-connectivity.git
cd llm-connectivity
python docs/examples/cost_optimization.py
```

## Cost Optimization Checklist

✅ **Choose wisely**: Use cheapest model that meets quality requirements
✅ **Set limits**: Always specify `max_tokens`, 1000 or more so that thinking fits
✅ **Be concise**: Shorter prompts = lower costs
✅ **Track spending**: Monitor costs per request and per session
✅ **Enforce budgets**: Prevent runaway costs with spending limits
✅ **Compare providers**: `gpt-6-luna` and `claude-haiku-5-5` have the lowest prices in the table above

## Quick Wins

1. **Switch to cheaper models**: 20-80x lower price per token (check quality first!)
2. **Ask for short answers**: Say so in the prompt, and keep `max_tokens` at 1000 or more
3. **Use `gpt-6-luna` or `claude-haiku-5-5`**: Lowest prices in the table ($0.10/1M input vs $0.30-$8.00/1M)

## Key Takeaways

✅ **Model choice matters most**: Up to 80x price difference between models
✅ **Token limits are critical**: Set `max_tokens` to cap spending, and check `finish_reason`
✅ **Monitor religiously**: Track `response.cost` on every request
✅ **Optimize prompts**: Concise prompts save input token costs
✅ **`gpt-6-luna` and `claude-haiku-5-5`**: The cheapest options (check quality first!)

## Next Steps

- [Tutorial 04: Streaming](04-streaming.md) - Real-time responses
- [API Reference](../api-reference.md) - Complete method documentation

---

**Previous**: [Tutorial 03: Error Handling](03-error-handling.md)
**Next**: [Tutorial 04: Streaming](04-streaming.md)
