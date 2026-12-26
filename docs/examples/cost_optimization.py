"""
Example: Cost Optimization

This example demonstrates strategies for optimizing LLM API costs.

Setup:
    export OPENAI_API_KEY="your-key-here"
    export GOOGLE_AI_API_KEY="your-google-key"

Expected output (costs vary):
    ===== Cost Comparison Across Models =====
    gpt-6.2-sol cost: $...
    gpt-6-luna cost: $...
    gemini-3.5-flash-lite cost: $... (estimate, thinking not counted)

    Savings: ...% by using gpt-6-luna instead of gpt-6.2-sol

    ===== Token Limit Impact =====
    Limit of 8000 tokens cost: $...
    Limit of 1000 tokens cost: $...

    Savings: ...% by limiting max_tokens

    ===== Cost Monitoring =====
    Total cost this session: $...
"""

from llm_connectivity import LLMClient


def compare_model_costs():
    """Compare costs across different models."""
    print("===== Cost Comparison Across Models =====")

    message = [{"role": "user", "content": "Explain AI in one sentence"}]

    # OpenAI gpt-6.2-sol (premium)
    client_premium = LLMClient(model="openai/gpt-6.2-sol")
    response_premium = client_premium.chat(messages=message, max_tokens=1000)
    print(f"gpt-6.2-sol cost: ${response_premium.cost:.6f}")

    # OpenAI gpt-6-luna (20x cheaper per token)
    client_cheap = LLMClient(model="openai/gpt-6-luna")
    response_cheap = client_cheap.chat(messages=message, max_tokens=1000)
    print(f"gpt-6-luna cost: ${response_cheap.cost:.6f}")

    # Google gemini-3.5-flash-lite. Google token counts are estimated from the text,
    # so this cost leaves out thinking and is not used for the savings below.
    client_google = LLMClient(model="google/models/gemini-3.5-flash-lite")
    response_google = client_google.chat(messages=message, max_tokens=1000)
    print(
        f"gemini-3.5-flash-lite cost: ${response_google.cost:.6f} "
        f"(estimate, thinking not counted)"
    )

    # Calculate savings
    savings = ((response_premium.cost - response_cheap.cost) / response_premium.cost) * 100
    print(f"\nSavings: {savings:.0f}% by using gpt-6-luna instead of gpt-6.2-sol\n")


def demonstrate_token_limits():
    """Show impact of token limits on cost."""
    print("===== Token Limit Impact =====")

    message = [{"role": "user", "content": "Write a long essay about AI"}]
    client = LLMClient(model="openai/gpt-6-luna")

    # High limit
    response_high = client.chat(messages=message, max_tokens=8000)
    print(f"Limit of 8000 tokens cost: ${response_high.cost:.6f}")
    print(f"Tokens used: {response_high.usage['total_tokens']}")
    print(f"Finish reason: {response_high.finish_reason}")

    # Low limit (cheaper, but "length" as finish reason means the essay was cut off)
    response_low = client.chat(messages=message, max_tokens=1000)
    print(f"\nLimit of 1000 tokens cost: ${response_low.cost:.6f}")
    print(f"Tokens used: {response_low.usage['total_tokens']}")
    print(f"Finish reason: {response_low.finish_reason}")

    # Calculate savings
    savings = ((response_high.cost - response_low.cost) / response_high.cost) * 100
    print(f"\nSavings: {savings:.0f}% by limiting max_tokens\n")


def track_session_costs():
    """Track total costs across multiple requests."""
    print("===== Cost Monitoring =====")

    client = LLMClient(model="openai/gpt-6-luna")
    total_cost = 0.0

    # Multiple requests
    requests = ["Say hello", "Count to 5", "Explain Python in 10 words"]

    for request in requests:
        response = client.chat(messages=[{"role": "user", "content": request}], max_tokens=1000)
        total_cost += response.cost
        print(f"Request: '{request}' - Cost: ${response.cost:.6f}")

    print(f"\nTotal cost this session: ${total_cost:.6f}")


def optimization_tips():
    """Print cost optimization best practices."""
    print("\n===== Cost Optimization Tips =====")
    print("1. Use cheaper models:")
    print("   - gpt-6-luna instead of gpt-6.2-sol (20x cheaper per token!)")
    print("   - gemini-3.5-flash-lite instead of gemini-3.8-flash (3-5x cheaper per token!)")
    print("   - claude-haiku-5-5 instead of claude-opus-5-6 (40x cheaper per token!)")
    print("\n2. Set max_tokens limits:")
    print("   - The limit covers thinking and answer together")
    print("   - Use 1000 or more, even for short tasks")
    print("   - Check response.finish_reason to see if a reply was cut off")
    print("\n3. Monitor usage:")
    print("   - Check response.usage for token counts")
    print("   - Track response.cost for spend monitoring")
    print("   - Set budget alerts in your code")
    print("\n4. Optimize prompts:")
    print("   - Be concise - shorter prompts = lower cost")
    print("   - Avoid unnecessary context")


def main():
    compare_model_costs()
    demonstrate_token_limits()
    track_session_costs()
    optimization_tips()


if __name__ == "__main__":
    main()
