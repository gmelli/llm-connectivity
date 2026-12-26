"""
Example: Basic Chat Completion

This example demonstrates the simplest way to use llm-connectivity for chat completion.

Setup:
    export OPENAI_API_KEY="your-key-here"
    # OR set in code: os.environ["OPENAI_API_KEY"] = "your-key"

Expected output (text and numbers vary; thinking adds completion tokens):
    Response: Hello! How can I help you today?
    Model: gpt-6-luna
    Finish reason: stop
    Tokens used: 18 (prompt: 9, completion: 9)
    Cost: $0.000005 USD
"""

from llm_connectivity import LLMClient


def main():
    # Initialize client with model string (provider/model format)
    client = LLMClient(model="openai/gpt-6-luna")

    # Send a simple chat message
    response = client.chat(
        messages=[{"role": "user", "content": "Say hello and offer to help"}],
        max_tokens=1000,  # Limit thinking and answer together
    )

    # Access response data
    print(f"Response: {response.content}")
    print(f"Model: {response.model}")
    # "length" (OpenAI) or "max_tokens" (Anthropic, Google) means that the reply
    # was cut off and may be empty: raise max_tokens
    print(f"Finish reason: {response.finish_reason}")
    print(
        f"Tokens used: {response.usage['total_tokens']} "
        f"(prompt: {response.usage['prompt_tokens']}, "
        f"completion: {response.usage['completion_tokens']})"
    )
    print(f"Cost: ${response.cost:.6f} USD")


if __name__ == "__main__":
    main()
