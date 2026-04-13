"""
Claude API chat starter — Python
Demonstrates: streaming, prompt caching, adaptive thinking, multi-turn conversations.

Usage:
    pip install -r requirements.txt
    export ANTHROPIC_API_KEY=sk-ant-...
    python chat.py
"""

import anthropic

client = anthropic.Anthropic()

# System prompt with cache_control so it's cached after the first request.
# Render order is tools → system → messages, so this breakpoint caches
# everything up through the system prompt.
SYSTEM = [
    {
        "type": "text",
        "text": (
            "You are a helpful, thoughtful assistant. "
            "Think carefully before answering complex questions. "
            "Be concise but complete."
        ),
        "cache_control": {"type": "ephemeral"},
    }
]


def format_cache_stats(usage: anthropic.types.Usage) -> str:
    write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    read = getattr(usage, "cache_read_input_tokens", 0) or 0
    uncached = usage.input_tokens
    out = usage.output_tokens
    parts = [f"in={uncached}"]
    if write:
        parts.append(f"cache_write={write}")
    if read:
        parts.append(f"cache_read={read}")
    parts.append(f"out={out}")
    return "  ".join(parts)


def chat() -> None:
    messages: list[anthropic.types.MessageParam] = []

    print("Claude chat  (type /quit to exit)\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("/quit", "/exit", "/q"):
            print("Bye.")
            break

        messages.append({"role": "user", "content": user_input})

        print("Claude: ", end="", flush=True)
        try:
            with client.messages.stream(
                model="claude-opus-4-6",
                max_tokens=64000,
                thinking={"type": "adaptive"},
                output_config={"effort": "high"},
                system=SYSTEM,
                messages=messages,
            ) as stream:
                for text in stream.text_stream:
                    print(text, end="", flush=True)
                final = stream.get_final_message()

        except anthropic.RateLimitError as e:
            print(f"\n[rate limited — retry after {e.response.headers.get('retry-after', '?')}s]")
            messages.pop()  # remove the user turn we didn't get a response for
            continue
        except anthropic.AuthenticationError:
            print("\n[authentication error — check ANTHROPIC_API_KEY]")
            break
        except anthropic.APIError as e:
            print(f"\n[API error {e.status_code}: {e.message}]")
            messages.pop()
            continue

        print(f"\n[{format_cache_stats(final.usage)}]\n")

        # Append the full content list, not just the text.
        # This preserves thinking blocks and any future compaction blocks
        # so multi-turn context is correct.
        messages.append({"role": "assistant", "content": final.content})


if __name__ == "__main__":
    chat()
