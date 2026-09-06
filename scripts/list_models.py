"""Print the models the configured OpenAI key can actually reach.

Model availability varies by account, so rather than hard-coding an id that may
not work for you, run this and set the one you want:

    python scripts/list_models.py
    setx HRRAG_OPENAI_MODEL "gpt-4o"
"""

from __future__ import annotations

import os
import sys


def main() -> int:
    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set.", file=sys.stderr)
        return 1

    import openai

    client = openai.OpenAI()
    try:
        models = sorted(m.id for m in client.models.list())
    except Exception as exc:
        print(f"Could not list models: {exc}", file=sys.stderr)
        return 1

    chat = [m for m in models if m.startswith(("gpt", "o1", "o3", "o4", "chatgpt"))]
    print(f"{len(models)} models visible to this key; chat-capable candidates:\n")
    for m in chat:
        print(f"  {m}")
    print(
        f"\nCurrently configured: HRRAG_OPENAI_MODEL="
        f"{os.environ.get('HRRAG_OPENAI_MODEL', '(unset, default gpt-4o)')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
