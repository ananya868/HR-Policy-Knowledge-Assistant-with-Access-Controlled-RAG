"""Print the models the configured API key can actually reach.

Model availability varies by account and changes over time, so rather than
trusting a hard-coded id, run this and set the one you want in .env:

    python scripts/list_models.py

Uses the same provider the app would pick: Groq if GROQ_API_KEY is set,
otherwise OpenAI.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import hrrag  # noqa: E402,F401  (loads .env)
from hrrag.generation import DEFAULT_GROQ_MODEL, DEFAULT_OPENAI_MODEL, GROQ_BASE_URL  # noqa: E402


def main() -> int:
    import openai

    if os.environ.get("GROQ_API_KEY"):
        provider, env_var, default = "Groq", "HRRAG_GROQ_MODEL", DEFAULT_GROQ_MODEL
        client = openai.OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url=GROQ_BASE_URL)
    elif os.environ.get("OPENAI_API_KEY"):
        provider, env_var, default = "OpenAI", "HRRAG_OPENAI_MODEL", DEFAULT_OPENAI_MODEL
        client = openai.OpenAI()
    else:
        print("No GROQ_API_KEY or OPENAI_API_KEY found in .env or the environment.", file=sys.stderr)
        return 1

    try:
        models = sorted(m.id for m in client.models.list())
    except Exception as exc:
        print(f"Could not list {provider} models: {exc}", file=sys.stderr)
        return 1

    # Speech and moderation models are listed too but cannot answer questions.
    skip = ("whisper", "tts", "guard", "embed", "moderation", "dall-e", "playai", "orpheus")
    chat = [m for m in models if not any(s in m.lower() for s in skip)]
    print(f"{provider}: {len(models)} models visible to this key; chat candidates:\n")
    for m in chat:
        print(f"  {m}{'   <- default' if m == default else ''}")
    print(f"\nCurrently configured: {env_var}={os.environ.get(env_var, f'(unset, default {default})')}")
    if default not in models:
        print(f"\nNote: the default '{default}' is not available to this key. Set {env_var} in .env.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
