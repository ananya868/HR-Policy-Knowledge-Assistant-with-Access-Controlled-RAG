"""Access-controlled RAG over an HR policy corpus."""

from pathlib import Path as _Path


def _load_env() -> None:
    """Load the repository's .env, if present.

    Done at package import so every entry point (scripts, tests, any future UI)
    picks up credentials the same way. Real environment variables win, so an
    exported key is never silently overridden by a stale file.

    .env is gitignored. Keep keys there, never in code or in .env.example.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:  # optional dependency; exported env vars still work
        return

    env_path = _Path(__file__).resolve().parents[2] / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


_load_env()

from .chunker import (
    DocumentValidationError,
    build_corpus,
    chunk_document,
    parse_document,
)
from .models import Chunk, DocumentMetadata

__all__ = [
    "Chunk",
    "DocumentMetadata",
    "DocumentValidationError",
    "build_corpus",
    "chunk_document",
    "parse_document",
]
