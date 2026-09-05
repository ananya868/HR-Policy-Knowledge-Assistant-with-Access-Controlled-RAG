"""Access-controlled RAG over an HR policy corpus."""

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
