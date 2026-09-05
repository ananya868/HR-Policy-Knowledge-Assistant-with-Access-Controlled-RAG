"""Build chunks.json from the policy corpus and print a human-readable report.

Usage:
    python scripts/build_chunks.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrrag.chunker import MAX_TOKENS, DocumentValidationError, build_corpus  # noqa: E402

DATASET = ROOT / "docs" / "dataset"
OUT = ROOT / "data" / "chunks.json"
SMALL_TOKENS = 50


def histogram(values: list[int], buckets: list[tuple[int, int]]) -> str:
    lines = []
    total = len(values)
    for lo, hi in buckets:
        n = sum(1 for v in values if lo <= v <= hi)
        bar = "#" * round(60 * n / total) if total else ""
        label = f"{lo:>4}-{hi:<4}" if hi < 10**6 else f"{lo:>4}+    "
        lines.append(f"  {label} | {n:4d} {bar}")
    return "\n".join(lines)


def main() -> int:
    try:
        chunks, docs = build_corpus(DATASET, corpus_root=ROOT)
    except DocumentValidationError as exc:
        print(f"INGESTION REFUSED: {exc}", file=sys.stderr)
        return 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps([c.model_dump(mode="json") for c in chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    tokens = [c.estimated_tokens for c in chunks]
    per_doc = Counter(c.doc_id for c in chunks)

    print("=" * 78)
    print(f"CHUNK REPORT   {len(docs)} documents -> {len(chunks)} chunks")
    print("=" * 78)

    print("\nChunks per document")
    for doc in docs:
        print(f"  {per_doc[doc.meta.doc_id]:3d}  {doc.meta.doc_id}")

    print(f"\nEstimated token distribution  (ceiling {MAX_TOKENS})")
    print(
        histogram(
            tokens,
            [(0, 49), (50, 99), (100, 199), (200, 399), (400, 600), (601, 10**6)],
        )
    )
    print(
        f"\n  min {min(tokens)}   median {sorted(tokens)[len(tokens) // 2]}   "
        f"max {max(tokens)}   mean {sum(tokens) // len(tokens)}"
    )

    over = [c for c in chunks if c.estimated_tokens > MAX_TOKENS]
    small = [c for c in chunks if c.estimated_tokens < SMALL_TOKENS]
    print(f"\n  over ceiling: {len(over)}    under {SMALL_TOKENS} tokens: {len(small)}")
    for c in over:
        print(f"    OVER  {c.estimated_tokens:5d}  {c.chunk_id}")

    print("\n" + "=" * 78)
    print("FIVE SMALLEST CHUNKS (read these: do they stand alone?)")
    print("=" * 78)
    for c in sorted(chunks, key=lambda c: c.estimated_tokens)[:5]:
        print(f"\n--- {c.chunk_id}  ({c.estimated_tokens} tokens) ---")
        print(c.embed_text)

    print("\n" + "=" * 78)
    print("THREE LARGEST CHUNKS (truncated to 700 chars)")
    print("=" * 78)
    for c in sorted(chunks, key=lambda c: -c.estimated_tokens)[:3]:
        print(f"\n--- {c.chunk_id}  ({c.estimated_tokens} tokens) ---")
        print(c.embed_text[:700] + ("..." if len(c.embed_text) > 700 else ""))

    print(f"\nWrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
