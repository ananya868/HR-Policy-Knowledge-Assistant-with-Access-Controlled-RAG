"""Embed chunks.json and load it into Qdrant.

Usage:
    python scripts/index_chunks.py                 # embedded store at data/qdrant
    python scripts/index_chunks.py --server        # http://localhost:6333
    python scripts/index_chunks.py --recreate      # drop and rebuild the collection
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrrag.embedding import Embedder  # noqa: E402
from hrrag.models import Chunk  # noqa: E402
from hrrag.store import ChunkStore, PermissionPayloadError  # noqa: E402

CHUNKS = ROOT / "data" / "chunks.json"
LOCAL_STORE = ROOT / "data" / "qdrant"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", action="store_true", help="use a Qdrant server instead of embedded")
    ap.add_argument("--url", default="http://localhost:6333")
    ap.add_argument("--recreate", action="store_true")
    args = ap.parse_args()

    if not CHUNKS.exists():
        print(f"missing {CHUNKS}; run scripts/build_chunks.py first", file=sys.stderr)
        return 1

    chunks = [Chunk(**c) for c in json.loads(CHUNKS.read_text(encoding="utf-8"))]
    print(f"loaded {len(chunks)} chunks")

    store = (
        ChunkStore.server(args.url) if args.server else ChunkStore.local(str(LOCAL_STORE))
    )
    store.create_collection(recreate=args.recreate)

    t = time.time()
    embedder = Embedder()
    print(f"embedder ready on {embedder.device} ({time.time() - t:.1f}s)")

    t = time.time()
    try:
        n = store.upsert_chunks(chunks, embedder)
    except PermissionPayloadError as exc:
        print(f"INDEXING REFUSED: {exc}", file=sys.stderr)
        return 1
    dt = time.time() - t

    print(f"indexed {n} chunks in {dt:.1f}s ({n / dt:.1f} chunks/s)")
    print(f"collection now holds {store.count()} points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
