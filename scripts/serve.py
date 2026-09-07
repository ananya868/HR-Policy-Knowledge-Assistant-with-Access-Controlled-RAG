"""Run the API service.

    python scripts/serve.py            # http://localhost:8000
    python scripts/serve.py --port 8080

Interactive API docs at /docs once running. Models load on the first request,
so the first call takes a few seconds.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true")
    args = ap.parse_args()

    # Preflight. The embedded store allows one process at a time, and failing
    # inside the ASGI startup hook produces a portalocker traceback that says
    # nothing useful. Check it here so the problem is reported plainly.
    import os

    from hrrag.store import ChunkStore, StoreLockedError

    if not os.environ.get("HRRAG_QDRANT_URL"):
        try:
            probe = ChunkStore.local(str(ROOT / "data" / "qdrant"))
            n = probe.count()
            probe.client.close()
        except StoreLockedError as exc:
            print(f"\nCannot start.\n\n{exc}", file=sys.stderr)
            return 1
        except Exception as exc:
            print(
                f"\nCannot open the vector store: {exc}\n"
                "Have you run `python scripts/build_chunks.py` and "
                "`python scripts/index_chunks.py`?",
                file=sys.stderr,
            )
            return 1
        if n == 0:
            print(
                "\nThe vector store is empty. Run:\n"
                "    python scripts/build_chunks.py\n"
                "    python scripts/index_chunks.py\n",
                file=sys.stderr,
            )
            return 1
        print(f"Vector store ready: {n} chunks indexed.")

    import uvicorn

    uvicorn.run("hrrag.api:app", host=args.host, port=args.port, reload=args.reload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
