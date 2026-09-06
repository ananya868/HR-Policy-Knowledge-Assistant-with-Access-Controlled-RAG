"""Ask the assistant a question as a given persona.

    python scripts/ask.py munich_engineer "How many public holidays do I get?"
    python scripts/ask.py hr_partner "What are the salary bands for a Lead engineer?"
    python scripts/ask.py --list

Retrieval only (no API key needed):
    python scripts/ask.py munich_engineer "annual leave" --no-answer
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrrag import personas  # noqa: E402
from hrrag.audit import AuditLog  # noqa: E402
from hrrag.embedding import Embedder  # noqa: E402
from hrrag.pipeline import Pipeline  # noqa: E402
from hrrag.reranker import Reranker  # noqa: E402
from hrrag.store import ChunkStore  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("persona", nargs="?")
    ap.add_argument("question", nargs="?")
    ap.add_argument("--list", action="store_true", help="list personas and exit")
    ap.add_argument("--no-answer", action="store_true", help="retrieval only, no LLM call")
    ap.add_argument("--top-k", type=int, default=6)
    args = ap.parse_args()

    if args.list or not (args.persona and args.question):
        print("Personas:")
        for name, u in personas.PERSONAS.items():
            print(
                f"  {name:<20} {u.display_name}\n"
                f"  {'':<20} {u.role.value} / {u.region.value} / "
                f"{u.employment_type.value} / {u.seniority.value}"
            )
        return 0 if args.list else 1

    user = personas.get(args.persona)
    url = os.environ.get("HRRAG_QDRANT_URL")
    store = ChunkStore.server(url) if url else ChunkStore.local(str(ROOT / "data" / "qdrant"))

    embedder = Embedder()
    reranker = Reranker()

    llm = None
    if not args.no_answer:
        from hrrag.generation import make_llm_client

        try:
            llm = make_llm_client()
        except RuntimeError as exc:
            print(f"{exc}\nShowing retrieval only.\n", file=sys.stderr)

    audit = AuditLog(ROOT / "data" / "audit.sqlite3")
    pipe = Pipeline(store, embedder, reranker, llm=llm, audit=audit)

    print(f"\n{'=' * 78}\nASKING AS: {user.display_name}")
    print(f"  {user.role.value} / {user.region.value} / {user.employment_type.value} / {user.seniority.value}")
    print(f"QUESTION : {args.question}\n{'=' * 78}")

    if llm is None:
        points = pipe.retrieve(args.question, user, limit=20)
        context = reranker.rerank(args.question, points, top_k=args.top_k)
        print(f"\nRetrieved {len(points)} permitted chunks, top {len(context)} after reranking:\n")
        for c in context:
            print(f"  {c.score:.4f}  {c.chunk_id}")
            print(f"          {' > '.join(c.heading_path)}\n")
        return 0

    result = pipe.ask(args.question, user, top_k=args.top_k)
    print(f"\n{result.answer.text}\n")
    print("-" * 78)
    print(f"Retrieved {result.n_retrieved} permitted chunks, used {len(result.context)}.")
    if result.answer.citations:
        print("Sources:")
        seen = {c.chunk_id: c for c in result.context}
        for cid in result.answer.citations:
            c = seen.get(cid)
            if c:
                print(f"  [{cid}]  {' > '.join(c.heading_path)}")
    if result.answer.invalid_citations:
        print(f"WARNING invalid citations: {result.answer.invalid_citations}")
    return 0


if __name__ == "__main__":
    code = main()
    # FlagEmbedding's multiprocess pool prints an "Exception ignored in
    # ResourceTracker.__del__" traceback during interpreter shutdown on
    # Windows. It is harmless, happens after all work is complete, and cannot
    # be caught (it is raised inside __del__, so it bypasses excepthook), but
    # it reads like a crash. Exit immediately instead of unwinding.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
