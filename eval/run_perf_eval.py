"""Latency and cost per query.

Timings are per stage, because a single end-to-end number hides where the time
actually goes and cannot be acted on. Cost is computed from token counts the
API reports, not estimated from prompt length, with the assumed price printed
alongside so the figure can be checked and corrected.

    python eval/run_perf_eval.py                  # retrieval stages only, free
    python eval/run_perf_eval.py --with-generation
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eval.gold import GOLD  # noqa: E402
from hrrag import personas  # noqa: E402
from hrrag.embedding import Embedder  # noqa: E402
from hrrag.reranker import Reranker  # noqa: E402
from hrrag.store import ChunkStore  # noqa: E402

REPORT_DIR = ROOT / "eval" / "reports"

# Assumed rates in USD per 1M tokens. Override with HRRAG_PRICE_IN /
# HRRAG_PRICE_OUT. Printed in the report so the derived cost is auditable
# rather than taken on trust.
PRICE_IN = float(os.environ.get("HRRAG_PRICE_IN", "2.50"))
PRICE_OUT = float(os.environ.get("HRRAG_PRICE_OUT", "10.00"))


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    i = min(int(round(p / 100 * (len(s) - 1))), len(s) - 1)
    return s[i]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-generation", action="store_true")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--retrieve-limit", type=int, default=12)
    args = ap.parse_args()

    url = os.environ.get("HRRAG_QDRANT_URL")
    store = ChunkStore.server(url) if url else ChunkStore.local(str(ROOT / "data" / "qdrant"))
    embedder = Embedder()
    reranker = Reranker()

    llm = None
    model = "n/a"
    if args.with_generation:
        from hrrag.generation import make_llm_client

        llm = make_llm_client()
        model = getattr(llm, "model", "unknown")

    t_embed: list[float] = []
    t_search: list[float] = []
    t_rerank: list[float] = []
    t_gen: list[float] = []
    t_total: list[float] = []
    tok_in: list[int] = []
    tok_out: list[int] = []

    cases = GOLD * args.repeats
    print(f"timing {len(cases)} queries (generation={'on' if llm else 'off'}) ...")

    # One warm-up so the first measurement does not include lazy CUDA setup.
    warm = GOLD[0]
    embedder.encode_query(warm.query)
    reranker.rerank(warm.query, store.search(warm.query, personas.get(warm.persona), embedder, limit=12))

    for i, case in enumerate(cases, 1):
        user = personas.get(case.persona)
        t0 = time.perf_counter()

        embedder.encode_query(case.query)
        t1 = time.perf_counter()

        points = store.search(case.query, user, embedder, limit=args.retrieve_limit)
        t2 = time.perf_counter()

        context = reranker.rerank(case.query, points, top_k=args.top_k)
        t3 = time.perf_counter()

        t_embed.append((t1 - t0) * 1000)
        # search() re-encodes internally, so subtract one encode to avoid
        # double-counting it in the search figure.
        t_search.append(max(0.0, (t2 - t1) - (t1 - t0)) * 1000)
        t_rerank.append((t3 - t2) * 1000)

        if llm is not None:
            from hrrag.generation import generate_answer

            g0 = time.perf_counter()
            answer = generate_answer(case.query, user, context, llm)
            g1 = time.perf_counter()
            t_gen.append((g1 - g0) * 1000)
            if answer.usage.get("input_tokens"):
                tok_in.append(int(answer.usage["input_tokens"]))
                tok_out.append(int(answer.usage.get("output_tokens") or 0))
            t_total.append((g1 - t0) * 1000)
        else:
            t_total.append((t3 - t0) * 1000)

        if i % 20 == 0:
            print(f"  {i}/{len(cases)}")

    report(
        dict(
            embed=t_embed, search=t_search, rerank=t_rerank, generate=t_gen, total=t_total
        ),
        tok_in,
        tok_out,
        model,
        args,
    )
    return 0


def report(stages: dict, tok_in: list[int], tok_out: list[int], model: str, args) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    add = lines.append

    add("=" * 78)
    add("LATENCY AND COST PER QUERY")
    add("=" * 78)
    add(f"queries timed : {len(stages['total'])}   ({len(GOLD)} gold queries x {args.repeats})")
    add(f"hardware      : RTX 5060 Laptop 8GB, embedding and reranking on GPU")
    add(f"generation    : {model}")
    add("")

    add(f"{'stage':<14}{'p50 ms':>10}{'p95 ms':>10}{'mean ms':>10}")
    add("-" * 46)
    for name in ("embed", "search", "rerank", "generate", "total"):
        v = stages[name]
        if not v:
            continue
        add(f"{name:<14}{pct(v, 50):>10.1f}{pct(v, 95):>10.1f}{statistics.mean(v):>10.1f}")
    add("")

    local = [v for k, v in stages.items() if k in ("embed", "search", "rerank") and v]
    if local:
        local_p50 = sum(pct(v, 50) for v in local)
        add(f"  local pipeline (embed + search + rerank) p50: {local_p50:.0f} ms")
    if stages["generate"]:
        add(f"  generation is {pct(stages['generate'], 50) / max(pct(stages['total'], 50), 1) * 100:.0f}% of end-to-end p50")
    add("")

    if tok_in:
        avg_in = statistics.mean(tok_in)
        avg_out = statistics.mean(tok_out) if tok_out else 0
        cost = (avg_in / 1e6) * PRICE_IN + (avg_out / 1e6) * PRICE_OUT
        add("-" * 78)
        add("COST")
        add("-" * 78)
        add(f"  tokens in  (mean) : {avg_in:.0f}")
        add(f"  tokens out (mean) : {avg_out:.0f}")
        add(f"  assumed rate      : ${PRICE_IN:.2f} / 1M in, ${PRICE_OUT:.2f} / 1M out")
        add(f"  COST PER QUERY    : ${cost:.5f}   (about ${cost * 1000:.2f} per 1,000 queries)")
        add("")
        add("  Token counts are reported by the API. The rate is an assumption and")
        add("  is printed so the derived cost can be checked against real billing.")
        add("  Embedding and reranking run locally and add no API cost.")
        add("")

    add("=" * 78)
    if stages["generate"] and tok_in:
        avg_in = statistics.mean(tok_in)
        avg_out = statistics.mean(tok_out) if tok_out else 0
        cost = (avg_in / 1e6) * PRICE_IN + (avg_out / 1e6) * PRICE_OUT
        add(
            f"HEADLINE: {pct(stages['total'], 50) / 1000:.2f}s p50 end-to-end, "
            f"${cost:.4f} per query"
        )
    else:
        add(f"HEADLINE: {pct(stages['total'], 50):.0f} ms p50 for the local retrieval pipeline")
    add("=" * 78)

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "performance.txt").write_text(text, encoding="utf-8")
    (REPORT_DIR / "performance.json").write_text(
        json.dumps(
            {
                "queries": len(stages["total"]),
                "p50_ms": {k: pct(v, 50) for k, v in stages.items() if v},
                "p95_ms": {k: pct(v, 95) for k, v in stages.items() if v},
                "mean_tokens_in": statistics.mean(tok_in) if tok_in else None,
                "mean_tokens_out": statistics.mean(tok_out) if tok_out else None,
                "price_in_per_1m": PRICE_IN,
                "price_out_per_1m": PRICE_OUT,
                "model": model,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwritten to {(REPORT_DIR / 'performance.txt').relative_to(ROOT)}")


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
