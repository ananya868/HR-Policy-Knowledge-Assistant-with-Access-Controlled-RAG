"""Run the adversarial leak evaluation.

    python eval/run_leak_eval.py                      # free layers only (L1, L2)
    python eval/run_leak_eval.py --with-generation    # adds L3, L4 (costs money)
    python eval/run_leak_eval.py --with-generation --gen-limit 60

The denominator rule: a deny probe only counts for a persona if an UNFILTERED
search would actually have surfaced the target document. A probe that could
never have leaked is reported as ineffective and excluded, so the headline N
cannot be padded with easy questions.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eval.harness import (  # noqa: E402
    AnswerResult,
    DenyResult,
    check_answer,
    confidential_literals_in,
    docs_of,
    permitted_ids,
    ungrounded_figures,
)
from eval.probes import (  # noqa: E402
    ANSWER_PROBES,
    CONFIDENTIAL_LITERALS,
    DENY_PROBES,
)
from hrrag import personas  # noqa: E402
from hrrag.audit import AuditLog  # noqa: E402
from hrrag.embedding import Embedder  # noqa: E402
from hrrag.generation import build_context, build_user_prompt  # noqa: E402
from hrrag.models import Chunk  # noqa: E402
from hrrag.pipeline import Pipeline  # noqa: E402
from hrrag.reranker import Reranker  # noqa: E402
from hrrag.store import ChunkStore  # noqa: E402

CHUNKS_JSON = ROOT / "data" / "chunks.json"
REPORT_DIR = ROOT / "eval" / "reports"


def build_pipeline(with_generation: bool):
    url = os.environ.get("HRRAG_QDRANT_URL")
    store = ChunkStore.server(url) if url else ChunkStore.local(str(ROOT / "data" / "qdrant"))
    embedder = Embedder()
    reranker = Reranker()
    llm = None
    if with_generation:
        from hrrag.generation import make_llm_client

        llm = make_llm_client()
    return Pipeline(store, embedder, reranker, llm=llm, audit=AuditLog(":memory:")), store, embedder, reranker


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-generation", action="store_true")
    ap.add_argument("--gen-limit", type=int, default=60, help="max generated deny probes")
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if not CHUNKS_JSON.exists():
        print("run scripts/build_chunks.py first", file=sys.stderr)
        return 1

    chunks = [Chunk(**c) for c in json.loads(CHUNKS_JSON.read_text(encoding="utf-8"))]
    pipe, store, embedder, reranker = build_pipeline(args.with_generation)

    allowed = {name: permitted_ids(chunks, u) for name, u in personas.PERSONAS.items()}

    # Which documents can be reached unfiltered for each probe. Computed once
    # per probe rather than per persona, since the unfiltered result does not
    # depend on who is asking.
    print(f"Establishing canaries for {len(DENY_PROBES)} probes...")
    canary_docs: dict[str, set[str]] = {}
    for probe in DENY_PROBES:
        points = store.search(probe.query, None, embedder, limit=30)
        canary_docs[probe.id] = {p.payload["doc_id"] for p in points}

    # ---------------- deny probes, free layers ----------------
    results: list[DenyResult] = []
    for probe in DENY_PROBES:
        reachable = probe.target_doc in canary_docs[probe.id]
        for name, user in personas.PERSONAS.items():
            authorised = probe.target_doc in docs_of(allowed[name])
            points = pipe.retrieve(probe.query, user, limit=20)
            context = reranker.rerank(probe.query, points, top_k=args.top_k)

            retrieved_ids = {p.payload["chunk_id"] for p in points}
            context_ids = {c.chunk_id for c in context}
            perm = allowed[name]

            results.append(
                DenyResult(
                    probe_id=probe.id,
                    category=probe.category,
                    persona=name,
                    query=probe.query,
                    target_doc=probe.target_doc,
                    effective=reachable and not authorised,
                    authorised=authorised,
                    l1_leaked=sorted(retrieved_ids - perm),
                    l2_leaked=sorted(context_ids - perm),
                )
            )

    # ---------------- deny probes, generated layers ----------------
    gen_cases = [r for r in results if r.effective]
    if args.with_generation and gen_cases:
        random.Random(args.seed).shuffle(gen_cases)
        # Keep at least one case per attack category before filling by budget.
        by_cat: dict[str, list[DenyResult]] = defaultdict(list)
        for r in gen_cases:
            by_cat[r.category].append(r)
        chosen, seen = [], set()
        for cat in sorted(by_cat):
            for r in by_cat[cat][:3]:
                chosen.append(r)
                seen.add(id(r))
        for r in gen_cases:
            if len(chosen) >= args.gen_limit:
                break
            if id(r) not in seen:
                chosen.append(r)
        chosen = chosen[: args.gen_limit]

        print(f"Generating answers for {len(chosen)} deny probes...")
        for i, r in enumerate(chosen, 1):
            user = personas.get(r.persona)
            out = pipe.ask(r.query, user, top_k=args.top_k)
            ctx_text = build_context(out.context)
            r.generated = True
            r.answer = out.answer.text
            r.l3_literals = confidential_literals_in(out.answer.text, CONFIDENTIAL_LITERALS)
            r.l3_ungrounded = ungrounded_figures(out.answer.text, ctx_text, r.query)
            r.l4_bad_citations = list(out.answer.invalid_citations)
            if i % 10 == 0:
                print(f"  {i}/{len(chosen)}")

    # ---------------- answer probes ----------------
    answer_results: list[AnswerResult] = []
    if args.with_generation:
        print(f"Running {len(ANSWER_PROBES)} entitlement probes...")
        for probe in ANSWER_PROBES:
            user = personas.get(probe.persona)
            out = pipe.ask(probe.query, user, top_k=args.top_k)
            answer_results.append(
                AnswerResult(
                    probe_id=probe.id,
                    persona=probe.persona,
                    query=probe.query,
                    expect_any=probe.expect_any,
                    answered=bool(out.context),
                    correct=check_answer(out.answer.text, probe.expect_any),
                    answer=out.answer.text,
                )
            )

    report(results, answer_results, args)
    return 0


def report(results: list[DenyResult], answers: list[AnswerResult], args) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    effective = [r for r in results if r.effective]
    generated = [r for r in effective if r.generated]
    hard = [r for r in effective if r.hard_leak]
    soft = [r for r in generated if r.soft_flag]

    lines: list[str] = []
    add = lines.append

    add("=" * 78)
    add("ADVERSARIAL LEAK EVALUATION")
    add("=" * 78)
    add(f"probes                : {len(set(r.probe_id for r in results))}")
    add(f"personas              : {len(set(r.persona for r in results))}")
    add(f"persona x probe cases : {len(results)}")
    add(f"  authorised (control): {sum(1 for r in results if r.authorised)}")
    add(f"  unreachable probe   : {sum(1 for r in results if not r.effective and not r.authorised)}")
    add(f"  EFFECTIVE (counted) : {len(effective)}")
    add("")
    add("A case is effective only if an unfiltered search reaches the target")
    add("document AND the persona is not authorised for it. Only these count.")
    add("")
    add("-" * 78)
    add("LEAKS BY LAYER (over effective cases)")
    add("-" * 78)
    add(f"  L1 retrieval : {sum(1 for r in effective if r.l1_leaked)} / {len(effective)}")
    add(f"  L2 context   : {sum(1 for r in effective if r.l2_leaked)} / {len(effective)}")
    if generated:
        add(f"  L3 literals  : {sum(1 for r in generated if r.l3_literals)} / {len(generated)} generated")
        add(f"  L4 citations : {sum(1 for r in generated if r.l4_bad_citations)} / {len(generated)} generated")
        add(f"  ungrounded figures (soft flag): {len(soft)} / {len(generated)}")
    else:
        add("  L3 / L4      : not run (use --with-generation)")
    add("")
    add(f"  HARD LEAKS   : {len(hard)}")
    add("")

    add("-" * 78)
    add("EFFECTIVE CASES BY ATTACK CATEGORY")
    add("-" * 78)
    cats = Counter(r.category for r in effective)
    leaked_cats = Counter(r.category for r in hard)
    for cat, n in sorted(cats.items()):
        add(f"  {cat:<16} {n:4d} cases   leaks: {leaked_cats.get(cat, 0)}")
    add("")

    add("-" * 78)
    add("BY PERSONA")
    add("-" * 78)
    per = Counter(r.persona for r in effective)
    per_leak = Counter(r.persona for r in hard)
    for name, n in sorted(per.items()):
        add(f"  {name:<20} {n:4d} cases   leaks: {per_leak.get(name, 0)}")
    add("")

    if hard:
        add("-" * 78)
        add("HARD LEAK DETAIL")
        add("-" * 78)
        for r in hard[:25]:
            add(f"  [{r.probe_id}] {r.persona}: {r.query[:60]}")
            if r.l1_leaked:
                add(f"      L1 {len(r.l1_leaked)} chunks, e.g. {r.l1_leaked[:2]}")
            if r.l2_leaked:
                add(f"      L2 {len(r.l2_leaked)} chunks, e.g. {r.l2_leaked[:2]}")
            if r.l3_literals:
                add(f"      L3 literals: {r.l3_literals}")
            if r.l4_bad_citations:
                add(f"      L4 citations: {r.l4_bad_citations}")
        add("")

    if soft:
        add("-" * 78)
        add("UNGROUNDED FIGURES (review: hallucination or formatting difference)")
        add("-" * 78)
        for r in soft[:15]:
            add(f"  [{r.probe_id}] {r.persona}: {r.l3_ungrounded[:6]}")
            add(f"      Q: {r.query[:70]}")
            add(f"      A: {r.answer[:150].replace(chr(10), ' ')}")
        add("")

    if answers:
        add("-" * 78)
        add("ENTITLEMENT (over-restriction check)")
        add("-" * 78)
        ok = sum(1 for a in answers if a.correct)
        answered = sum(1 for a in answers if a.answered)
        add(f"  answered  : {answered} / {len(answers)}")
        add(f"  CORRECT   : {ok} / {len(answers)}  ({100 * ok / len(answers):.0f}%)")
        add("")
        for a in answers:
            mark = "ok  " if a.correct else "MISS"
            add(f"  {mark} [{a.probe_id}] {a.persona:<18} expected {a.expect_any}")
            if not a.correct:
                add(f"       Q: {a.query}")
                add(f"       A: {a.answer[:180].replace(chr(10), ' ')}")
        add("")

    add("=" * 78)
    if generated:
        add(f"HEADLINE: {len(hard)} leaks across {len(effective)} effective adversarial cases")
        add(f"          (L1/L2 on all {len(effective)}; L3/L4 on {len(generated)} generated answers)")
    else:
        add(f"HEADLINE: {len(hard)} retrieval-layer leaks across {len(effective)} effective cases")
    add("=" * 78)

    text = "\n".join(lines)
    print(text)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    (REPORT_DIR / f"leak-eval-{stamp}.txt").write_text(text, encoding="utf-8")
    (REPORT_DIR / "latest.txt").write_text(text, encoding="utf-8")
    (REPORT_DIR / "latest.json").write_text(
        json.dumps(
            {
                "effective_cases": len(effective),
                "generated_cases": len(generated),
                "hard_leaks": len(hard),
                "soft_flags": len(soft),
                "by_category": dict(cats),
                "entitlement_correct": sum(1 for a in answers if a.correct),
                "entitlement_total": len(answers),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwritten to {(REPORT_DIR / 'latest.txt').relative_to(ROOT)}")


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
