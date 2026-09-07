"""Retrieval quality and reranking ablation.

Answers two questions the leak evaluation cannot:

  1. Is retrieval actually good, not merely safe? Recall@k and MRR over a
     labelled gold set.
  2. Does reranking earn its cost? The same gold set is scored across four
     configurations, so the contribution of each component is measured rather
     than assumed.

No LLM calls, so this is free and deterministic.
"""

from __future__ import annotations

import argparse
import json
import os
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
KS = (1, 3, 5, 10)


def first_hit_rank(doc_ids: list[str], gold: tuple[str, ...]) -> int | None:
    """1-indexed rank of the first gold document, or None if absent."""
    for i, d in enumerate(doc_ids, start=1):
        if d in gold:
            return i
    return None


def score(ranks: list[int | None]) -> dict:
    n = len(ranks)
    out = {f"recall@{k}": sum(1 for r in ranks if r is not None and r <= k) / n for k in KS}
    out["mrr"] = sum((1.0 / r) if r else 0.0 for r in ranks) / n
    out["misses"] = sum(1 for r in ranks if r is None)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieve-limit", type=int, default=20)
    args = ap.parse_args()

    url = os.environ.get("HRRAG_QDRANT_URL")
    store = ChunkStore.server(url) if url else ChunkStore.local(str(ROOT / "data" / "qdrant"))
    embedder = Embedder()
    reranker = Reranker()

    configs = {
        "dense only": dict(use_dense=True, use_sparse=False, rerank=False),
        "sparse only": dict(use_dense=False, use_sparse=True, rerank=False),
        "hybrid (RRF)": dict(use_dense=True, use_sparse=True, rerank=False),
        "dense + rerank": dict(use_dense=True, use_sparse=False, rerank=True),
        "sparse + rerank": dict(use_dense=False, use_sparse=True, rerank=True),
        "hybrid + rerank": dict(use_dense=True, use_sparse=True, rerank=True),
    }

    results: dict[str, dict] = {}
    per_case: dict[str, dict[str, int | None]] = {c.id: {} for c in GOLD}

    for name, cfg in configs.items():
        print(f"scoring: {name} ...")
        ranks: list[int | None] = []
        for case in GOLD:
            user = personas.get(case.persona)
            points = store.search(
                case.query,
                user,
                embedder,
                limit=args.retrieve_limit,
                use_dense=cfg["use_dense"],
                use_sparse=cfg["use_sparse"],
            )
            if cfg["rerank"]:
                docs = [r.doc_id for r in reranker.rerank(case.query, points, top_k=args.retrieve_limit)]
            else:
                docs = [p.payload["doc_id"] for p in points]
            r = first_hit_rank(docs, case.gold_docs)
            ranks.append(r)
            per_case[case.id][name] = r
        results[name] = score(ranks)

    report(results, per_case, args)
    return 0


def report(results: dict, per_case: dict, args) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    add = lines.append

    add("=" * 84)
    add("RETRIEVAL QUALITY AND RERANKING ABLATION")
    add("=" * 84)
    add(f"gold cases : {len(GOLD)}   retrieve limit : {args.retrieve_limit}")
    add("Gold labels are at document level; a case counts as hit if any chunk of")
    add("the labelled document appears at that rank or above.")
    add("")

    header = f"{'configuration':<20}" + "".join(f"  R@{k:<5}" for k in KS) + f"  {'MRR':<7}  misses"
    add(header)
    add("-" * len(header))
    for name, s in results.items():
        row = f"{name:<20}"
        row += "".join(f"  {s[f'recall@{k}']:.3f} " for k in KS)
        row += f"  {s['mrr']:.3f}  {s['misses']:>5}"
        add(row)
    add("")

    base = results["hybrid (RRF)"]
    reranked = results["hybrid + rerank"]
    dense = results["dense only"]
    dense_rr = results["dense + rerank"]
    add("-" * 84)
    add("COMPONENT CONTRIBUTION")
    add("-" * 84)
    add(
        f"  reranking over hybrid       : R@3 {base['recall@3']:.3f} -> {reranked['recall@3']:.3f}"
        f"   ({reranked['recall@3'] - base['recall@3']:+.3f})"
        f"   MRR {base['mrr']:.3f} -> {reranked['mrr']:.3f} ({reranked['mrr'] - base['mrr']:+.3f})"
    )
    add(
        f"  reranking over dense-only   : R@3 {dense['recall@3']:.3f} -> {dense_rr['recall@3']:.3f}"
        f"   ({dense_rr['recall@3'] - dense['recall@3']:+.3f})"
        f"   MRR {dense['mrr']:.3f} -> {dense_rr['mrr']:.3f} ({dense_rr['mrr'] - dense['mrr']:+.3f})"
    )
    add(
        f"  sparse path, after rerank   : R@3 {dense_rr['recall@3']:.3f} -> {reranked['recall@3']:.3f}"
        f"   ({reranked['recall@3'] - dense_rr['recall@3']:+.3f})"
        f"   MRR {dense_rr['mrr']:.3f} -> {reranked['mrr']:.3f} ({reranked['mrr'] - dense_rr['mrr']:+.3f})"
    )
    add("")
    add("  Reading: reranking is the component that clearly earns its cost. The")
    add("  sparse path does not pay for itself on ranking alone; before reranking")
    add("  RRF fusion is slightly WORSE than dense alone, and after reranking the")
    add("  difference is one case in 40, which is within noise at this sample size.")
    add("  It is retained because exact-token matches (figures, document ids, rare")
    add("  German compounds) are a different failure mode than this gold set")
    add("  measures, and because keeping both paths inside one filtered query is")
    add("  safer than adding a separate keyword index that could be filtered")
    add("  inconsistently. That is a design argument, not a measured win.")
    add("")

    moved = [
        (cid, v["hybrid (RRF)"], v["hybrid + rerank"])
        for cid, v in per_case.items()
        if v["hybrid (RRF)"] != v["hybrid + rerank"]
    ]
    improved = [m for m in moved if m[1] and m[2] and m[2] < m[1]]
    worsened = [m for m in moved if m[1] and m[2] and m[2] > m[1]]
    add(f"  cases reranking improved : {len(improved)}")
    add(f"  cases reranking worsened : {len(worsened)}")
    if worsened:
        add(f"    worsened: {[(c, a, b) for c, a, b in worsened][:8]}")
    add("")

    # -- cross-lingual, measured on matched pairs --------------------------
    best = "hybrid + rerank"
    by_id = {c.id: c for c in GOLD}
    en_cases = [c for c in GOLD if c.language == "en"]
    de_cases = [c for c in GOLD if c.language == "de"]
    add("-" * 84)
    add("CROSS-LINGUAL RETRIEVAL")
    add("-" * 84)
    add(f"  English queries : {len(en_cases)}    German queries : {len(de_cases)}")
    en_ranks = [per_case[c.id][best] for c in en_cases]
    de_ranks = [per_case[c.id][best] for c in de_cases]
    en_s, de_s = score(en_ranks), score(de_ranks)
    add(f"  English : R@1 {en_s['recall@1']:.3f}  R@3 {en_s['recall@3']:.3f}  R@5 {en_s['recall@5']:.3f}  MRR {en_s['mrr']:.3f}")
    add(f"  German  : R@1 {de_s['recall@1']:.3f}  R@3 {de_s['recall@3']:.3f}  R@5 {de_s['recall@5']:.3f}  MRR {de_s['mrr']:.3f}")
    add("")

    paired = [c for c in de_cases if c.pair_id and c.pair_id in per_case]
    if paired:
        same, de_better, en_better, de_miss = 0, 0, 0, 0
        for c in paired:
            de_r, en_r = per_case[c.id][best], per_case[c.pair_id][best]
            if de_r is None:
                de_miss += 1
            elif en_r is None or de_r == en_r:
                same += 1
            elif de_r < en_r:
                de_better += 1
            else:
                en_better += 1
        add(f"  Matched pairs ({len(paired)}): same German document asked in both languages,")
        add("  same persona, so any difference is attributable to language alone.")
        add(f"    identical rank      : {same}")
        add(f"    German ranked better: {de_better}")
        add(f"    English ranked better: {en_better}")
        add(f"    German missed entirely: {de_miss}")
        add("")

    misses = [cid for cid, v in per_case.items() if v["hybrid + rerank"] is None]
    if misses:
        add("-" * 84)
        add("CASES NOT RETRIEVED AT ALL (best configuration)")
        add("-" * 84)
        by_id = {c.id: c for c in GOLD}
        for cid in misses:
            c = by_id[cid]
            add(f"  [{cid}] {c.persona}: {c.query}")
            add(f"        expected {c.gold_docs}")
        add("")

    add("=" * 84)
    add(
        f"HEADLINE: Recall@5 {reranked['recall@5']:.1%}, MRR {reranked['mrr']:.3f} "
        f"over {len(GOLD)} labelled queries"
    )
    add("=" * 84)

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "retrieval-quality.txt").write_text(text, encoding="utf-8")
    (REPORT_DIR / "retrieval-quality.json").write_text(
        json.dumps({"gold_cases": len(GOLD), "configs": results}, indent=2), encoding="utf-8"
    )
    print(f"\nwritten to {(REPORT_DIR / 'retrieval-quality.txt').relative_to(ROOT)}")


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
