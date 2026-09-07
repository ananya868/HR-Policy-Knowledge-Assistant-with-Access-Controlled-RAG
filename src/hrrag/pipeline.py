"""End-to-end query pipeline: filter, retrieve, rerank, generate, log.

The ordering matters and is the whole design. Permission filtering happens in
step 2, inside the vector search. Every later stage can only narrow what that
step returned, never widen it.
"""

from __future__ import annotations

from dataclasses import dataclass

from .audit import AuditLog
from .embedding import Embedder
from .generation import Answer, LLMClient, generate_answer
from .models import User
from .reranker import RankedChunk, Reranker
from .store import ChunkStore


@dataclass
class QueryResult:
    answer: Answer
    context: list[RankedChunk]
    n_retrieved: int
    audit_id: int | None


class Pipeline:
    def __init__(
        self,
        store: ChunkStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        llm: LLMClient | None = None,
        audit: AuditLog | None = None,
    ):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.llm = llm
        self.audit = audit

    def retrieve(self, query: str, user: User, limit: int = 20) -> list:
        """Permission-filtered retrieval. `user` is required: there is no code
        path from the pipeline to an unfiltered search."""
        return self.store.search(query, user, self.embedder, limit=limit)

    def ask(
        self,
        query: str,
        user: User,
        retrieve_limit: int = 12,
        top_k: int = 6,
    ) -> QueryResult:
        """Answer one question as `user`.

        `retrieve_limit` of 12 is measured, not guessed. Reranking cost scales
        with the candidate count, and on the 115-case gold set quality is
        identical at 20 and 12 (R@1 0.887, R@3 0.991, MRR 0.936) while rerank
        latency drops from 457ms to 240ms. At 8 candidates quality starts to
        slip, so 12 is the knee of the curve.
        """
        points = self.retrieve(query, user, limit=retrieve_limit)

        if self.reranker is not None:
            context = self.reranker.rerank(query, points, top_k=top_k)
        else:
            context = [
                RankedChunk(
                    chunk_id=p.payload["chunk_id"],
                    doc_id=p.payload["doc_id"],
                    score=float(p.score),
                    retrieval_score=float(p.score),
                    payload=p.payload,
                )
                for p in points[:top_k]
            ]

        # Reranking may only narrow the permitted set. Enforced, not assumed.
        permitted = {p.payload["chunk_id"] for p in points}
        assert {c.chunk_id for c in context} <= permitted, (
            "reranking introduced a chunk that retrieval did not authorise"
        )

        if self.llm is None:
            raise RuntimeError("no LLM client configured; use retrieve() for retrieval only")

        answer = generate_answer(query, user, context, self.llm)

        audit_id = None
        if self.audit is not None:
            audit_id = self.audit.record(
                user=user,
                query=query,
                retrieved_ids=[p.payload["chunk_id"] for p in points],
                context_ids=[c.chunk_id for c in context],
                answered=bool(context) and answer.is_valid,
                invalid_citations=answer.invalid_citations,
            )

        return QueryResult(
            answer=answer,
            context=context,
            n_retrieved=len(points),
            audit_id=audit_id,
        )
