"""Cross-encoder reranking of retrieved candidates.

Retrieval optimises for recall: it casts a wide net inside the permitted set.
Reranking optimises for precision: a cross-encoder scores each candidate
against the query jointly rather than through independent embeddings, which is
markedly better at ordering but far too slow to run over a whole collection.

Security note: reranking can only reorder and truncate what retrieval already
returned. It has no access to the store and cannot introduce a document. That
is a property worth preserving deliberately, and it is asserted in the tests:
the reranked set must always be a subset of the filtered candidate set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from qdrant_client import models as qm

from .embedding import resolve_device

MODEL_NAME = "BAAI/bge-reranker-v2-m3"


@dataclass(frozen=True)
class RankedChunk:
    """A candidate with both its retrieval and its rerank score."""

    chunk_id: str
    doc_id: str
    score: float
    retrieval_score: float
    payload: dict

    @property
    def heading_path(self) -> list[str]:
        return self.payload.get("heading_path", [])

    @property
    def text(self) -> str:
        return self.payload.get("text", "")


class Reranker:
    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None, use_fp16: bool = True):
        from FlagEmbedding import FlagReranker

        self.device = device or resolve_device()
        self.model_name = model_name
        self._model = FlagReranker(
            model_name,
            use_fp16=use_fp16 and self.device == "cuda",
            devices=self.device,
        )

    def rerank(
        self,
        query: str,
        points: Sequence[qm.ScoredPoint],
        top_k: int = 6,
        max_length: int = 1024,
    ) -> list[RankedChunk]:
        """Reorder `points` by cross-encoder relevance and keep the best `top_k`.

        The output is always a subset of the input, so the permission boundary
        established during retrieval is preserved by construction.
        """
        if not points:
            return []

        pairs = [[query, p.payload["embed_text"]] for p in points]
        scores = self._model.compute_score(pairs, max_length=max_length, normalize=True)
        if not isinstance(scores, list):
            scores = [scores]

        ranked = [
            RankedChunk(
                chunk_id=p.payload["chunk_id"],
                doc_id=p.payload["doc_id"],
                score=float(s),
                retrieval_score=float(p.score),
                payload=p.payload,
            )
            for p, s in zip(points, scores)
        ]
        ranked.sort(key=lambda r: r.score, reverse=True)
        return ranked[:top_k]
