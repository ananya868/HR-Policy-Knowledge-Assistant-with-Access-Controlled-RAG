"""Qdrant-backed chunk store with permission filtering applied at search time.

The important property of this module is where the filter goes. It is attached
to each prefetch branch of the hybrid query, so both the dense and the sparse
retrieval paths are constrained before any candidate is produced. Filtering one
path and forgetting the other is the classic way this gets quietly broken, so
the filter is built once and passed to every branch.
"""

from __future__ import annotations

import uuid
from typing import Sequence

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from .embedding import DENSE_DIM, Embedder
from .filters import PERMISSION_PAYLOAD_KEYS, build_permission_filter
from .models import Chunk, User

COLLECTION = "hr_policy_chunks"
DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"


class PermissionPayloadError(Exception):
    """Raised when a chunk would be indexed without complete permission tags."""


class StoreLockedError(RuntimeError):
    """The embedded store is already open in another process.

    Qdrant's embedded mode allows a single writer, which is easy to hit when a
    dev server, a script and a test run are all pointed at the same directory.
    The underlying error is a portalocker traceback that says nothing about how
    to recover, so it is translated here into something actionable.
    """


def _point_id(chunk_id: str) -> str:
    """Stable UUID derived from the chunk id, so re-indexing is idempotent."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def chunk_payload(chunk: Chunk) -> dict:
    payload = chunk.model_dump(mode="json")
    for key in PERMISSION_PAYLOAD_KEYS:
        value = payload.get(key)
        if not value:
            raise PermissionPayloadError(
                f"{chunk.chunk_id}: '{key}' is missing or empty; refusing to index"
            )
    return payload


class ChunkStore:
    def __init__(self, client: QdrantClient, collection: str = COLLECTION):
        self.client = client
        self.collection = collection

    @classmethod
    def local(cls, path: str, collection: str = COLLECTION) -> "ChunkStore":
        """Embedded mode: no server required. Exact search, identical filtering.

        Only one process at a time may hold the storage directory.
        """
        try:
            return cls(QdrantClient(path=path), collection)
        except RuntimeError as exc:
            if "already accessed by another instance" not in str(exc):
                raise
            raise StoreLockedError(
                f"The embedded vector store at\n    {path}\n"
                "is already open in another process. Qdrant's embedded mode allows "
                "one process at a time.\n\n"
                "Fix it in one of two ways:\n\n"
                "  1. Stop whatever else is holding it. Usually another "
                "`scripts/serve.py`,\n"
                "     a Streamlit session, an indexing script, or a test run.\n\n"
                "  2. Use a Qdrant server, which supports concurrent access:\n"
                "         docker compose up -d\n"
                "         set HRRAG_QDRANT_URL=http://localhost:6343\n"
                "         python scripts/index_chunks.py --server --url http://localhost:6343\n"
            ) from None

    @classmethod
    def memory(cls, collection: str = COLLECTION) -> "ChunkStore":
        return cls(QdrantClient(":memory:"), collection)

    @classmethod
    def server(cls, url: str = "http://localhost:6333", collection: str = COLLECTION) -> "ChunkStore":
        return cls(QdrantClient(url=url), collection)

    # -- schema ------------------------------------------------------------

    def create_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and not recreate:
            return
        if exists:
            self.client.delete_collection(self.collection)

        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                DENSE_VECTOR: qm.VectorParams(size=DENSE_DIM, distance=qm.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE_VECTOR: qm.SparseVectorParams()},
        )
        self._index_payload_fields()

    def _index_payload_fields(self) -> None:
        """Index the fields the permission filter reads.

        Without these indexes Qdrant can still filter correctly, but it cannot
        use them during graph traversal, which is the behaviour this project
        depends on for both speed and the pre-filtering guarantee.
        """
        for key in (*PERMISSION_PAYLOAD_KEYS, "doc_id", "confidentiality_level"):
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name=key,
                field_schema=qm.PayloadSchemaType.KEYWORD,
            )

    # -- ingestion ---------------------------------------------------------

    def upsert_chunks(
        self, chunks: Sequence[Chunk], embedder: Embedder, batch_size: int = 16
    ) -> int:
        # Validate every payload before embedding anything, so a corpus with a
        # single untagged chunk fails before it can partially populate the
        # collection.
        payloads = [chunk_payload(c) for c in chunks]

        encoded = embedder.encode_documents(
            [c.embed_text for c in chunks], batch_size=batch_size
        )

        points = [
            qm.PointStruct(
                id=_point_id(chunk.chunk_id),
                vector={
                    DENSE_VECTOR: enc.dense,
                    SPARSE_VECTOR: qm.SparseVector(
                        indices=enc.sparse_indices, values=enc.sparse_values
                    ),
                },
                payload=payload,
            )
            for chunk, payload, enc in zip(chunks, payloads, encoded)
        ]

        self.client.upsert(collection_name=self.collection, points=points, wait=True)
        return len(points)

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    # -- retrieval ---------------------------------------------------------

    def search(
        self,
        query: str,
        user: User | None,
        embedder: Embedder,
        limit: int = 10,
        prefetch_limit: int = 50,
        use_dense: bool = True,
        use_sparse: bool = True,
    ) -> list[qm.ScoredPoint]:
        """Hybrid filtered search.

        `user=None` performs an UNFILTERED search. That exists solely so the
        test suite can prove a restricted chunk would have been retrieved
        without the filter; it must never be reachable from the application.
        """
        if not (use_dense or use_sparse):
            raise ValueError("at least one of use_dense/use_sparse must be True")

        perm = build_permission_filter(user) if user is not None else None
        enc = embedder.encode_query(query)

        prefetch: list[qm.Prefetch] = []
        if use_dense:
            prefetch.append(
                qm.Prefetch(
                    query=enc.dense,
                    using=DENSE_VECTOR,
                    filter=perm,
                    limit=prefetch_limit,
                )
            )
        if use_sparse:
            prefetch.append(
                qm.Prefetch(
                    query=qm.SparseVector(
                        indices=enc.sparse_indices, values=enc.sparse_values
                    ),
                    using=SPARSE_VECTOR,
                    filter=perm,
                    limit=prefetch_limit,
                )
            )

        response = self.client.query_points(
            collection_name=self.collection,
            prefetch=prefetch,
            query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            # Applied again to the fused result. Redundant when the prefetch
            # filters are correct, which is exactly why it is here.
            query_filter=perm,
            limit=limit,
            with_payload=True,
        )
        return response.points
