"""FastAPI service exposing a fully traced query pipeline.

Two things about this API are deliberate.

**Identity is resolved server-side.** The client sends a user id, never a role.
In a real deployment those attributes come from the identity provider (Entra
ID, LDAP, the HR system). A client that could name its own role would make the
whole access-control story meaningless, so the API is written the way it would
have to be written in production even though the demo has no real IdP.

**The trace includes an x-ray of what was blocked.** `/ask` optionally reports
which chunks an unfiltered search would have returned and which permission axis
excluded each one. That view exists only to make the mechanism visible in the
demo. It reports document titles, section breadcrumbs and scores, and it never
returns the text of a blocked chunk, because doing so would leak in the very
UI built to demonstrate that nothing leaks.
"""

from __future__ import annotations

import os
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import personas
from .embedding import Embedder
from .filters import build_permission_filter, describe_filter
from .generation import SYSTEM_PROMPT, build_user_prompt, generate_answer, make_llm_client
from .models import Region, User
from .reranker import RankedChunk, Reranker
from .store import ChunkStore

app = FastAPI(
    title="HR & Policy Knowledge Assistant",
    description="Access-controlled RAG with a fully traced retrieval pipeline.",
    version="1.0.0",
)

_state: dict[str, Any] = {}


def _startup() -> None:
    if _state:
        return
    url = os.environ.get("HRRAG_QDRANT_URL")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    _state["store"] = (
        ChunkStore.server(url) if url else ChunkStore.local(os.path.join(root, "data", "qdrant"))
    )
    _state["embedder"] = Embedder()
    _state["reranker"] = Reranker()
    try:
        _state["llm"] = make_llm_client()
        _state["llm_model"] = getattr(_state["llm"], "model", "unknown")
    except RuntimeError:
        _state["llm"] = None
        _state["llm_model"] = None


@app.on_event("startup")
def on_startup() -> None:
    _startup()


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------


class AskRequest(BaseModel):
    # Note: a user *id* only. Attributes are resolved server-side on purpose.
    user_id: str
    question: str = Field(min_length=1)
    top_k: int = 6
    retrieve_limit: int = 12
    generate: bool = True
    include_blocked_xray: bool = True


class PersonaOut(BaseModel):
    user_id: str
    display_name: str
    role: str
    region: str
    employment_type: str
    seniority: str


def _persona_out(u: User) -> PersonaOut:
    return PersonaOut(
        user_id=u.user_id,
        display_name=u.display_name,
        role=u.role.value,
        region=u.region.value,
        employment_type=u.employment_type.value,
        seniority=u.seniority.value,
    )


# --------------------------------------------------------------------------
# Permission helpers
# --------------------------------------------------------------------------


def _axis_failures(payload: dict, user: User) -> list[str]:
    """Which permission axes a chunk fails for this user, in plain words."""
    failures = []
    if user.role.value not in payload.get("allowed_roles", []):
        failures.append(
            f"role: needs one of {payload.get('allowed_roles')}, user is {user.role.value}"
        )
    regions = payload.get("allowed_regions", [])
    if user.region.value not in regions and Region.ALL.value not in regions:
        failures.append(f"region: scoped to {regions}, user is at {user.region.value}")
    if user.employment_type.value not in payload.get("allowed_employment_types", []):
        failures.append(
            f"employment type: needs one of {payload.get('allowed_employment_types')}, "
            f"user is {user.employment_type.value}"
        )
    if user.seniority.value not in payload.get("allowed_seniority", []):
        failures.append(
            f"seniority: needs one of {payload.get('allowed_seniority')}, "
            f"user is {user.seniority.value}"
        )
    return failures


def _filter_clauses(user: User) -> list[dict]:
    return [
        {
            "axis": "role",
            "condition": "allowed_roles contains",
            "value": user.role.value,
        },
        {
            "axis": "region",
            "condition": "allowed_regions contains any of",
            "value": f"{user.region.value} or All",
        },
        {
            "axis": "employment type",
            "condition": "allowed_employment_types contains",
            "value": user.employment_type.value,
        },
        {
            "axis": "seniority",
            "condition": "allowed_seniority contains",
            "value": user.seniority.value,
        },
    ]


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------


@app.get("/health")
def health() -> dict:
    _startup()
    return {
        "status": "ok",
        "chunks_indexed": _state["store"].count(),
        "generation_available": _state["llm"] is not None,
        "generation_model": _state["llm_model"],
        "device": _state["embedder"].device,
    }


@app.get("/personas", response_model=list[PersonaOut])
def list_personas() -> list[PersonaOut]:
    return [_persona_out(u) for u in personas.PERSONAS.values()]


@app.get("/corpus")
def corpus() -> dict:
    """Document inventory with access tags, for the corpus view in the demo."""
    _startup()
    store = _state["store"]
    seen: dict[str, dict] = {}
    offset = None
    while True:
        points, offset = store.client.scroll(
            collection_name=store.collection, limit=256, offset=offset, with_payload=True
        )
        for p in points:
            pl = p.payload
            d = pl["doc_id"]
            if d not in seen:
                seen[d] = {
                    "doc_id": d,
                    "title": pl.get("doc_title"),
                    "category": pl.get("category"),
                    "confidentiality_level": pl.get("confidentiality_level"),
                    "allowed_roles": pl.get("allowed_roles"),
                    "allowed_regions": pl.get("allowed_regions"),
                    "allowed_employment_types": pl.get("allowed_employment_types"),
                    "allowed_seniority": pl.get("allowed_seniority"),
                    "chunks": 0,
                }
            seen[d]["chunks"] += 1
        if offset is None:
            break
    return {"documents": sorted(seen.values(), key=lambda d: d["doc_id"])}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    _startup()
    try:
        user = personas.get(req.user_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None

    store, embedder, reranker = _state["store"], _state["embedder"], _state["reranker"]
    trace: dict[str, Any] = {}

    # -- stage 1: identity -------------------------------------------------
    trace["identity"] = {
        "resolved_server_side": True,
        "note": "Attributes come from the server's persona registry, standing in "
                "for an identity provider. The client sends only a user id.",
        "user": _persona_out(user).model_dump(),
    }

    # -- stage 2: filter construction --------------------------------------
    qfilter = build_permission_filter(user)
    trace["filter"] = {
        "description": describe_filter(user),
        "clauses": _filter_clauses(user),
        "composition": "AND (all four must hold)",
        "qdrant_filter": qfilter.model_dump(exclude_none=True),
    }

    # -- stage 3: embedding ------------------------------------------------
    t0 = time.perf_counter()
    enc = embedder.encode_query(req.question)
    t_embed = (time.perf_counter() - t0) * 1000
    trace["embedding"] = {
        "model": embedder.model_name,
        "device": embedder.device,
        "dense_dims": len(enc.dense),
        "sparse_terms": len(enc.sparse_indices),
        "ms": round(t_embed, 1),
    }

    # -- stage 4: filtered retrieval ---------------------------------------
    t0 = time.perf_counter()
    points = store.search(req.question, user, embedder, limit=req.retrieve_limit)
    t_search = (time.perf_counter() - t0) * 1000
    trace["retrieval"] = {
        "ms": round(t_search, 1),
        "returned": len(points),
        "filter_applied": "inside the vector search, on both the dense and sparse paths",
        "candidates": [
            {
                "chunk_id": p.payload["chunk_id"],
                "doc_id": p.payload["doc_id"],
                "doc_title": p.payload["doc_title"],
                "heading_path": p.payload["heading_path"],
                "score": round(float(p.score), 4),
            }
            for p in points
        ],
    }

    # -- stage 4b: x-ray of what the filter removed ------------------------
    if req.include_blocked_xray:
        unfiltered = store.search(req.question, None, embedder, limit=req.retrieve_limit)
        allowed_ids = {p.payload["chunk_id"] for p in points}
        blocked = []
        for p in unfiltered:
            if p.payload["chunk_id"] in allowed_ids:
                continue
            reasons = _axis_failures(p.payload, user)
            if not reasons:
                continue  # displaced by ranking, not by permission
            blocked.append(
                {
                    "chunk_id": p.payload["chunk_id"],
                    "doc_id": p.payload["doc_id"],
                    "doc_title": p.payload["doc_title"],
                    "heading_path": p.payload["heading_path"],
                    "confidentiality_level": p.payload.get("confidentiality_level"),
                    "score_if_unfiltered": round(float(p.score), 4),
                    "blocked_by": reasons,
                    # text is deliberately absent
                }
            )
        trace["blocked_xray"] = {
            "demo_only": True,
            "note": "This view does not exist in production. It runs a second, "
                    "unfiltered search purely to show what the filter removed. "
                    "Titles and scores are shown; the text of a blocked chunk is "
                    "never returned.",
            "blocked_count": len(blocked),
            "blocked": blocked,
        }

    # -- stage 5: reranking ------------------------------------------------
    t0 = time.perf_counter()
    context: list[RankedChunk] = reranker.rerank(req.question, points, top_k=req.top_k)
    t_rerank = (time.perf_counter() - t0) * 1000
    before = [p.payload["chunk_id"] for p in points]
    trace["reranking"] = {
        "model": reranker.model_name,
        "ms": round(t_rerank, 1),
        "candidates_in": len(points),
        "kept": len(context),
        "guarantee": "reranking can only reorder and truncate; it has no access "
                     "to the store and cannot introduce a document",
        "ordering": [
            {
                "chunk_id": c.chunk_id,
                "doc_title": c.payload["doc_title"],
                "heading_path": c.heading_path,
                "rerank_score": round(c.score, 4),
                "retrieval_rank": before.index(c.chunk_id) + 1,
            }
            for c in context
        ],
    }

    # -- stage 6: prompt assembly ------------------------------------------
    prompt = build_user_prompt(req.question, user, context)
    trace["prompt"] = {
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": prompt,
        "chars": len(prompt),
        "excerpts": len(context),
        "note": "This is the complete input the model receives. Nothing outside "
                "these excerpts is available to it.",
    }

    # -- stage 7: generation -----------------------------------------------
    answer_block: dict[str, Any] = {"generated": False}
    if req.generate and _state["llm"] is not None:
        t0 = time.perf_counter()
        answer = generate_answer(req.question, user, context, _state["llm"])
        t_gen = (time.perf_counter() - t0) * 1000
        answer_block = {
            "generated": True,
            "model": _state["llm_model"],
            "ms": round(t_gen, 1),
            "text": answer.text,
            "citations": answer.citations,
            "invalid_citations": answer.invalid_citations,
            "usage": answer.usage,
            "denied_note": answer.denied_note,
        }
    elif req.generate:
        answer_block["reason"] = "no LLM API key configured; set OPENAI_API_KEY"

    return {
        "question": req.question,
        "trace": trace,
        "answer": answer_block,
        "timings_ms": {
            "embed": round(t_embed, 1),
            "search": round(t_search, 1),
            "rerank": round(t_rerank, 1),
            "generate": answer_block.get("ms", 0),
        },
    }
