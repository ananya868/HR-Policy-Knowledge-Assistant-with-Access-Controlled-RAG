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

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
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

# The web frontend's dev server runs on another port; in production the built
# frontend is served by this app from the same origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "trace_cache"
WEB_DIST = ROOT / "web" / "dist"

_state: dict[str, Any] = {}


def _startup() -> None:
    if _state:
        return
    url = os.environ.get("HRRAG_QDRANT_URL")
    _state["store"] = (
        ChunkStore.server(url) if url else ChunkStore.local(str(ROOT / "data" / "qdrant"))
    )
    _state["embedder"] = Embedder()
    _state["reranker"] = Reranker()
    # Warm both models once. The first GPU call pays for kernel setup, which
    # would otherwise inflate the first query's timings, and cached replays
    # would keep showing those inflated numbers.
    _state["embedder"].encode_query("warm up")
    _state["reranker"]._model.compute_score([["warm up", "warm up"]])
    try:
        _state["llm"] = make_llm_client()
        _state["llm_model"] = getattr(_state["llm"], "model", "unknown")
        _state["llm_provider"] = getattr(_state["llm"], "provider", "anthropic")
    except RuntimeError:
        _state["llm"] = None
        _state["llm_model"] = None
        _state["llm_provider"] = None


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
        "generation_provider": _state.get("llm_provider"),
        "device": _state["embedder"].device,
    }


@app.get("/personas", response_model=list[PersonaOut])
def list_personas() -> list[PersonaOut]:
    return [_persona_out(u) for u in personas.PERSONAS.values()]


@app.get("/corpus")
def corpus() -> dict:
    """Document inventory with access tags and paragraph outlines.

    Each document lists its paragraphs (chunk id and heading) so the frontend
    can draw them, but never their text: this endpoint is visible to every
    persona, so text here would bypass the permission filter entirely.
    """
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
                    "category_number": pl.get("category_number"),
                    "confidentiality_level": pl.get("confidentiality_level"),
                    "allowed_roles": pl.get("allowed_roles"),
                    "allowed_regions": pl.get("allowed_regions"),
                    "allowed_employment_types": pl.get("allowed_employment_types"),
                    "allowed_seniority": pl.get("allowed_seniority"),
                    "paragraphs": [],
                }
            hp = pl.get("heading_path") or []
            seen[d]["paragraphs"].append(
                {
                    "chunk_id": pl["chunk_id"],
                    "heading": hp[-1] if hp else pl.get("doc_title"),
                    "order": pl.get("char_start", 0),
                }
            )
        if offset is None:
            break
    docs = sorted(seen.values(), key=lambda d: d["doc_id"])
    for d in docs:
        d["paragraphs"].sort(key=lambda c: c["order"])
        d["chunks"] = len(d["paragraphs"])
    return {"documents": docs, "total_paragraphs": sum(d["chunks"] for d in docs)}


def _provider_error(exc: Exception) -> str:
    """A short, user-facing reason for an LLM provider failure."""
    text = str(exc)
    if "insufficient_quota" in text or "credit" in text.lower():
        return "The AI provider account has no credit left, so no answer was generated."
    if "429" in text:
        return "The AI provider is rate-limiting requests. Try again shortly."
    if "401" in text or "api key" in text.lower():
        return "The AI provider rejected the API key."
    return f"The AI provider call failed ({type(exc).__name__})."


def _cache_enabled() -> bool:
    return os.environ.get("HRRAG_TRACE_CACHE", "1") != "0"


def _cache_path(req: "AskRequest") -> Path:
    key = json.dumps(
        {
            "v": 4,
            # Part of the key so a cached answer from one model is never
            # replayed as if another model had written it.
            "model": _state.get("llm_model"),
            "user": req.user_id,
            "q": req.question.strip(),
            "gen": req.generate,
            "k": req.top_k,
            "limit": req.retrieve_limit,
        },
        sort_keys=True,
    )
    return CACHE_DIR / (hashlib.sha256(key.encode("utf-8")).hexdigest()[:24] + ".json")


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    _startup()
    try:
        user = personas.get(req.user_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None

    # A repeated question is replayed from disk. This keeps demo recordings
    # instant, free and identical between takes; a new question runs live.
    cache_file = _cache_path(req)
    if _cache_enabled() and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached["cached"] = True
        return cached

    result = _run_pipeline(req, user)

    if _cache_enabled() and (not req.generate or result["answer"].get("generated")):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    result["cached"] = False
    return result


def _run_pipeline(req: "AskRequest", user: User) -> dict:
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
        "terms": embedder.query_terms(req.question, enc),
        "dense_preview": embedder.dense_preview(enc),
    }

    # -- stage 3b: relevance of every permitted paragraph ------------------
    # A dense-only filtered search over the whole permitted set, used only to
    # paint how strongly each paragraph matches. Locked paragraphs are absent
    # because the filter excludes them here too.
    # prefetch_limit must cover the whole collection, otherwise only the top
    # 50 come back and unscored-but-permitted documents would look locked.
    heat_points = store.search(
        req.question,
        user,
        embedder,
        limit=2000,
        prefetch_limit=2000,
        use_dense=True,
        use_sparse=False,
    )
    trace["heat"] = {
        "permitted_paragraphs": len(heat_points),
        "scores": {p.payload["chunk_id"]: round(float(p.score), 4) for p in heat_points},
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
                # Permitted content only: these passed the filter.
                "text": p.payload["text"],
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
                "doc_id": c.doc_id,
                "doc_title": c.payload["doc_title"],
                "heading_path": c.heading_path,
                "rerank_score": round(c.score, 4),
                "retrieval_rank": before.index(c.chunk_id) + 1,
                "text": c.text,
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
    if req.generate and _state["llm"] is None:
        answer_block["reason"] = "No AI API key is configured. Set GROQ_API_KEY in .env."
    elif req.generate:
        t0 = time.perf_counter()
        try:
            llm = _state["llm"]
            answer = generate_answer(req.question, user, context, llm)
            u = answer.usage or {}
            cost = None
            if hasattr(llm, "price_in_per_1m") and u.get("input_tokens") is not None:
                cost = round(
                    u["input_tokens"] / 1e6 * llm.price_in_per_1m
                    + (u.get("output_tokens") or 0) / 1e6 * llm.price_out_per_1m,
                    6,
                )
            answer_block = {
                "generated": True,
                "provider": _state.get("llm_provider"),
                "cost_usd": cost,
                "model": _state["llm_model"],
                "ms": round((time.perf_counter() - t0) * 1000, 1),
                "text": answer.text,
                "citations": answer.citations,
                "invalid_citations": answer.invalid_citations,
                "usage": answer.usage,
                "denied_note": answer.denied_note,
            }
        except Exception as exc:
            # Everything up to here ran locally and is still worth showing. A
            # provider failure (no credit, rate limit, network) degrades the
            # answer step instead of discarding the whole trace.
            answer_block["reason"] = _provider_error(exc)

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


# Serve the built web frontend from the same origin. Mounted last so the API
# routes above take precedence. Absent until `npm run build` has been run in web/.
if WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIST), html=True), name="web")
