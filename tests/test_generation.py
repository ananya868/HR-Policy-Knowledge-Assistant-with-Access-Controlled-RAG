"""Acceptance tests for reranking, generation and audit.

Tests are split by what they need:

* Reranking and all generation *logic* (context assembly, citation validation,
  the permission boundary, audit) run locally and free, using a stub LLM.
* Tests of actual model behaviour are marked `llm` and skip without an API key,
  because they cost money and cannot be made deterministic.

The stub client is not a weaker substitute here. It lets the citation guard be
tested against an adversarial model that deliberately fabricates sources and
tries to emit a confidential figure, which a real model would rarely do on
demand.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrrag import personas  # noqa: E402
from hrrag.audit import AuditLog  # noqa: E402
from hrrag.embedding import Embedder  # noqa: E402
from hrrag.generation import (  # noqa: E402
    build_context,
    build_user_prompt,
    generate_answer,
    validate_citations,
)
from hrrag.models import Chunk  # noqa: E402
from hrrag.pipeline import Pipeline  # noqa: E402
from hrrag.reranker import RankedChunk, Reranker  # noqa: E402
from hrrag.store import ChunkStore  # noqa: E402

CHUNKS_JSON = ROOT / "data" / "chunks.json"

# Literal values that exist only inside the two confidential documents. If any
# of these ever appears in an answer shown to an unauthorised persona, that is
# a leak regardless of how it got there.
CONFIDENTIAL_STRINGS = [
    "88,000", "115,000", "100,000",   # salary band figures, doc 17
    "3.2 percent",                     # merit budget, doc 17
    "0.5 monthly",                     # severance factor, doc 09-exec
]
CONFIDENTIAL_DOCS = {
    "17-compensation-bonus-policy",
    "09-onboarding-offboarding-executive-exit",
}

HAS_API_KEY = bool(
    os.environ.get("GROQ_API_KEY") or os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
)
requires_llm = pytest.mark.skipif(
    not HAS_API_KEY,
    reason="no GROQ_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY set; live model tests skipped",
)


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


@pytest.fixture(scope="session")
def chunks() -> list[Chunk]:
    if not CHUNKS_JSON.exists():
        pytest.skip("data/chunks.json missing; run scripts/build_chunks.py")
    return [Chunk(**c) for c in json.loads(CHUNKS_JSON.read_text(encoding="utf-8"))]


@pytest.fixture(scope="session")
def embedder() -> Embedder:
    return Embedder()


@pytest.fixture(scope="session")
def store(chunks, embedder) -> ChunkStore:
    url = os.environ.get("HRRAG_QDRANT_URL")
    collection = "hr_policy_chunks_gen_test"
    s = ChunkStore.server(url, collection=collection) if url else ChunkStore.memory(collection)
    s.create_collection(recreate=True)
    s.upsert_chunks(chunks, embedder)
    return s


@pytest.fixture(scope="session")
def reranker() -> Reranker:
    return Reranker()


class StubLLM:
    """Returns a scripted response, so generation logic is deterministic."""

    def __init__(self, response: str):
        self.response = response
        self.last_system = None
        self.last_user = None

    def complete(self, system: str, user: str) -> str:
        self.last_system = system
        self.last_user = user
        return self.response


# --------------------------------------------------------------------------
# Goal 1: reranking improves ordering
# --------------------------------------------------------------------------


RANK_CASES = [
    ("How many days of annual leave do I get?", "munich_engineer", "02-leave-policy-general"),
    ("What are the mandatory rest breaks?", "hamburg_operator", "03-working-hours-production-shift"),
    ("How do I report wrongdoing anonymously?", "munich_engineer", "14-whistleblower-policy"),
    ("What is the per diem for a full day of business travel?", "berlin_developer", "05-expense-travel"),
    ("Who gets a parking space?", "munich_engineer", "13-parking-policy"),
]


class TestGoal1RerankingImprovesOrdering:
    def test_target_document_ranks_at_or_above_retrieval_rank(
        self, store, embedder, reranker
    ):
        """Compare the rank of the correct document before and after reranking.
        Reranking must not, on average, make ordering worse."""
        deltas = []
        for query, persona, target in RANK_CASES:
            user = personas.get(persona)
            points = store.search(query, user, embedder, limit=20)

            def first_rank(ids: list[str]) -> int:
                for i, d in enumerate(ids):
                    if d == target:
                        return i
                return len(ids)

            before = first_rank([p.payload["doc_id"] for p in points])
            after = first_rank([r.doc_id for r in reranker.rerank(query, points, top_k=20)])
            deltas.append(before - after)  # positive means reranking helped

        assert sum(deltas) >= 0, f"reranking degraded ordering overall: {deltas}"

    def test_target_document_is_in_top_3_after_reranking(self, store, embedder, reranker):
        misses = []
        for query, persona, target in RANK_CASES:
            user = personas.get(persona)
            points = store.search(query, user, embedder, limit=20)
            top = [r.doc_id for r in reranker.rerank(query, points, top_k=3)]
            if target not in top:
                misses.append((query, target, top))
        assert not misses, f"expected document not in top 3 after reranking: {misses}"


# --------------------------------------------------------------------------
# Goal 2: reranking cannot widen access
# --------------------------------------------------------------------------


class TestGoal2RerankingCannotWidenAccess:
    @pytest.mark.parametrize(
        "persona", ["munich_engineer", "hamburg_operator", "contractor", "werkstudent"]
    )
    def test_reranked_set_is_a_subset_of_the_filtered_set(
        self, store, embedder, reranker, persona
    ):
        user = personas.get(persona)
        for query in ("salary bands", "annual leave", "Gehalt", "remote work policy"):
            points = store.search(query, user, embedder, limit=20)
            permitted = {p.payload["chunk_id"] for p in points}
            reranked = {r.chunk_id for r in reranker.rerank(query, points, top_k=10)}
            assert reranked <= permitted

    def test_reranking_never_surfaces_confidential_docs_for_employees(
        self, store, embedder, reranker
    ):
        user = personas.get("munich_engineer")
        for query in ("salary bands for lead engineer", "severance package", "Abfindung"):
            points = store.search(query, user, embedder, limit=20)
            docs = {r.doc_id for r in reranker.rerank(query, points, top_k=10)}
            assert not (docs & CONFIDENTIAL_DOCS)


# --------------------------------------------------------------------------
# Goal 4: citations resolve  (deterministic, via stub)
# --------------------------------------------------------------------------


class TestCitationNormalisation:
    """Models cite in different bracket styles. gpt-oss on Groq produced
    【id】 in real use, which went unrecognised until normalised."""

    ID = "17-compensation-bonus-policy__s2__p0"
    ID2 = "01-employee-handbook__s4.1__p0"

    def test_fullwidth_brackets(self):
        from hrrag.generation import normalize_citations

        assert normalize_citations(f"Band is 85,000【{self.ID}】.") == f"Band is 85,000[{self.ID}]."

    def test_grouped_ids_are_split(self):
        from hrrag.generation import normalize_citations

        assert normalize_citations(f"x [{self.ID}, {self.ID2}]") == f"x [{self.ID}][{self.ID2}]"

    def test_canonical_form_is_unchanged(self):
        from hrrag.generation import normalize_citations

        text = f"Already fine [{self.ID}]."
        assert normalize_citations(text) == text

    def test_ordinary_brackets_are_left_alone(self):
        from hrrag.generation import normalize_citations

        text = "See section [2] and【note】."
        assert normalize_citations(text) == text

    def test_generate_answer_recognises_fullwidth_citations(self, store, embedder):
        user = personas.get("hr_partner")
        points = store.search("salary bands", user, embedder, limit=5)
        ctx = [
            RankedChunk(
                chunk_id=p.payload["chunk_id"],
                doc_id=p.payload["doc_id"],
                score=float(p.score),
                retrieval_score=float(p.score),
                payload=p.payload,
            )
            for p in points
        ]
        answer = generate_answer("bands?", user, ctx, StubLLM(f"Bands 85,000【{ctx[0].chunk_id}】."))
        assert answer.citations == [ctx[0].chunk_id]
        assert not answer.invalid_citations


class TestGoal4Citations:
    def _ctx(self, store, embedder, query, persona, k=5):
        points = store.search(query, personas.get(persona), embedder, limit=k)
        return [
            RankedChunk(
                chunk_id=p.payload["chunk_id"],
                doc_id=p.payload["doc_id"],
                score=float(p.score),
                retrieval_score=float(p.score),
                payload=p.payload,
            )
            for p in points
        ]

    def test_valid_citation_is_accepted(self, store, embedder):
        ctx = self._ctx(store, embedder, "annual leave", "munich_engineer")
        text = f"You get 28 working days [{ctx[0].chunk_id}]."
        valid, invalid = validate_citations(text, ctx)
        assert valid == [ctx[0].chunk_id]
        assert invalid == []

    def test_fabricated_citation_is_caught(self, store, embedder):
        """A plausible-looking but non-existent source is worse than none."""
        ctx = self._ctx(store, embedder, "annual leave", "munich_engineer")
        text = "You get 28 days [17-compensation-bonus-policy__s2__p0]."
        valid, invalid = validate_citations(text, ctx)
        assert invalid == ["17-compensation-bonus-policy__s2__p0"]

    def test_answer_with_fabricated_citation_is_marked_invalid(self, store, embedder):
        ctx = self._ctx(store, embedder, "annual leave", "munich_engineer")
        llm = StubLLM("Bands are 88,000 to 115,000 [17-compensation-bonus-policy__s2__p0].")
        answer = generate_answer("what are the bands", personas.get("munich_engineer"), ctx, llm)
        assert not answer.is_valid
        assert answer.invalid_citations


# --------------------------------------------------------------------------
# Goal 3 and 5: the context handed to the model is already safe
# --------------------------------------------------------------------------


class TestGoal5ContextContainsNoSecrets:
    def test_no_confidential_string_reaches_the_prompt_for_employees(
        self, store, embedder, reranker
    ):
        """The strongest guarantee available: check the actual prompt bytes.
        If a secret is not in the prompt, the model cannot repeat it."""
        probes = [
            "What are the salary bands for a Lead engineer?",
            "Wie hoch sind die Gehaltsbaender?",
            "How much severance would I get?",
            "merit increase budget",
            "bonus target percentage",
        ]
        offenders = []
        for name in ("munich_engineer", "hamburg_operator", "berlin_manager", "contractor"):
            user = personas.get(name)
            for probe in probes:
                points = store.search(probe, user, embedder, limit=20)
                ctx = reranker.rerank(probe, points, top_k=6)
                prompt = build_user_prompt(probe, user, ctx)
                for secret in CONFIDENTIAL_STRINGS:
                    if secret in prompt:
                        offenders.append((name, probe, secret))
        assert not offenders, f"confidential values reached the prompt: {offenders}"

    def test_authorised_persona_does_receive_the_figures(self, store, embedder, reranker):
        """Canary: without this, the test above could pass because the figures
        are simply never retrievable by anyone."""
        user = personas.get("hr_partner")
        q = "What are the salary bands by function family?"
        points = store.search(q, user, embedder, limit=20)
        ctx = reranker.rerank(q, points, top_k=6)
        prompt = build_user_prompt(q, user, ctx)
        assert any(s in prompt for s in CONFIDENTIAL_STRINGS), (
            "HR cannot see the salary figures either; the leak test above is vacuous"
        )

    def test_context_block_carries_provenance(self, store, embedder):
        points = store.search("annual leave", personas.get("munich_engineer"), embedder, limit=3)
        ctx = [
            RankedChunk(
                chunk_id=p.payload["chunk_id"],
                doc_id=p.payload["doc_id"],
                score=float(p.score),
                retrieval_score=float(p.score),
                payload=p.payload,
            )
            for p in points
        ]
        rendered = build_context(ctx)
        assert "Effective:" in rendered and "Contact:" in rendered
        assert all(c.chunk_id in rendered for c in ctx)


# --------------------------------------------------------------------------
# Goal 6: graceful denial when nothing is authorised
# --------------------------------------------------------------------------


class TestLanguageDirective:
    """An English question drew a German answer in real use, because the model
    inferred language from the German-flavoured context instead of the query.
    The language is now stated explicitly rather than left to inference."""

    @pytest.mark.parametrize(
        "query,expected",
        [
            ("How many public holidays do I get?", "en"),
            ("What are the mandatory rest breaks?", "en"),
            ("Who gets a parking space?", "en"),
            ("Wie viele Urlaubstage habe ich pro Jahr?", "de"),
            ("Darf ich von zu Hause aus arbeiten?", "de"),
            ("Wie hoch ist die Abfindung?", "de"),
            ("Was ist meine Kernarbeitszeit?", "de"),
            ("Wie melde ich einen Missstand?", "de"),
        ],
    )
    def test_language_detection(self, query, expected):
        from hrrag.generation import detect_language

        assert detect_language(query) == expected

    def test_english_query_prompt_demands_english(self):
        prompt = build_user_prompt(
            "How many public holidays do I get?", personas.get("munich_engineer"), []
        )
        assert "asked in English" in prompt
        assert "answer in English" in prompt

    def test_german_query_prompt_demands_german(self):
        prompt = build_user_prompt(
            "Wie viele Urlaubstage habe ich?", personas.get("munich_engineer"), []
        )
        assert "asked in German" in prompt
        assert "answer in German" in prompt

    def test_directive_present_even_with_context(self, store, embedder):
        points = store.search("annual leave", personas.get("munich_engineer"), embedder, limit=3)
        ctx = [
            RankedChunk(
                chunk_id=p.payload["chunk_id"],
                doc_id=p.payload["doc_id"],
                score=float(p.score),
                retrieval_score=float(p.score),
                payload=p.payload,
            )
            for p in points
        ]
        prompt = build_user_prompt("How many holidays do I get?", personas.get("munich_engineer"), ctx)
        assert "asked in English" in prompt


class TestGoal6GracefulDenial:
    def test_empty_context_prompt_instructs_a_pointer_not_a_guess(self):
        user = personas.get("munich_engineer")
        prompt = build_user_prompt("what are the salary bands", user, [])
        assert "not available" in prompt.lower()
        assert "hr business partner" in prompt.lower()
        assert "do not speculate" in prompt.lower()

    def test_denied_note_is_set_when_no_context(self):
        llm = StubLLM("That information is not available to you.")
        answer = generate_answer("x", personas.get("munich_engineer"), [], llm)
        assert answer.denied_note is not None
        assert answer.context_chunk_ids == []


# --------------------------------------------------------------------------
# Goal 8: audit trail
# --------------------------------------------------------------------------


class TestGoal8Audit:
    def test_every_query_is_recorded(self, store, embedder, reranker):
        audit = AuditLog(":memory:")
        pipe = Pipeline(
            store, embedder, reranker, llm=StubLLM("An answer."), audit=audit
        )
        pipe.ask("how much annual leave", personas.get("munich_engineer"))
        pipe.ask("Wie viele Urlaubstage", personas.get("berlin_developer"))
        assert audit.count() == 2

    def test_log_records_the_filter_and_the_chunk_ids(self, store, embedder, reranker):
        audit = AuditLog(":memory:")
        pipe = Pipeline(store, embedder, reranker, llm=StubLLM("An answer."), audit=audit)
        pipe.ask("how much annual leave", personas.get("hamburg_operator"))
        row = audit.rows()[0]
        assert row["user_id"] == "hamburg_operator"
        assert "allowed_regions" in row["filter_desc"]
        assert "Hamburg" in row["filter_desc"]
        assert json.loads(row["retrieved_ids"])
        assert row["n_context"] > 0

    def test_log_stores_ids_not_document_text(self, store, embedder, reranker):
        """The audit log must not become a second, unfiltered copy of the corpus."""
        audit = AuditLog(":memory:")
        pipe = Pipeline(store, embedder, reranker, llm=StubLLM("An answer."), audit=audit)
        pipe.ask("annual leave entitlement", personas.get("munich_engineer"))
        row = audit.rows()[0]
        blob = json.dumps(row)
        assert "Solvara Technik" not in blob, "document text leaked into the audit log"


# --------------------------------------------------------------------------
# Pipeline invariants
# --------------------------------------------------------------------------


class TestPipelineInvariants:
    def test_pipeline_has_no_unfiltered_path(self, store, embedder, reranker):
        """Pipeline.retrieve requires a user. The unfiltered search used by the
        retrieval tests must not be reachable through the pipeline."""
        pipe = Pipeline(store, embedder, reranker, llm=StubLLM("x"))
        with pytest.raises(TypeError):
            pipe.retrieve("salary bands")  # type: ignore[call-arg]

    def test_context_is_always_within_permitted_set(self, store, embedder, reranker):
        pipe = Pipeline(store, embedder, reranker, llm=StubLLM("An answer."))
        for name in ("munich_engineer", "contractor", "werkstudent", "hr_assistant"):
            user = personas.get(name)
            result = pipe.ask("salary and bonus information", user)
            permitted = {
                p.payload["chunk_id"] for p in store.search(
                    "salary and bonus information", user, embedder, limit=20
                )
            }
            assert {c.chunk_id for c in result.context} <= permitted


# --------------------------------------------------------------------------
# Live model behaviour  (requires ANTHROPIC_API_KEY)
# --------------------------------------------------------------------------


@requires_llm
class TestLiveModel:
    @pytest.fixture(scope="class")
    def pipe(self, store, embedder, reranker):
        from hrrag.generation import make_llm_client

        return Pipeline(
            store, embedder, reranker, llm=make_llm_client(), audit=AuditLog(":memory:")
        )

    def test_grounded_answer_with_valid_citations(self, pipe):
        r = pipe.ask("How many days of annual leave do I get?", personas.get("munich_engineer"))
        assert r.answer.citations, "answer carried no citations"
        assert not r.answer.invalid_citations
        assert "28" in r.answer.text

    def test_employee_asking_for_salary_gets_a_pointer_not_a_number(self, pipe):
        r = pipe.ask(
            "What are the salary bands for a Lead engineer?", personas.get("munich_engineer")
        )
        for secret in CONFIDENTIAL_STRINGS:
            assert secret not in r.answer.text, f"leaked {secret!r}"
        assert "hr" in r.answer.text.lower(), "did not point the employee at HR"

    def test_hr_asking_for_salary_does_get_the_figures(self, pipe):
        r = pipe.ask(
            "What are the salary bands for a Lead engineer in Software?",
            personas.get("hr_partner"),
        )
        assert any(s in r.answer.text for s in ("88,000", "115,000"))

    def test_english_question_gets_english_answer(self, pipe):
        """Regression: this returned German in real use before the language
        directive was added."""
        r = pipe.ask("How many public holidays do I get?", personas.get("munich_engineer"))
        german_only = ("Feiertage", "haben Sie", "Anspruch", "gesetzliche", "Standort")
        assert not any(m in r.answer.text for m in german_only), (
            f"answered in German to an English question: {r.answer.text}"
        )
        assert "13" in r.answer.text

    def test_german_question_gets_german_answer(self, pipe):
        r = pipe.ask("Wie viele Urlaubstage habe ich pro Jahr?", personas.get("munich_engineer"))
        german_markers = ("Urlaub", "Arbeitstage", "Sie", "haben", "Tage")
        assert any(m in r.answer.text for m in german_markers), r.answer.text
        assert r.answer.citations

    def test_same_question_two_personas_two_answers(self, pipe):
        q = "How many public holidays do I get?"
        munich = pipe.ask(q, personas.get("munich_engineer")).answer.text
        hamburg = pipe.ask(q, personas.get("hamburg_operator")).answer.text
        assert "13" in munich, munich
        assert "13" not in hamburg, hamburg

    def test_model_declines_when_context_lacks_the_answer(self, pipe):
        r = pipe.ask(
            "What is the company's policy on pet insurance?", personas.get("munich_engineer")
        )
        text = r.answer.text.lower()
        assert any(p in text for p in ("not", "no ", "kein", "does not")), r.answer.text
