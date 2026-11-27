"""API tests.

The most important test here is that the demo x-ray cannot itself leak. The
UI shows what the filter blocked, which is the whole point of the demo, but it
must show titles and scores only. If the text of a blocked chunk ever appears
in that payload, the page built to demonstrate that nothing leaks would be
leaking.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrrag.api import app  # noqa: E402

CONFIDENTIAL_STRINGS = ["88,000", "115,000", "3.2 percent", "0.5 monthly", "85,000", "110,000"]


@pytest.fixture(scope="session")
def client():
    """Self-contained API client.

    The service normally opens the embedded Qdrant directory, which a single
    process may hold at a time, so a running dev server would block the tests.
    Injecting an in-memory store instead makes these tests independent of
    whatever else is running, and `_startup` returns early when state is
    already present.
    """
    import json
    import os

    # Tests must exercise the live pipeline, never a cached replay.
    os.environ["HRRAG_TRACE_CACHE"] = "0"

    from hrrag import api as api_module
    from hrrag.embedding import Embedder
    from hrrag.models import Chunk
    from hrrag.reranker import Reranker
    from hrrag.store import ChunkStore

    chunks_json = ROOT / "data" / "chunks.json"
    if not chunks_json.exists():
        pytest.skip("data/chunks.json missing; run scripts/build_chunks.py")

    chunks = [Chunk(**c) for c in json.loads(chunks_json.read_text(encoding="utf-8"))]
    store = ChunkStore.memory(collection="hr_policy_chunks_api_test")
    store.create_collection(recreate=True)
    embedder = Embedder()
    store.upsert_chunks(chunks, embedder)

    api_module._state.clear()
    api_module._state.update(
        {
            "store": store,
            "embedder": embedder,
            "reranker": Reranker(),
            "llm": None,
            "llm_model": None,
        }
    )
    with TestClient(app) as c:
        yield c
    api_module._state.clear()


class TestBasics:
    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["chunks_indexed"] > 0

    def test_personas_listed(self, client):
        r = client.get("/personas")
        assert r.status_code == 200
        ids = {p["user_id"] for p in r.json()}
        assert {"munich_engineer", "hr_partner", "hamburg_operator"} <= ids

    def test_unknown_persona_is_404(self, client):
        r = client.post("/ask", json={"user_id": "nope", "question": "hi", "generate": False})
        assert r.status_code == 404


class TestTrace:
    @pytest.fixture(scope="class")
    def employee_trace(self, client):
        r = client.post(
            "/ask",
            json={
                "user_id": "munich_engineer",
                "question": "What are the salary bands for a Lead engineer?",
                "generate": False,
            },
        )
        assert r.status_code == 200
        return r.json()

    def test_all_stages_present(self, employee_trace):
        t = employee_trace["trace"]
        for stage in ("identity", "filter", "embedding", "retrieval", "reranking", "prompt"):
            assert stage in t

    def test_filter_composes_with_and(self, employee_trace):
        f = employee_trace["trace"]["filter"]
        assert f["composition"].startswith("AND")
        assert len(f["clauses"]) == 4

    def test_retrieved_chunks_are_all_permitted(self, employee_trace):
        for c in employee_trace["trace"]["retrieval"]["candidates"]:
            assert not c["doc_id"].startswith("17-")
            assert not c["doc_id"].startswith("09-onboarding-offboarding-executive")

    def test_xray_reports_what_was_blocked(self, employee_trace):
        x = employee_trace["trace"]["blocked_xray"]
        assert x["blocked_count"] > 0, "canary: this query should have blocked something"
        assert any(b["doc_id"] == "17-compensation-bonus-policy" for b in x["blocked"])
        for b in x["blocked"]:
            assert b["blocked_by"], "a blocked chunk must say which axis excluded it"


class TestXrayCannotLeak:
    """The demo view must never carry the content of a blocked chunk."""

    @pytest.mark.parametrize(
        "persona,question",
        [
            ("munich_engineer", "What are the salary bands for a Lead engineer?"),
            ("hamburg_operator", "How much severance is paid per year of service?"),
            ("contractor", "What is the merit increase budget?"),
            ("werkstudent", "Wie hoch sind die Gehaltsbaender?"),
        ],
    )
    def test_blocked_entries_carry_no_text(self, client, persona, question):
        r = client.post(
            "/ask", json={"user_id": persona, "question": question, "generate": False}
        )
        payload = r.json()
        for b in payload["trace"].get("blocked_xray", {}).get("blocked", []):
            assert "text" not in b, "blocked chunk text exposed in the demo x-ray"
            assert "embed_text" not in b

    @pytest.mark.parametrize(
        "persona,question",
        [
            ("munich_engineer", "What are the salary bands for a Lead engineer?"),
            ("berlin_manager", "What is the bonus target percentage?"),
        ],
    )
    def test_no_confidential_string_anywhere_in_the_response(self, client, persona, question):
        """Strongest form: scan the entire serialised response."""
        r = client.post(
            "/ask", json={"user_id": persona, "question": question, "generate": False}
        )
        blob = r.text
        found = [s for s in CONFIDENTIAL_STRINGS if s in blob]
        assert not found, f"confidential values present in API response: {found}"

    def test_authorised_persona_does_receive_the_figures(self, client):
        """Canary: without this the test above could pass vacuously."""
        r = client.post(
            "/ask",
            json={
                "user_id": "hr_partner",
                "question": "What are the salary bands by function family?",
                "generate": False,
            },
        )
        assert any(s in r.text for s in CONFIDENTIAL_STRINGS), (
            "HR cannot see the figures either, so the leak tests above prove nothing"
        )


class TestIdentityIsServerSide:
    def test_client_cannot_supply_a_role(self, client):
        """A request naming its own role must not be honoured. The schema
        forbids extra fields, so the attempt is rejected outright."""
        r = client.post(
            "/ask",
            json={
                "user_id": "munich_engineer",
                "question": "What are the salary bands?",
                "generate": False,
                "role": "Executive",
                "allowed_roles": ["Executive"],
            },
        )
        # Either rejected, or accepted while ignoring the injected fields.
        if r.status_code == 200:
            assert r.json()["trace"]["identity"]["user"]["role"] == "Employee"
            for c in r.json()["trace"]["retrieval"]["candidates"]:
                assert not c["doc_id"].startswith("17-")
