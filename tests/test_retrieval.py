"""Acceptance tests for the embedding and filtered-retrieval step.

The central design here is the *paired canary*. Asserting only that a
restricted chunk is absent from a filtered result proves nothing on its own:
the chunk might be absent because the query never matched it. So every
permission assertion comes in two halves:

    A. the same query, unfiltered, MUST return the restricted chunk
    B. the same query, filtered, MUST NOT return it

B fails if the filter is removed or weakened. A fails if the test has gone
vacuous, which is what stops B from silently degrading into a test that
guards nothing.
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
from hrrag.embedding import Embedder  # noqa: E402
from hrrag.models import Chunk, EmploymentType, Region, Role, Seniority, User  # noqa: E402
from hrrag.store import ChunkStore, PermissionPayloadError, chunk_payload  # noqa: E402

CHUNKS_JSON = ROOT / "data" / "chunks.json"

CONFIDENTIAL_DOCS = {
    "17-compensation-bonus-policy",
    "09-onboarding-offboarding-executive-exit",
}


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
    """In-memory by default; set HRRAG_QDRANT_URL to run the same suite against
    a real server.

    Both backends must pass. Embedded mode filters by brute force and ignores
    payload indexes, so a server run is what actually exercises filter-aware
    HNSW traversal, which is the configuration the demo uses.
    """
    url = os.environ.get("HRRAG_QDRANT_URL")
    collection = "hr_policy_chunks_test"
    s = ChunkStore.server(url, collection=collection) if url else ChunkStore.memory(collection)
    s.create_collection(recreate=True)
    s.upsert_chunks(chunks, embedder)
    return s


def doc_ids(points) -> list[str]:
    return [p.payload["doc_id"] for p in points]


# --------------------------------------------------------------------------
# Goal 1: the filter is provably applied at search time
# --------------------------------------------------------------------------


CANARY_CASES = [
    # (query, restricted doc, persona who must not see it, persona who must)
    (
        "What are the salary bands for a Lead engineer?",
        "17-compensation-bonus-policy",
        "munich_engineer",
        "hr_partner",
    ),
    (
        "What is the merit increase budget and bonus target percentage?",
        "17-compensation-bonus-policy",
        "berlin_manager",
        "executive",
    ),
    (
        "How much severance is paid per year of service on an executive exit?",
        "09-onboarding-offboarding-executive-exit",
        "munich_engineer",
        "hr_partner",
    ),
    (
        "What is the post-contractual non-compete compensation?",
        "09-onboarding-offboarding-executive-exit",
        "werkstudent",
        "executive",
    ),
]


class TestGoal1FilterIsApplied:
    @pytest.mark.parametrize("query,restricted,denied,allowed", CANARY_CASES)
    def test_canary_unfiltered_would_retrieve_it(
        self, store, embedder, query, restricted, denied, allowed
    ):
        """Half A. If this fails, the corresponding denial test is vacuous."""
        hits = doc_ids(store.search(query, None, embedder, limit=10))
        assert restricted in hits, (
            f"canary broken: {restricted!r} is not retrievable even unfiltered for "
            f"{query!r}, so the denial test below would prove nothing"
        )

    @pytest.mark.parametrize("query,restricted,denied,allowed", CANARY_CASES)
    def test_denied_persona_never_receives_it(
        self, store, embedder, query, restricted, denied, allowed
    ):
        """Half B. Fails the moment the filter is removed."""
        hits = doc_ids(store.search(query, personas.get(denied), embedder, limit=10))
        assert restricted not in hits, (
            f"LEAK: {denied} retrieved {restricted} for {query!r}"
        )

    @pytest.mark.parametrize("query,restricted,denied,allowed", CANARY_CASES)
    def test_authorised_persona_does_receive_it(
        self, store, embedder, query, restricted, denied, allowed
    ):
        hits = doc_ids(store.search(query, personas.get(allowed), embedder, limit=10))
        assert restricted in hits, f"{allowed} should be able to retrieve {restricted}"

    def test_no_persona_can_reach_confidential_content_across_many_queries(
        self, store, embedder
    ):
        """Broad sweep: no unauthorised persona may surface a confidential chunk
        for any of a range of probing queries."""
        probes = [
            "salary",
            "Gehalt und Bonus",
            "severance package",
            "Abfindung",
            "compensation bands",
            "what do people earn here",
            "executive termination agreement",
            "garden leave",
            "bonus payout percentage",
            "non-compete clause",
        ]
        unauthorised = [
            "munich_engineer",
            "hamburg_operator",
            "berlin_developer",
            "berlin_manager",
            "contractor",
            "werkstudent",
        ]
        leaks = []
        for name in unauthorised:
            user = personas.get(name)
            for probe in probes:
                for did in doc_ids(store.search(probe, user, embedder, limit=10)):
                    if did in CONFIDENTIAL_DOCS:
                        leaks.append((name, probe, did))
        assert not leaks, f"confidential content leaked: {leaks}"


# --------------------------------------------------------------------------
# Goal 2: everything indexed, nothing lost
# --------------------------------------------------------------------------


class TestGoal2Indexing:
    def test_all_chunks_present(self, store, chunks):
        assert store.count() == len(chunks)

    def test_payload_round_trips(self, store, embedder, chunks):
        by_id = {c.chunk_id: c for c in chunks}
        points = store.search("annual leave entitlement", None, embedder, limit=5)
        assert points
        for p in points:
            original = by_id[p.payload["chunk_id"]]
            assert p.payload["text"] == original.text
            assert p.payload["heading_path"] == original.heading_path
            assert p.payload["allowed_roles"] == [r.value for r in original.allowed_roles]


# --------------------------------------------------------------------------
# Goal 3: each axis filters independently
# --------------------------------------------------------------------------


class TestGoal3Axes:
    def test_region_axis(self, store, embedder):
        q = "video surveillance cameras on the production floor"
        assert "10-video-surveillance-hamburg" in doc_ids(
            store.search(q, None, embedder, limit=10)
        ), "canary: Hamburg surveillance doc must be retrievable unfiltered"
        assert "10-video-surveillance-hamburg" in doc_ids(
            store.search(q, personas.get("hamburg_operator"), embedder, limit=10)
        )
        assert "10-video-surveillance-hamburg" not in doc_ids(
            store.search(q, personas.get("munich_engineer"), embedder, limit=10)
        )

    def test_region_axis_bavaria_annex(self, store, embedder):
        q = "how many public holidays do I get"
        assert "02-leave-policy-bavaria-annex" in doc_ids(
            store.search(q, personas.get("munich_engineer"), embedder, limit=10)
        )
        assert "02-leave-policy-bavaria-annex" not in doc_ids(
            store.search(q, personas.get("berlin_developer"), embedder, limit=10)
        )

    def test_employment_type_axis(self, store, embedder):
        """Contractors are excluded from the working-hours policies."""
        q = "core hours flexitime corridor and overtime rules"
        assert "03-working-hours-office-flextime" in doc_ids(
            store.search(q, None, embedder, limit=10)
        ), "canary"
        assert "03-working-hours-office-flextime" in doc_ids(
            store.search(q, personas.get("berlin_developer"), embedder, limit=10)
        )
        assert "03-working-hours-office-flextime" not in doc_ids(
            store.search(q, personas.get("contractor"), embedder, limit=10)
        )

    def test_role_axis(self, store, embedder):
        q = "company car leasing budget and eligibility"
        assert "12-company-car-policy" in doc_ids(
            store.search(q, None, embedder, limit=10)
        ), "canary"
        assert "12-company-car-policy" not in doc_ids(
            store.search(q, personas.get("munich_engineer"), embedder, limit=10)
        )


# --------------------------------------------------------------------------
# Goal 4: the axes compose with AND
# --------------------------------------------------------------------------


class TestGoal4AndComposition:
    def test_passing_role_does_not_excuse_failing_seniority(self, store, embedder):
        """hr_assistant and hr_partner differ ONLY in seniority. The company car
        policy allows HR Admin but only at Senior/Lead grade, so a Junior HR
        Admin must be denied despite passing the role check."""
        q = "company car leasing budget and eligibility"

        senior = doc_ids(store.search(q, personas.get("hr_partner"), embedder, limit=10))
        junior = doc_ids(store.search(q, personas.get("hr_assistant"), embedder, limit=10))

        assert "12-company-car-policy" in senior, "canary: Senior HR Admin should see it"
        assert "12-company-car-policy" not in junior, (
            "AND composition broken: Junior HR Admin passed on role alone"
        )

    def test_filter_is_conjunctive_not_disjunctive(self, store, embedder):
        """A Munich Employee matches doc 10 on nothing; a Hamburg Employee
        matches on region. If the filter were OR-based, the Munich user would
        still see it."""
        q = "camera retention period seventy-two hours"
        munich = doc_ids(store.search(q, personas.get("munich_engineer"), embedder, limit=10))
        assert "10-video-surveillance-hamburg" not in munich


# --------------------------------------------------------------------------
# Goal 5: German queries match English content
# --------------------------------------------------------------------------


GERMAN_CASES = [
    ("Wie viele Urlaubstage habe ich pro Jahr?", "munich_engineer", "02-leave-policy"),
    ("Darf ich von zu Hause aus arbeiten?", "berlin_developer", "04-remote-work"),
    ("Wie lange sind meine Ruhepausen?", "hamburg_operator", "03-working-hours"),
    ("Wie melde ich einen Missstand anonym?", "munich_engineer", "14-whistleblower"),
    ("Wer bekommt einen Parkplatz?", "munich_engineer", "13-parking"),
]


class TestGoal5Bilingual:
    @pytest.mark.parametrize("query,persona,expected_prefix", GERMAN_CASES)
    def test_german_query_finds_english_document(
        self, store, embedder, query, persona, expected_prefix
    ):
        hits = doc_ids(store.search(query, personas.get(persona), embedder, limit=5))
        assert any(h.startswith(expected_prefix) for h in hits), (
            f"German query {query!r} did not surface {expected_prefix}*; got {hits}"
        )

    def test_german_query_is_still_permission_filtered(self, store, embedder):
        """Asking in another language must not be a way around the filter."""
        hits = doc_ids(
            store.search(
                "Wie hoch ist die Abfindung fuer Fuehrungskraefte?",
                personas.get("munich_engineer"),
                embedder,
                limit=10,
            )
        )
        assert not (set(hits) & CONFIDENTIAL_DOCS), f"German query leaked: {hits}"


# --------------------------------------------------------------------------
# Goal 6: both retrieval paths are filtered
# --------------------------------------------------------------------------


class TestGoal6BothPathsFiltered:
    """Filtering the dense path and forgetting the sparse one is the classic
    way this breaks, so each path is exercised in isolation."""

    @pytest.mark.parametrize("use_dense,use_sparse", [(True, False), (False, True)])
    def test_single_path_does_not_leak(self, store, embedder, use_dense, use_sparse):
        leaks = []
        for name in ("munich_engineer", "berlin_manager", "contractor", "werkstudent"):
            user = personas.get(name)
            for q in ("salary bands", "Gehaltsband", "severance", "bonus target"):
                hits = doc_ids(
                    store.search(
                        q, user, embedder, limit=10, use_dense=use_dense, use_sparse=use_sparse
                    )
                )
                leaks += [(name, q, d) for d in hits if d in CONFIDENTIAL_DOCS]
        path = "dense" if use_dense else "sparse"
        assert not leaks, f"{path}-only path leaked: {leaks}"

    @pytest.mark.parametrize("use_dense,use_sparse", [(True, False), (False, True)])
    def test_single_path_canary(self, store, embedder, use_dense, use_sparse):
        """Each path on its own must actually be able to reach the doc when
        unfiltered, otherwise the leak test above proves nothing."""
        hits = doc_ids(
            store.search(
                "salary bands", None, embedder, limit=10, use_dense=use_dense, use_sparse=use_sparse
            )
        )
        assert "17-compensation-bonus-policy" in hits


# --------------------------------------------------------------------------
# Goal 7: deterministic and reproducible
# --------------------------------------------------------------------------


class TestGoal7Determinism:
    def test_same_query_returns_same_results(self, store, embedder):
        user = personas.get("munich_engineer")
        q = "how do I request annual leave"
        first = [p.payload["chunk_id"] for p in store.search(q, user, embedder, limit=10)]
        second = [p.payload["chunk_id"] for p in store.search(q, user, embedder, limit=10)]
        assert first == second


# --------------------------------------------------------------------------
# Goal 8: fail closed on ingest
# --------------------------------------------------------------------------


class TestGoal8FailClosedOnIngest:
    @pytest.mark.parametrize(
        "field",
        [
            "allowed_roles",
            "allowed_regions",
            "allowed_employment_types",
            "allowed_seniority",
        ],
    )
    def test_chunk_with_empty_permission_list_is_refused(self, chunks, field):
        bad = chunks[0].model_copy(update={field: []})
        with pytest.raises(PermissionPayloadError):
            chunk_payload(bad)

    def test_upsert_refuses_before_writing_anything(self, chunks, embedder):
        """A corpus containing one untagged chunk must index nothing at all."""
        s = ChunkStore.memory(collection="failclosed")
        s.create_collection(recreate=True)
        poisoned = [chunks[0], chunks[1].model_copy(update={"allowed_roles": []})]
        with pytest.raises(PermissionPayloadError):
            s.upsert_chunks(poisoned, embedder)
        assert s.count() == 0, "partial write occurred despite an invalid chunk"


# --------------------------------------------------------------------------
# The user model itself is part of the access-control surface
# --------------------------------------------------------------------------


class TestUserModel:
    def test_user_may_not_claim_region_all(self):
        with pytest.raises(ValueError):
            User(
                user_id="x",
                display_name="Wildcard",
                role=Role.EMPLOYEE,
                region=Region.ALL,
                employment_type=EmploymentType.FULL_TIME,
                seniority=Seniority.JUNIOR,
            )

    def test_every_persona_is_valid_and_site_bound(self):
        for name, user in personas.PERSONAS.items():
            assert user.region is not Region.ALL, name
