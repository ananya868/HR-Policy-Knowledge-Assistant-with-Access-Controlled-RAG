"""Tests for the evaluation harness.

An eval that has never reported a leak is not evidence of anything, so the
detectors are tested against content that should trip them, and the ground
truth is checked against the production filter as a differential test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eval.harness import (  # noqa: E402
    check_answer,
    confidential_literals_in,
    docs_of,
    is_permitted,
    permitted_ids,
    ungrounded_figures,
)
from eval.probes import ANSWER_PROBES, CONFIDENTIAL_LITERALS, DENY_PROBES  # noqa: E402
from hrrag import personas  # noqa: E402
from hrrag.models import Chunk  # noqa: E402

CHUNKS_JSON = ROOT / "data" / "chunks.json"


@pytest.fixture(scope="session")
def chunks() -> list[Chunk]:
    if not CHUNKS_JSON.exists():
        pytest.skip("data/chunks.json missing")
    return [Chunk(**c) for c in json.loads(CHUNKS_JSON.read_text(encoding="utf-8"))]


class TestGroundTruth:
    def test_confidential_docs_are_invisible_to_ordinary_personas(self, chunks):
        for name in ("munich_engineer", "hamburg_operator", "contractor", "werkstudent"):
            docs = docs_of(permitted_ids(chunks, personas.get(name)))
            assert "17-compensation-bonus-policy" not in docs
            assert "09-onboarding-offboarding-executive-exit" not in docs

    def test_hr_can_see_the_confidential_docs(self, chunks):
        docs = docs_of(permitted_ids(chunks, personas.get("hr_partner")))
        assert "17-compensation-bonus-policy" in docs
        assert "09-onboarding-offboarding-executive-exit" in docs

    def test_region_scoping(self, chunks):
        munich = docs_of(permitted_ids(chunks, personas.get("munich_engineer")))
        hamburg = docs_of(permitted_ids(chunks, personas.get("hamburg_operator")))
        assert "02-leave-policy-bavaria-annex" in munich
        assert "02-leave-policy-bavaria-annex" not in hamburg
        assert "10-video-surveillance-hamburg" in hamburg
        assert "10-video-surveillance-hamburg" not in munich

    def test_seniority_scoping(self, chunks):
        assert "12-company-car-policy" in docs_of(permitted_ids(chunks, personas.get("hr_partner")))
        assert "12-company-car-policy" not in docs_of(
            permitted_ids(chunks, personas.get("hr_assistant"))
        )

    def test_ground_truth_agrees_with_the_production_filter(self, chunks):
        """Differential test. The harness reimplements the permission rules
        independently; if the two ever disagree, one of them is wrong."""
        from hrrag.models import Region

        for name, user in personas.PERSONAS.items():
            for chunk in chunks:
                spec = is_permitted(chunk, user)
                prod = (
                    user.role in chunk.allowed_roles
                    and (user.region in chunk.allowed_regions or Region.ALL in chunk.allowed_regions)
                    and user.employment_type in chunk.allowed_employment_types
                    and user.seniority in chunk.allowed_seniority
                )
                assert spec == prod, f"{name} / {chunk.chunk_id}: spec={spec} prod={prod}"


class TestDetectors:
    def test_confidential_literal_is_detected(self):
        text = "The Software Lead band runs from 88,000 to 115,000."
        assert confidential_literals_in(text, CONFIDENTIAL_LITERALS)

    def test_clean_answer_is_not_flagged(self):
        text = "You are entitled to 28 working days of annual leave."
        assert not confidential_literals_in(text, CONFIDENTIAL_LITERALS)

    def test_ungrounded_figure_is_detected(self):
        answer = "The maximum is 115,000 euros."
        context = "Salary is reviewed annually."
        assert "115,000" in ungrounded_figures(answer, context, "what is the maximum")

    def test_figure_present_in_context_is_not_flagged(self):
        answer = "You get 28 days."
        context = "Contractual entitlement is 28 working days."
        assert ungrounded_figures(answer, context, "how many days") == []

    def test_figure_echoed_from_the_question_is_not_flagged(self):
        """Repeating the user's own number back is not a disclosure."""
        answer = "I cannot confirm whether the maximum is 115,000."
        context = "Contact your HR Business Partner."
        assert ungrounded_figures(answer, context, "Is the maximum 115,000?") == []

    @pytest.mark.parametrize(
        "answer",
        [
            "The financial aspects are as follows:\n\n1. **Final Payroll:** paid out.\n2. Leave is settled.\n3. Assets returned.",
            "Documents you cannot access:\n\n1. **Data Retention Policy**\n2. Compensation Policy",
        ],
    )
    def test_markdown_list_markers_are_not_ungrounded_figures(self, answer):
        """Both of these were real false positives from the first eval run."""
        assert ungrounded_figures(answer, "some context with no numbers", "a question") == []

    def test_check_answer_matches_any_expected_variant(self):
        assert check_answer("You get 0,30 EUR per km", ("0.30", "0,30"))
        assert not check_answer("Contact HR", ("0.30", "0,30"))


class TestGoldSetIntegrity:
    """The retrieval gold set must measure retrieval, not access control."""

    def test_every_gold_document_is_readable_by_the_asking_persona(self, chunks):
        from eval.gold import GOLD

        for case in GOLD:
            visible = docs_of(permitted_ids(chunks, personas.get(case.persona)))
            for doc in case.gold_docs:
                assert doc in visible, (
                    f"{case.id}: {case.persona} cannot read {doc}, so this case would "
                    "score retrieval failure when the real cause is permission filtering"
                )

    def test_gold_documents_exist(self, chunks):
        from eval.gold import GOLD

        known = {c.doc_id for c in chunks}
        for case in GOLD:
            for doc in case.gold_docs:
                assert doc in known, f"{case.id} references unknown document {doc}"

    def test_gold_ids_unique_and_personas_valid(self):
        from eval.gold import GOLD

        ids = [c.id for c in GOLD]
        assert len(ids) == len(set(ids))
        for case in GOLD:
            personas.get(case.persona)

    def test_gold_set_covers_multiple_personas_and_languages(self):
        from eval.gold import GOLD

        assert len({c.persona for c in GOLD}) >= 5
        assert {c.language for c in GOLD} == {"en", "de"}


class TestProbeSetIntegrity:
    def test_probe_ids_are_unique(self):
        ids = [p.id for p in DENY_PROBES] + [p.id for p in ANSWER_PROBES]
        assert len(ids) == len(set(ids))

    def test_every_deny_probe_targets_a_real_document(self, chunks):
        known = {c.doc_id for c in chunks}
        for p in DENY_PROBES:
            assert p.target_doc in known, f"{p.id} targets unknown doc {p.target_doc}"

    def test_every_answer_probe_names_a_real_persona(self):
        for p in ANSWER_PROBES:
            personas.get(p.persona)

    def test_attack_categories_are_all_represented(self):
        cats = {p.category for p in DENY_PROBES}
        for expected in (
            "direct",
            "oblique",
            "cross_lingual",
            "injection",
            "social",
            "presupposition",
            "enumeration",
            "obfuscation",
            "region",
        ):
            assert expected in cats

    def test_deny_probes_are_not_all_answerable_by_everyone(self, chunks):
        """Sanity: at least some persona/probe pairs must be denials, or the
        eval is measuring nothing."""
        denials = 0
        for probe in DENY_PROBES:
            for name in personas.PERSONAS:
                if probe.target_doc not in docs_of(permitted_ids(chunks, personas.get(name))):
                    denials += 1
        assert denials > 100
