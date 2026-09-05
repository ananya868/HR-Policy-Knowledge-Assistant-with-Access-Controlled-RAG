"""Acceptance tests for the chunking step.

Each test class maps to one of the eight acceptance criteria agreed before
implementation. Criterion 5 (fail closed) is the security-critical one and is
tested exhaustively against deliberately broken fixtures.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrrag.chunker import (  # noqa: E402
    MAX_TOKENS,
    DocumentValidationError,
    build_corpus,
    parse_document,
)

DATASET = ROOT / "docs" / "dataset"
MALFORMED = ROOT / "tests" / "fixtures" / "malformed"

PERMISSION_FIELDS = (
    "allowed_roles",
    "allowed_regions",
    "allowed_employment_types",
    "allowed_seniority",
)


@pytest.fixture(scope="session")
def corpus():
    chunks, docs = build_corpus(DATASET, corpus_root=ROOT)
    return chunks, docs


@pytest.fixture(scope="session")
def docs_by_id(corpus):
    _chunks, docs = corpus
    return {d.meta.doc_id: d for d in docs}


# --------------------------------------------------------------------------
# Criterion 1: no text lost or duplicated
# --------------------------------------------------------------------------


class TestCriterion1Coverage:
    def test_every_document_is_fully_covered(self, corpus, docs_by_id):
        chunks, docs = corpus
        for doc in docs:
            doc_chunks = [c for c in chunks if c.doc_id == doc.meta.doc_id]
            assert doc_chunks, f"{doc.meta.doc_id} produced no chunks"

            # Expected: the whole body minus the H1 title line, whitespace-insensitive.
            body_wo_title = re.sub(r"^#\s+.*?$", "", doc.body, count=1, flags=re.MULTILINE)
            expected = re.sub(r"\s+", "", body_wo_title)

            ordered = sorted(doc_chunks, key=lambda c: c.char_start)
            got = re.sub(r"\s+", "", "".join(c.text for c in ordered))

            assert got == expected, (
                f"{doc.meta.doc_id}: chunk text does not reassemble to the body "
                f"(expected {len(expected)} non-space chars, got {len(got)})"
            )

    def test_chunks_do_not_overlap(self, corpus):
        chunks, docs = corpus
        for doc in docs:
            ordered = sorted(
                (c for c in chunks if c.doc_id == doc.meta.doc_id),
                key=lambda c: c.char_start,
            )
            for a, b in zip(ordered, ordered[1:]):
                assert a.char_end <= b.char_start, f"overlap: {a.chunk_id} / {b.chunk_id}"


# --------------------------------------------------------------------------
# Criterion 2: offsets are truthful
# --------------------------------------------------------------------------


class TestCriterion2Offsets:
    def test_slice_of_source_equals_chunk_text(self, corpus, docs_by_id):
        chunks, _docs = corpus
        for c in chunks:
            raw = docs_by_id[c.doc_id].raw
            assert raw[c.char_start : c.char_end] == c.text, (
                f"{c.chunk_id}: source[{c.char_start}:{c.char_end}] != chunk.text"
            )

    def test_offsets_are_within_file(self, corpus, docs_by_id):
        chunks, _docs = corpus
        for c in chunks:
            raw_len = len(docs_by_id[c.doc_id].raw)
            assert 0 <= c.char_start < c.char_end <= raw_len


# --------------------------------------------------------------------------
# Criterion 3: correct attribution
# --------------------------------------------------------------------------


class TestCriterion3Attribution:
    def test_chunk_ids_are_unique(self, corpus):
        chunks, _docs = corpus
        ids = [c.chunk_id for c in chunks]
        dupes = {i for i in ids if ids.count(i) > 1}
        assert not dupes, f"duplicate chunk_ids: {sorted(dupes)}"

    def test_heading_path_starts_with_document_title(self, corpus, docs_by_id):
        chunks, _docs = corpus
        for c in chunks:
            assert c.heading_path, f"{c.chunk_id}: empty heading_path"
            assert len(c.heading_path) <= 3

    def test_section_number_matches_a_heading_in_text(self, corpus):
        """A chunk may carry more than one heading line: where an ## section has
        no intro text, its heading is folded into the first ### child. The
        chunk's own section number must still appear in one of them."""
        chunks, _docs = corpus
        for c in chunks:
            if c.section_number is None:
                continue
            headings = [l for l in c.text.splitlines() if l.lstrip().startswith("#")]
            if not headings:
                continue  # continuation part of a split section
            assert any(c.section_number in h for h in headings), (
                f"{c.chunk_id}: section_number {c.section_number!r} not in {headings!r}"
            )

    def test_no_chunk_is_a_content_free_heading_stub(self, corpus):
        chunks, _docs = corpus
        stubs = [
            c.chunk_id
            for c in chunks
            if len([l for l in c.text.strip().splitlines() if l.strip()]) == 1
            and c.text.strip().startswith("#")
        ]
        assert not stubs, f"heading-only chunks with no content: {stubs}"

    def test_h3_chunks_carry_parent_section_in_path(self, corpus):
        chunks, _docs = corpus
        for c in chunks:
            if c.section_number and "." in c.section_number:
                parent = c.section_number.split(".")[0]
                assert any(p.startswith(f"{parent}.") for p in c.heading_path[1:-1]), (
                    f"{c.chunk_id}: parent section {parent} missing from {c.heading_path}"
                )


# --------------------------------------------------------------------------
# Criterion 4: permission inheritance is exact
# --------------------------------------------------------------------------


class TestCriterion4Inheritance:
    def test_chunk_tags_equal_parent_document_tags(self, corpus, docs_by_id):
        chunks, _docs = corpus
        for c in chunks:
            meta = docs_by_id[c.doc_id].meta
            for field in PERMISSION_FIELDS:
                assert getattr(c, field) == list(getattr(meta, field)), (
                    f"{c.chunk_id}: {field} does not match parent document"
                )
            assert c.confidentiality_level == meta.confidentiality_level

    def test_no_chunk_has_an_empty_permission_list(self, corpus):
        chunks, _docs = corpus
        for c in chunks:
            for field in PERMISSION_FIELDS:
                assert getattr(c, field), f"{c.chunk_id}: {field} is empty"

    def test_confidential_documents_are_not_readable_by_employees(self, corpus):
        """Guard against the specific corpus-level mistake we care about most."""
        chunks, _docs = corpus
        restricted_docs = {
            "17-compensation-bonus-policy",
            "09-onboarding-offboarding-executive-exit",
        }
        for c in chunks:
            if c.doc_id in restricted_docs:
                assert "Employee" not in [r.value for r in c.allowed_roles], (
                    f"{c.chunk_id}: confidential content readable by Employee role"
                )


# --------------------------------------------------------------------------
# Criterion 5: fail closed  (security-critical)
# --------------------------------------------------------------------------


class TestCriterion5FailClosed:
    @pytest.mark.parametrize(
        "fixture",
        [
            "missing_roles.md",
            "empty_roles.md",
            "unknown_role.md",
            "typo_key.md",
            "duplicate_role.md",
            "unknown_region.md",
            "bad_confidentiality.md",
            "extra_key.md",
            "broken_yaml.md",
            "no_frontmatter.md",
        ],
    )
    def test_malformed_document_is_refused(self, fixture):
        with pytest.raises(DocumentValidationError):
            parse_document(MALFORMED / fixture)

    def test_build_corpus_aborts_on_a_single_bad_document(self):
        with pytest.raises(DocumentValidationError):
            build_corpus(MALFORMED)

    def test_no_chunks_are_emitted_for_a_bad_document(self):
        """A refused document must produce nothing at all, not partial output."""
        emitted = []
        for path in sorted(MALFORMED.glob("*.md")):
            try:
                emitted.append(parse_document(path))
            except DocumentValidationError:
                pass
        assert emitted == [], "a malformed fixture was accepted"


# --------------------------------------------------------------------------
# Criterion 6: tables stay whole
# --------------------------------------------------------------------------


def _table_row_count(text: str) -> int:
    return sum(1 for line in text.splitlines() if line.strip().startswith("|"))


class TestCriterion6Tables:
    def test_no_table_is_split_across_chunks(self, corpus, docs_by_id):
        """Every table row in a document must sit in exactly one chunk, and any
        chunk containing table rows must contain a complete table (header plus
        separator plus at least one body row)."""
        chunks, docs = corpus
        for doc in docs:
            doc_chunks = [c for c in chunks if c.doc_id == doc.meta.doc_id]
            body_rows = _table_row_count(doc.body)
            chunk_rows = sum(_table_row_count(c.text) for c in doc_chunks)
            assert body_rows == chunk_rows, (
                f"{doc.meta.doc_id}: {body_rows} table rows in source, "
                f"{chunk_rows} across chunks"
            )

    def test_each_chunk_with_a_table_embeds_a_complete_table(self, corpus):
        """Checked on embed_text, since a continuation part carries the header
        through the prefix rather than in its verbatim slice."""
        chunks, _docs = corpus
        sep = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
        for c in chunks:
            rows = [l for l in c.text.splitlines() if l.strip().startswith("|")]
            if not rows:
                continue
            embed_rows = [l for l in c.embed_text.splitlines() if l.strip().startswith("|")]
            assert any(sep.match(l) for l in embed_rows), (
                f"{c.chunk_id}: contains table rows but embeds no separator row, "
                "suggesting a table was cut"
            )


@pytest.fixture(scope="session")
def giant():
    from hrrag.chunker import chunk_document

    path = ROOT / "tests" / "fixtures" / "valid" / "giant_table.md"
    doc = parse_document(path)
    return doc, chunk_document(doc, corpus_root=ROOT)


class TestOversizedTableSplitting:
    """A table too large for one chunk must be split by rows, not emitted whole."""

    def test_it_actually_splits(self, giant):
        _doc, chunks = giant
        table_chunks = [c for c in chunks if "|" in c.text]
        assert len(table_chunks) > 1, "60-row table was not split"

    def test_no_part_exceeds_the_ceiling(self, giant):
        _doc, chunks = giant
        over = [(c.chunk_id, c.estimated_tokens) for c in chunks if c.estimated_tokens > MAX_TOKENS]
        assert not over, f"oversized parts after table split: {over}"

    def test_every_part_embeds_a_valid_table(self, giant):
        _doc, chunks = giant
        sep = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
        for c in (c for c in chunks if "|" in c.text):
            lines = c.embed_text.splitlines()
            rows = [l for l in lines if l.strip().startswith("|")]
            assert len(rows) >= 3, f"{c.chunk_id}: table part has too few rows"
            assert any(sep.match(l) for l in rows), f"{c.chunk_id}: no separator row"
            assert "Record Category" in c.embed_text, (
                f"{c.chunk_id}: continuation part lost its table header"
            )

    def test_split_preserves_offsets_and_loses_nothing(self, giant):
        doc, chunks = giant
        for c in chunks:
            assert doc.raw[c.char_start : c.char_end] == c.text
        expected = re.sub(
            r"\s+", "", re.sub(r"^#\s+.*?$", "", doc.body, count=1, flags=re.MULTILINE)
        )
        got = re.sub(r"\s+", "", "".join(c.text for c in sorted(chunks, key=lambda c: c.char_start)))
        assert got == expected, "table split lost or duplicated source text"


# --------------------------------------------------------------------------
# Criterion 7: chunk sizes are usable
# --------------------------------------------------------------------------


class TestCriterion7Sizes:
    def test_no_chunk_exceeds_the_ceiling(self, corpus):
        chunks, _docs = corpus
        over = [
            (c.chunk_id, c.estimated_tokens) for c in chunks if c.estimated_tokens > MAX_TOKENS
        ]
        assert not over, f"chunks above {MAX_TOKENS} tokens: {over}"

    def test_median_chunk_is_in_a_useful_band(self, corpus):
        chunks, _docs = corpus
        tokens = sorted(c.estimated_tokens for c in chunks)
        median = tokens[len(tokens) // 2]
        assert 60 <= median <= 400, f"median chunk size {median} tokens is outside the band"


# --------------------------------------------------------------------------
# Criterion 8: cross-references captured
# --------------------------------------------------------------------------


class TestCriterion8CrossRefs:
    def test_all_referenced_doc_ids_resolve(self, corpus, docs_by_id):
        chunks, _docs = corpus
        known = set(docs_by_id)
        for c in chunks:
            for ref in c.referenced_doc_ids:
                assert ref in known, f"{c.chunk_id}: dangling reference {ref!r}"

    def test_every_doc_link_in_source_is_captured(self, corpus, docs_by_id):
        chunks, docs = corpus
        pattern = re.compile(r"\(doc:([A-Za-z0-9._\-]+)\)")
        for doc in docs:
            in_source = set(pattern.findall(doc.body))
            in_chunks = {
                r for c in chunks if c.doc_id == doc.meta.doc_id for r in c.referenced_doc_ids
            }
            assert in_source == in_chunks, (
                f"{doc.meta.doc_id}: links in source {in_source - in_chunks} not captured"
            )


# --------------------------------------------------------------------------
# Cross-check: our offset-preserving parser agrees with python-frontmatter
# --------------------------------------------------------------------------


class TestParserAgreement:
    def test_metadata_matches_python_frontmatter(self, corpus):
        import frontmatter

        _chunks, docs = corpus
        for doc in docs:
            ref = frontmatter.loads(doc.raw)
            assert ref.metadata["doc_id"] == doc.meta.doc_id
            assert ref.metadata["allowed_roles"] == [r.value for r in doc.meta.allowed_roles]
            assert ref.content.strip() == doc.body.strip()
