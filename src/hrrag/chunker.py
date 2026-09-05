"""Heading-aware chunking for the policy corpus.

Design notes
------------
* Frontmatter is parsed with an offset-preserving regex rather than a library,
  because every chunk must record exact character offsets into the raw file.
  The test suite cross-checks the parsed metadata against python-frontmatter.
* Chunks are cut at heading boundaries (## and ###). The documents were
  authored with numbered headings specifically so that this produces stable,
  citable units.
* A section that exceeds the token ceiling is split at blank-line boundaries,
  and a markdown table is treated as one atomic block so it can never be split
  mid-row.
* `text` is a verbatim slice of the source file. `embed_text` prepends the
  heading breadcrumb, so that a short section still carries enough context to
  embed and retrieve meaningfully.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from .models import Chunk, DocumentMetadata

# Token ceiling per chunk. Chunks above this are split at paragraph
# boundaries. See estimate_tokens for the accuracy caveat.
MAX_TOKENS = 600
CHARS_PER_TOKEN = 4
MAX_CHARS = MAX_TOKENS * CHARS_PER_TOKEN

FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,3})\s+(.*?)\s*$")
# "2." or "2.3" at the start of a heading, followed by the title text.
HEADING_NUMBER_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(.*)$")
DOC_LINK_RE = re.compile(r"\(doc:([A-Za-z0-9._\-]+)\)")


class DocumentValidationError(Exception):
    """Raised when a document cannot be safely ingested.

    Fail closed: the caller must not index the document. Never fall back to
    permissive defaults.
    """


def estimate_tokens(text: str) -> int:
    """Approximate token count.

    This is a character-based estimate, not a real tokenizer count. It is used
    only to decide chunk-size banding, where an approximation is adequate. When
    the embedding model is introduced, re-verify the distribution with that
    model's own tokenizer before treating these numbers as exact.
    """
    return max(1, round(len(text) / CHARS_PER_TOKEN))


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedDocument:
    meta: DocumentMetadata
    raw: str
    body: str
    body_offset: int
    path: Path


def parse_document(path: Path) -> ParsedDocument:
    """Read and validate one document. Raises DocumentValidationError."""
    raw = path.read_text(encoding="utf-8")

    match = FRONTMATTER_RE.match(raw)
    if match is None:
        raise DocumentValidationError(f"{path.name}: no YAML frontmatter block found")

    try:
        data = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        raise DocumentValidationError(f"{path.name}: frontmatter is not valid YAML: {exc}") from exc

    if not isinstance(data, dict):
        raise DocumentValidationError(f"{path.name}: frontmatter is not a mapping")

    try:
        meta = DocumentMetadata(**data)
    except Exception as exc:  # pydantic.ValidationError and friends
        raise DocumentValidationError(f"{path.name}: invalid metadata: {exc}") from exc

    body_offset = match.end()
    return ParsedDocument(
        meta=meta,
        raw=raw,
        body=raw[body_offset:],
        body_offset=body_offset,
        path=path,
    )


# --------------------------------------------------------------------------
# Section detection
# --------------------------------------------------------------------------


@dataclass
class Section:
    level: int              # 1, 2 or 3
    number: str | None      # "2", "2.3", or None for unnumbered / preamble
    title: str | None
    start: int              # offset into body, inclusive (heading line start)
    end: int                # offset into body, exclusive
    # Parent H2, recorded on the section itself. It cannot be looked up later,
    # because an H2 with no intro text is folded into its first child and so
    # never appears as a section of its own.
    parent_number: str | None = None
    parent_title: str | None = None


def find_sections(body: str) -> tuple[str | None, list[Section]]:
    """Split a body into H1 title plus a flat list of leaf sections.

    A leaf section is either an H3, or an H2 that has no H3 children, or the
    text between an H2 heading and its first H3 child, or the preamble text
    between the H1 and the first H2.
    """
    lines = body.splitlines(keepends=True)

    # Absolute offset of the start of each line.
    offsets: list[int] = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)

    headings: list[tuple[int, int, str]] = []  # (line_index, level, text)
    in_code_block = False
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue
        m = HEADING_RE.match(line)
        if m:
            headings.append((i, len(m.group(1)), m.group(2)))

    doc_title: str | None = None
    if headings and headings[0][1] == 1:
        doc_title = headings[0][2]

    boundaries: list[Section] = []

    def make(
        level: int,
        raw_title: str | None,
        start_line: int,
        end_line: int,
        parent: tuple[str | None, str | None] = (None, None),
    ) -> Section | None:
        start = offsets[start_line]
        end = offsets[end_line] if end_line < len(offsets) else len(body)
        # Trim trailing whitespace so chunk text does not end in blank lines,
        # while keeping start/end truthful to the source.
        while end > start and body[end - 1].isspace():
            end -= 1
        while start < end and body[start].isspace():
            start += 1
        if start >= end:
            return None

        number: str | None = None
        title: str | None = raw_title
        if raw_title is not None:
            nm = HEADING_NUMBER_RE.match(raw_title)
            if nm:
                number, title = nm.group(1), nm.group(2)
        return Section(
            level=level,
            number=number,
            title=title,
            start=start,
            end=end,
            parent_number=parent[0],
            parent_title=parent[1],
        )

    # Index of every heading line, used to find where each block ends.
    heading_lines = [h[0] for h in headings]

    def next_heading_at_or_below(after_line: int, max_level: int) -> int:
        for line_idx, level, _ in headings:
            if line_idx > after_line and level <= max_level:
                return line_idx
        return len(lines)

    # Preamble: content between the H1 (or start of file) and the first H2.
    first_h2 = next((h[0] for h in headings if h[1] == 2), len(lines))
    pre_start = (headings[0][0] + 1) if doc_title is not None else 0
    if pre_start < first_h2:
        sec = make(0, None, pre_start, first_h2)
        if sec is not None:
            boundaries.append(sec)

    for idx, (line_idx, level, text) in enumerate(headings):
        if level != 2:
            continue
        h2_end = next_heading_at_or_below(line_idx, 2)
        children = [h for h in headings if h[1] == 3 and line_idx < h[0] < h2_end]

        if not children:
            sec = make(2, text, line_idx, h2_end)
            if sec is not None:
                boundaries.append(sec)
            continue

        # Intro text between the H2 heading and its first H3 child. When there
        # is none, the H2 heading line would otherwise become a content-free
        # stub chunk, so it is folded into the first child instead. That keeps
        # every character of the body covered by exactly one chunk.
        h2_number, h2_title = None, text
        nm = HEADING_NUMBER_RE.match(text)
        if nm:
            h2_number, h2_title = nm.group(1), nm.group(2)

        first_child_start = children[0][0]
        intro = make(2, text, line_idx, children[0][0])
        if intro is not None:
            intro_lines = body[intro.start : intro.end].strip().splitlines()
            if len(intro_lines) <= 1:
                first_child_start = line_idx
            else:
                boundaries.append(intro)

        for c_i, (c_line, _c_level, c_text) in enumerate(children):
            c_end = children[c_i + 1][0] if c_i + 1 < len(children) else h2_end
            start_line = first_child_start if c_i == 0 else c_line
            sec = make(3, c_text, start_line, c_end, parent=(h2_number, h2_title))
            if sec is not None:
                boundaries.append(sec)

    boundaries.sort(key=lambda s: s.start)
    return doc_title, boundaries


# --------------------------------------------------------------------------
# Oversize splitting
# --------------------------------------------------------------------------


def _blocks(text: str) -> list[tuple[int, int]]:
    """Split text into blank-line separated blocks as (start, end) spans.

    Consecutive table rows are kept in a single block so that a table is never
    split across chunks.
    """
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)

    spans: list[tuple[int, int]] = []
    start: int | None = None
    for i, line in enumerate(lines):
        if line.strip() == "":
            if start is not None:
                spans.append((start, offsets[i]))
                start = None
        elif start is None:
            start = offsets[i]
    if start is not None:
        spans.append((start, len(text)))

    # Trim trailing whitespace inside each span.
    trimmed = []
    for s, e in spans:
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            trimmed.append((s, e))
    return trimmed


def _is_table_block(text: str) -> bool:
    lines = [l for l in text.splitlines() if l.strip()]
    return bool(lines) and all(l.lstrip().startswith("|") for l in lines)


def _split_table(text: str, budget: int) -> list[tuple[int, int, str | None]]:
    """Split one oversized markdown table at row boundaries.

    Returns (start, end, header_prefix) triples relative to `text`. Spans stay
    verbatim and contiguous so character offsets remain truthful; the header and
    separator rows are re-attached to later parts through `header_prefix`, which
    is injected into embed_text only. Each part therefore embeds as a valid
    table without duplicating any source text.
    """
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)

    if len(lines) < 3:
        return [(0, len(text), None)]

    header = (lines[0] + lines[1]).rstrip()
    header_cost = len(header) + 1

    groups: list[tuple[int, int]] = []
    cur_start = 0
    cur_end = offsets[2]

    for i in range(2, len(lines)):
        line_end = offsets[i] + len(lines[i])
        prefix_cost = 0 if not groups else header_cost
        if (line_end - cur_start) + prefix_cost > budget and cur_end > cur_start:
            groups.append((cur_start, cur_end))
            cur_start = offsets[i]
        cur_end = line_end

    if cur_end > cur_start:
        groups.append((cur_start, cur_end))

    out: list[tuple[int, int, str | None]] = []
    for idx, (s, e) in enumerate(groups):
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            out.append((s, e, None if idx == 0 else header))
    return out


def split_oversized(text: str, start_offset: int, budget: int) -> list[tuple[int, int, str | None]]:
    """Return (start, end) spans for one section, split if above `budget`.

    `budget` is the character allowance for the chunk body, already reduced by
    the length of the heading breadcrumb that will be prepended in embed_text.
    Budgeting on the body alone would let a chunk pass this check and still
    exceed the ceiling once the breadcrumb is added.

    Spans are absolute (start_offset added). A single block larger than the
    budget is emitted whole rather than broken, since breaking it would risk
    splitting a table mid-row.
    """
    if len(text) <= budget:
        return [(start_offset, start_offset + len(text), None)]

    parts: list[tuple[int, int, str | None]] = []
    cur_start: int | None = None
    cur_end: int | None = None

    for b_start, b_end in _blocks(text):
        block = text[b_start:b_end]
        block_len = b_end - b_start

        # A table too large to fit on its own is split by rows rather than
        # emitted oversized, which would break the ceiling for any corpus
        # containing a long table.
        if block_len > budget and _is_table_block(block):
            if cur_start is not None and cur_end is not None:
                parts.append((cur_start, cur_end, None))
                cur_start = cur_end = None
            for s, e, prefix in _split_table(block, budget):
                parts.append((b_start + s, b_start + e, prefix))
            continue

        if cur_start is None:
            cur_start, cur_end = b_start, b_end
            continue
        if (b_end - cur_start) > budget and block_len <= budget:
            parts.append((cur_start, cur_end, None))
            cur_start, cur_end = b_start, b_end
        else:
            cur_end = b_end

    if cur_start is not None and cur_end is not None:
        parts.append((cur_start, cur_end, None))

    return [(start_offset + s, start_offset + e, h) for s, e, h in parts]


# --------------------------------------------------------------------------
# Chunk construction
# --------------------------------------------------------------------------


def chunk_document(doc: ParsedDocument, corpus_root: Path | None = None) -> list[Chunk]:
    doc_title, sections = find_sections(doc.body)
    title = doc_title or doc.meta.title

    rel_path = (
        str(doc.path.relative_to(corpus_root)) if corpus_root else str(doc.path)
    ).replace("\\", "/")

    chunks: list[Chunk] = []
    for sec in sections:
        section_text = doc.body[sec.start : sec.end]

        # The breadcrumb is fixed for the whole section, so it can be costed
        # before deciding where to split.
        heading_path = [title]
        if sec.number and sec.title:
            if sec.level == 3 and sec.parent_number and sec.parent_title:
                heading_path.append(f"{sec.parent_number}. {sec.parent_title}")
            heading_path.append(f"{sec.number} {sec.title}")
        elif sec.title:
            heading_path.append(sec.title)

        breadcrumb = " > ".join(heading_path)
        budget = MAX_CHARS - len(breadcrumb) - 2  # 2 for the "\n\n" separator
        spans = split_oversized(section_text, sec.start, budget)

        for part_index, (s, e, table_header) in enumerate(spans):
            text = doc.body[s:e]
            section_ref = sec.number or "pre"
            chunk_id = f"{doc.meta.doc_id}__s{section_ref}__p{part_index}"
            body_for_embed = f"{table_header}\n{text}" if table_header else text
            embed_text = breadcrumb + "\n\n" + body_for_embed

            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.meta.doc_id,
                    doc_title=doc.meta.title,
                    category=doc.meta.category,
                    category_number=doc.meta.category_number,
                    heading_path=heading_path,
                    section_number=sec.number,
                    section_title=sec.title,
                    part_index=part_index,
                    text=text,
                    char_start=doc.body_offset + s,
                    char_end=doc.body_offset + e,
                    embed_text=embed_text,
                    estimated_tokens=estimate_tokens(embed_text),
                    allowed_roles=list(doc.meta.allowed_roles),
                    allowed_regions=list(doc.meta.allowed_regions),
                    allowed_employment_types=list(doc.meta.allowed_employment_types),
                    allowed_seniority=list(doc.meta.allowed_seniority),
                    confidentiality_level=doc.meta.confidentiality_level,
                    effective_date=doc.meta.effective_date,
                    last_updated_date=doc.meta.last_updated_date,
                    responsible_contact=doc.meta.responsible_contact,
                    source_file_path=rel_path,
                    referenced_doc_ids=sorted(set(DOC_LINK_RE.findall(text))),
                )
            )

    return chunks


def build_corpus(dataset_dir: Path, corpus_root: Path | None = None) -> tuple[list[Chunk], list[ParsedDocument]]:
    """Parse and chunk every document in a directory. Fails on the first invalid one."""
    docs: list[ParsedDocument] = []
    chunks: list[Chunk] = []
    for path in sorted(dataset_dir.glob("*.md")):
        doc = parse_document(path)
        docs.append(doc)
        chunks.extend(chunk_document(doc, corpus_root=corpus_root))
    return chunks, docs
