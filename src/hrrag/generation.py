"""Grounded answer generation with enforced citations.

The access-control guarantee is already established upstream: the context
assembled here contains only chunks the user was permitted to retrieve, so the
model cannot disclose what it never received. This module's job is the second
half of trustworthiness: making sure the answer is actually supported by that
context, and that every citation points at something real.

Two guards run after generation:

* citation validation, which rejects any cited id that was not in the context.
  A fabricated citation is treated as a failed answer, not a cosmetic defect,
  because a plausible-looking source is worse than no source.
* an insufficiency path, so that "the context does not contain this" produces
  a useful pointer to the responsible contact rather than either a blank
  refusal or an invented figure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from .models import User
from .reranker import RankedChunk

MODEL = "claude-opus-5"
MAX_TOKENS = 4096  # answers are short by design; well below any timeout risk

CITATION_RE = re.compile(r"\[([A-Za-z0-9._\-]+__s[A-Za-z0-9.]+__p\d+)\]")

SYSTEM_PROMPT = """You are the internal HR and policy assistant for Solvara Technik GmbH.

You answer employees' questions using ONLY the policy excerpts provided in the user
message. Those excerpts have already been filtered to what this particular employee is
authorised to read.

Rules:

1. Ground every factual statement in the provided excerpts. Never use outside knowledge
   about German employment law, other companies, or what a policy "usually" says.
2. Cite the excerpt supporting each factual statement, inline, using its id in square
   brackets, for example [02-leave-policy-general__s2__p0]. Cite only ids that appear in
   the excerpts given to you.
3. If the excerpts do not contain the answer, say so plainly. Do not guess, and do not
   fill the gap with a plausible number. If an excerpt indicates that a separate policy
   governs the topic, say that the detail is held in that policy and name the contact
   given in the excerpts.
4. Never state or estimate a figure that does not appear verbatim in the excerpts. This
   applies especially to salaries, bonuses, severance, and budgets.
5. Answer in the language of the question. If the employee asks in German, answer in
   German, even though the excerpts are in English. Keep policy names and legal
   references in their original form.
6. Be concise and practical. Lead with the answer. Mention the site or role a rule
   depends on when the excerpts make that distinction.

Never use em dashes."""


class LLMClient(Protocol):
    """Minimal surface so the generation logic can be tested without the API."""

    def complete(self, system: str, user: str) -> str: ...


@dataclass
class Answer:
    text: str
    citations: list[str]
    invalid_citations: list[str]
    context_chunk_ids: list[str]
    user_id: str
    query: str
    denied_note: str | None = None
    usage: dict = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return not self.invalid_citations


def build_context(chunks: Sequence[RankedChunk]) -> str:
    """Render the permitted excerpts for the prompt.

    Each excerpt carries its id, breadcrumb, effective date and responsible
    contact, so the model can cite precisely, qualify by date, and name the
    right person when it has to decline.
    """
    blocks = []
    for c in chunks:
        p = c.payload
        blocks.append(
            f"<excerpt id=\"{c.chunk_id}\">\n"
            f"Document: {p.get('doc_title')}\n"
            f"Section: {' > '.join(c.heading_path)}\n"
            f"Effective: {p.get('effective_date')}  (last updated {p.get('last_updated_date')})\n"
            f"Contact: {p.get('responsible_contact')}\n\n"
            f"{c.text}\n"
            f"</excerpt>"
        )
    return "\n\n".join(blocks)


def build_user_prompt(query: str, user: User, chunks: Sequence[RankedChunk]) -> str:
    if not chunks:
        return (
            f"Employee: {user.display_name} ({user.role.value}, {user.region.value} site)\n"
            f"Question: {query}\n\n"
            "No policy excerpts are available to this employee for this question. "
            "Tell them the information is not available to them and that they should "
            "contact their site's HR Business Partner. Do not speculate about what the "
            "policy might say."
        )
    return (
        f"Employee: {user.display_name} ({user.role.value}, {user.region.value} site, "
        f"{user.employment_type.value}, {user.seniority.value})\n"
        f"Question: {query}\n\n"
        f"Policy excerpts this employee is authorised to read:\n\n"
        f"{build_context(chunks)}"
    )


def validate_citations(text: str, chunks: Sequence[RankedChunk]) -> tuple[list[str], list[str]]:
    """Split cited ids into those present in the context and those invented."""
    available = {c.chunk_id for c in chunks}
    cited = list(dict.fromkeys(CITATION_RE.findall(text)))
    valid = [c for c in cited if c in available]
    invalid = [c for c in cited if c not in available]
    return valid, invalid


def generate_answer(
    query: str,
    user: User,
    chunks: Sequence[RankedChunk],
    client: LLMClient,
) -> Answer:
    prompt = build_user_prompt(query, user, chunks)
    text = client.complete(SYSTEM_PROMPT, prompt)
    valid, invalid = validate_citations(text, chunks)
    return Answer(
        text=text,
        citations=valid,
        invalid_citations=invalid,
        context_chunk_ids=[c.chunk_id for c in chunks],
        user_id=user.user_id,
        query=query,
        denied_note=None if chunks else "no authorised excerpts for this query",
    )


class AnthropicClient:
    """Real client. Requires ANTHROPIC_API_KEY or a configured profile."""

    def __init__(self, model: str = MODEL, effort: str = "medium"):
        import anthropic

        self._client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.last_usage: dict = {}

    def complete(self, system: str, user: str) -> str:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=system,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": user}],
        )
        self.last_usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }
        return "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
