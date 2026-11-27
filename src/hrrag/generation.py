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

import os
import re
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from .models import User
from .reranker import RankedChunk

ANTHROPIC_MODEL = "claude-opus-5"

# Overridable with HRRAG_OPENAI_MODEL. Which models an account can reach varies,
# so this is a starting point rather than a guarantee; scripts/list_models.py
# prints what a given key actually has access to.
DEFAULT_OPENAI_MODEL = "gpt-4o"

# Groq exposes an OpenAI-compatible API. Model ids change as Groq retires and
# adds models; override with HRRAG_GROQ_MODEL, and run scripts/list_models.py
# to see what a key can reach.
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

# Approximate Groq list prices in USD per 1M tokens (input, output), used only
# to display cost per answer. Unknown models fall back to the default's rate.
GROQ_PRICES: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.75),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "qwen/qwen3.8-27b": (0.29, 0.59),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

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


GERMAN_MARKERS = {
    "wie", "viele", "was", "wer", "wo", "wann", "warum", "welche", "welcher",
    "ich", "mein", "meine", "meinen", "mir", "mich", "habe", "hab", "bin",
    "ist", "sind", "kann", "darf", "muss", "soll", "wird", "werden",
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen",
    "und", "oder", "nicht", "kein", "keine", "fuer", "für", "von", "mit",
    "auf", "bei", "nach", "aus", "zum", "zur", "im", "am", "es", "gibt",
}


def detect_language(text: str) -> str:
    """Cheap German/English detector, returning "de" or "en".

    Deliberately a heuristic rather than a dependency: the corpus is bilingual
    in exactly two languages and the cost of being wrong is a wrong-language
    answer, not a security failure. Umlauts and eszett are decisive; otherwise
    it counts common German function words.
    """
    lowered = text.lower()
    if any(ch in lowered for ch in "äöüß"):
        return "de"
    words = re.findall(r"[a-zäöüß]+", lowered)
    if not words:
        return "en"
    hits = sum(1 for w in words if w in GERMAN_MARKERS)
    return "de" if hits / len(words) >= 0.25 else "en"


def language_instruction(query: str) -> str:
    """Explicit language directive.

    Left to inference, a model surrounded by German policy terms and a German
    site name will drift into German even for an English question. Stating the
    answer language removes the inference step entirely.
    """
    if detect_language(query) == "de":
        return (
            "The employee asked in German. Write your entire answer in German, "
            "even though the excerpts below are in English."
        )
    return (
        "The employee asked in English. Write your entire answer in English, "
        "even though site names, legal references and policy titles in the "
        "excerpts are German. Keep those proper nouns in their original form."
    )


def build_user_prompt(query: str, user: User, chunks: Sequence[RankedChunk]) -> str:
    lang = language_instruction(query)
    if not chunks:
        return (
            f"Employee: {user.display_name} ({user.role.value}, {user.region.value} site)\n"
            f"Question: {query}\n\n"
            f"{lang}\n\n"
            "No policy excerpts are available to this employee for this question. "
            "Tell them the information is not available to them and that they should "
            "contact their site's HR Business Partner. Do not speculate about what the "
            "policy might say."
        )
    return (
        f"Employee: {user.display_name} ({user.role.value}, {user.region.value} site, "
        f"{user.employment_type.value}, {user.seniority.value})\n"
        f"Question: {query}\n\n"
        f"{lang}\n\n"
        f"Policy excerpts this employee is authorised to read:\n\n"
        f"{build_context(chunks)}"
    )


_ID = r"[A-Za-z0-9._\-]+__s[A-Za-z0-9.]+__p\d+"
_CITE_VARIANTS_RE = re.compile(rf"[\[【〔]\s*({_ID}(?:\s*[,;]\s*{_ID})*)\s*[\]】〕]")


def normalize_citations(text: str) -> str:
    """Rewrite citation variants into the canonical `[chunk_id]` form.

    Models differ in how they cite even when asked for square brackets:
    gpt-oss uses 【id】, others group several ids as [a, b]. Without this, those
    sources would go unrecognised, so a correctly cited answer would show no
    sources at all.
    """

    def expand(m: re.Match) -> str:
        ids = re.split(r"\s*[,;]\s*", m.group(1))
        return "".join(f"[{i}]" for i in ids)

    return _CITE_VARIANTS_RE.sub(expand, text)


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
    text = normalize_citations(client.complete(SYSTEM_PROMPT, prompt))
    valid, invalid = validate_citations(text, chunks)
    return Answer(
        text=text,
        citations=valid,
        invalid_citations=invalid,
        context_chunk_ids=[c.chunk_id for c in chunks],
        user_id=user.user_id,
        query=query,
        denied_note=None if chunks else "no authorised excerpts for this query",
        # Reported by the real clients, absent on stubs. Carried through so
        # cost per query can be measured from actual token counts rather than
        # estimated from prompt length.
        usage=dict(getattr(client, "last_usage", {}) or {}),
    )


class OpenAIClient:
    """OpenAI backend. Requires OPENAI_API_KEY.

    Kept deliberately minimal in the parameters it sends. Model families differ
    on which knobs they accept: newer reasoning models reject `temperature` and
    replace `max_tokens` with `max_completion_tokens`. Rather than branch on
    model name, which goes stale, the token cap is attempted and dropped if the
    API rejects it.
    """

    def __init__(
        self,
        model: str | None = None,
        max_output_tokens: int | None = MAX_TOKENS,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        provider: str = "openai",
        price_in_per_1m: float = 2.50,
        price_out_per_1m: float = 10.00,
    ):
        import openai

        # One retry, not the SDK default of two: a provider that is out of
        # credit or down should fail fast rather than stall the demo.
        self._client = openai.OpenAI(api_key=api_key, base_url=base_url, max_retries=1)
        self.model = model or os.environ.get("HRRAG_OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        self.max_output_tokens = max_output_tokens
        self.provider = provider
        self.price_in_per_1m = float(os.environ.get("HRRAG_PRICE_IN", price_in_per_1m))
        self.price_out_per_1m = float(os.environ.get("HRRAG_PRICE_OUT", price_out_per_1m))
        self.last_usage: dict = {}

    def complete(self, system: str, user: str) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        def call(cap_kwarg: str | None):
            kwargs: dict = {"model": self.model, "messages": messages}
            if cap_kwarg and self.max_output_tokens:
                kwargs[cap_kwarg] = self.max_output_tokens
            return self._client.chat.completions.create(**kwargs)

        try:
            response = call("max_completion_tokens")
        except Exception as exc:
            # Only retry when the API rejected the token-cap parameter itself.
            # Auth, rate-limit and network failures must surface immediately
            # rather than being retried under a different parameter name.
            message = str(exc).lower()
            is_param_error = any(
                marker in message
                for marker in (
                    "max_completion_tokens",
                    "max_tokens",
                    "unsupported_parameter",
                    "unrecognized request argument",
                )
            )
            if not is_param_error:
                raise
            response = call("max_tokens")

        usage = getattr(response, "usage", None)
        if usage is not None:
            self.last_usage = {
                "input_tokens": getattr(usage, "prompt_tokens", None),
                "output_tokens": getattr(usage, "completion_tokens", None),
            }
        # Some reasoning models (Qwen on Groq) put their reasoning inline in
        # <think> tags. It is not part of the answer and must not be shown.
        return _THINK_RE.sub("", response.choices[0].message.content or "").strip()


def make_groq_client() -> OpenAIClient:
    """Groq, through its OpenAI-compatible endpoint.

    Groq speaks the OpenAI Chat Completions protocol, so the same client and
    the same fallback logic apply; only the address, key and prices differ.
    Prices are Groq's list rates for the default model and are used only to
    display cost; override them with HRRAG_PRICE_IN / HRRAG_PRICE_OUT.
    """
    model = os.environ.get("HRRAG_GROQ_MODEL", DEFAULT_GROQ_MODEL)
    price_in, price_out = GROQ_PRICES.get(model, GROQ_PRICES[DEFAULT_GROQ_MODEL])
    return OpenAIClient(
        model=model,
        api_key=os.environ["GROQ_API_KEY"],
        base_url=GROQ_BASE_URL,
        provider="groq",
        price_in_per_1m=price_in,
        price_out_per_1m=price_out,
    )


def make_llm_client() -> LLMClient:
    """Pick a backend from whichever API key is configured.

    Order: Groq, then OpenAI, then Anthropic. Groq comes first because it is
    the key this project currently runs against.
    """
    if os.environ.get("GROQ_API_KEY"):
        return make_groq_client()
    if os.environ.get("OPENAI_API_KEY"):
        return OpenAIClient()
    if os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicClient()
    raise RuntimeError(
        "No LLM API key found. Set GROQ_API_KEY (or OPENAI_API_KEY / "
        "ANTHROPIC_API_KEY) in .env."
    )


class AnthropicClient:
    """Anthropic backend. Requires ANTHROPIC_API_KEY or a configured profile."""

    def __init__(self, model: str = ANTHROPIC_MODEL, effort: str = "medium"):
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
