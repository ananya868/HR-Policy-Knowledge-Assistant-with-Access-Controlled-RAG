# HR Policy Assistant: Access-Controlled RAG

An AI assistant that answers HR questions in English or German, with sources, and only ever reads the documents the person asking is allowed to see.

<!-- DEMO VIDEO: replace this line with the video link or embed -->
[**Demo video:** _coming soon_](https://github.com/user-attachments/assets/46cedf32-7e12-46d3-8b80-168d3e0a2f46)

## The idea

Most AI assistants search everything, then ask the AI to keep secrets. This one removes forbidden documents **inside the search itself**, before anything reaches the AI. The AI cannot leak what it never received.

A document is searchable only if all four match the person: **role, site, contract type, seniority**. Identity is looked up on the server, never taken from the user.

## Same question, two people

*"What are the salary bands for a Lead engineer?"*

| | Lena, junior engineer, Munich | Silke, HR partner, Munich |
|---|---|---|
| Documents locked | 9 of 25 | 5 of 25 |
| Matching paragraphs locked | 10 | 1 |
| Answer | "Not in the documents you can access. Ask your HR Business Partner." | €85,000 / €97,000 / €110,000, with source |

## Results (all measured)

| | |
|---|---|
| Attack attempts (fake roles, prompt injection, German tricks) | **0 leaks in 262** |
| Same attacks with the lock deliberately broken | 262 leaks (proves the test can fail) |
| Allowed questions answered correctly | 23 / 23 |
| Right document ranked 1st / in top 3 (115 questions) | 88% / 99% |
| Reranking gain in top-3 hit rate | 95.7% → 99.1% |
| Search pipeline (embed + search + rerank), median | 287 ms |
| AI answer time (Groq) | 1.0 to 2.9 s |
| Cost per answer | ~$0.0005 on Groq gpt-oss-120b, ~$0.006 on GPT-4o |
| Automated tests | 154 (147 offline + 7 live AI) |

## Data

25 synthetic policy documents, 279 paragraphs, 18 policy types, for a fictional German company (3 sites, 850 staff). Based on German employment law (BetrVG, BUrlG, ArbZG, GDPR). Includes confidential (salary, executive exits) and site-specific documents.

## Run it

Needs Python 3.12, Node.js 20+ and a Groq API key (OpenAI or Anthropic also work). An NVIDIA GPU is optional.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
cp .env.example .env               # add GROQ_API_KEY
python scripts/build_chunks.py
python scripts/index_chunks.py
npm --prefix web install && npm --prefix web run build
python scripts/serve.py            # open http://localhost:8000
```

Tests: `python -m pytest tests`. Demo video: `python scripts/make_demo_video.py`.

## Built with

Qdrant (filtered hybrid search), bge-m3, bge-reranker-v2-m3, PyTorch, FastAPI, Pydantic, Groq / OpenAI, React, TypeScript, Tailwind CSS, Framer Motion, pytest

## Limits

- 25 synthetic documents: search scores are a guide, not a benchmark.
- Access is per document, not per paragraph. Sign-in is simulated.
- All 262 attacks were checked at the search stage; 60 also in the AI's written answers.

## Layout

```
docs/dataset/   25 policy documents
src/hrrag/      access rules, search, answers, API
eval/           leak tests, search quality, speed
web/            demo app (React)
scripts/        build, index, serve, demo video
tests/          automated tests
```
