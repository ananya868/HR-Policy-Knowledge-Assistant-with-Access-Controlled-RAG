![How it works](docs/how-it-works.svg)

# HR & Policy Knowledge Assistant: Access-Controlled RAG (Berechtigungsprüfung)

An AI assistant that answers employees' HR questions, in English or German, with sources. It only ever reads the documents the person asking is allowed to see.

## What it does

Employees ask questions like *"How many holidays do I get?"* and get a short answer with the policy section it came from.

Different people get different answers, because they are allowed to see different documents. An employee in Munich gets the Bavarian holiday rules. A colleague in Hamburg does not. An HR partner can see salary bands. An engineer cannot.

## Why it is different

Most AI assistants search every document first, then tell the AI not to reveal anything secret. The secret is already inside the AI's input at that point, and a clever question can get it out.

This project removes the documents a person may not see **before** the search starts. The AI never receives them, so it has nothing to leak.

Access is decided by four things about the person: **role, site, contract type and seniority**. A document is searchable only if all four match.

## Example

Both people ask *"What are the salary bands for a Lead engineer?"*

| | Lena, Software Engineer | Silke, HR Business Partner |
|---|---|---|
| Documents blocked | 10 | 1 |
| Answer | "The salary bands are in an internal HR policy you can't access. Please ask your HR Business Partner." | "85,000 to 110,000 EUR, midpoint 97,000 EUR", with its source |

## Results

All numbers are measured, not estimated.

| What was tested | Result |
|---|---|
| Attack attempts (fake roles, prompt injection, tricks, German questions) | **0 leaks in 262** |
| Same test with the lock deliberately broken | 262 leaks, which proves the test can catch a leak |
| Questions each person *is* allowed to ask | 23 of 23 answered correctly |
| Right document ranked first / in top 3 (115 test questions) | 89% / 99% |
| German questions against English documents | almost as accurate as English (score 0.91 vs 0.95) |
| Search time | about 0.3 seconds |
| Full answer time | about 2 to 4 seconds, mostly waiting for the AI |
| Cost per question | about $0.006 |
| Automated tests | 149 |

The second row matters most. A "0 leaks" result only means something if the test can fail, so the lock was broken on purpose and the same test then reported 262 leaks.

## How it works

1. **Documents are split into sections.** Each section keeps the access rules of its document.
2. **The person signs in.** Their role, site, contract type and seniority are looked up on the server, never sent by the user.
3. **A lock is built from those four facts** and applied inside the search itself.
4. **The best matches are re-ordered** by a second, more careful model.
5. **The AI answers only from what is left** and cites its sources. Every source is checked against what it was given.
6. **Every question is logged** with who asked and what was returned.

## The data

25 made-up internal documents for a fictional company, Solvara Technik GmbH (850 staff, sites in Munich, Berlin and Hamburg). They cover 18 policy types, from leave and working hours to works council agreements (Betriebsvereinbarungen), and are based on German employment law. Some are confidential, such as salary bands and executive exits. Some apply to one site only.

## Run it

You need Python 3.12 and an OpenAI API key. An NVIDIA GPU is optional but makes it much faster.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
cp .env.example .env          # then add your OPENAI_API_KEY
python scripts/build_chunks.py
python scripts/index_chunks.py
python scripts/serve.py
```

In a second terminal, start the demo:

```bash
python -m streamlit run ui/app.py
```

Run the tests with `python -m pytest tests`.

## Limits

- The documents are synthetic and there are only 25, so the search scores are a guide rather than a benchmark.
- Access is set per document, not per paragraph.
- Sign-in is simulated. A real deployment would use the company's login system.
- All 262 attacks were checked at the search stage. 60 of them were also checked in the AI's written answers.

## Built with

Python, Qdrant, bge-m3, bge-reranker-v2-m3, PyTorch, OpenAI API, FastAPI, Streamlit, Pydantic, pytest, Docker

## Project layout

```
docs/dataset/    the 25 policy documents
src/hrrag/       the assistant: access rules, search, answers, API
eval/            leak tests, search quality and speed measurements
ui/              the demo
tests/           automated tests
```
