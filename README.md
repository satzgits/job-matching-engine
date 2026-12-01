# Job–Candidate Matching Engine

Semantic job search with a **two-stage retrieval** pipeline: cheap vector recall over a
daily-refreshed Postgres index, then an LLM re-rank that scores and explains the shortlist.

**Status: Phase 0 complete (environment).** Phases 1–10 are in
[`../PROCESS.md`](../PROCESS.md).

---

## Why two stages

| | Stage 1 — recall | Stage 2 — re-rank |
|---|---|---|
| Does what | finds ~50 candidates whose embeddings are closest | picks and orders the best 10, with a reason each |
| Cost | ~1 DB query | 1 LLM call |
| Optimised for | **not missing** the right job | **being right** about which job |
| Blind to | seniority, dealbreakers, nuance | nothing, but can't read 3,000 jobs |

Running the LLM over the whole index would be unaffordable; trusting embeddings alone
can't tell a senior role from a fresher one. So: narrow cheaply, then judge well.

---

## Phase 0 — setup (done)

```bash
# 1. dependencies
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 2. secrets
copy .env.example .env          # then fill in GROQ_API_KEY

# 3. database (needs Docker Desktop running)
docker compose up -d
docker compose ps               # wait for db -> healthy

# 4. create the schema
python -m app.db

# 5. verify everything
python scripts/verify_setup.py
```

`verify_setup.py` is the gate: it checks the deps import, Postgres answers, the `vector`
extension is installed, the `jobs` table exists, and a 384-dim vector round-trips through
the database. Don't start Phase 1 until it prints `ALL CHECKS PASSED`.

### Why Postgres + pgvector, not a separate vector DB

One store means one transaction and one backup — and, more importantly, the **hard
filters run in the same query as the similarity search**. Asking a vector DB for the
nearest 50 and *then* filtering out the non-remote ones can leave you with 3 results.
Filtering in SQL alongside the `<=>` operator gives you 50 that already qualify.

### Port 5433

The container maps host `5433` → container `5432`, so it can't collide with any Postgres
already installed locally. The `DATABASE_URL` in `.env.example` matches.

---

## Layout

```
app/
  config.py      env-driven settings (pydantic-settings)
  db.py          connection + schema (jobs table, HNSW index)
  sources.py     VERIFIED job-board tokens + endpoints
  ingest.py      Phase 1 - fetch, clean, fingerprint
  embed.py       Phase 2 - MiniLM 384-dim embeddings
  load.py        Phase 2 - smart upsert (re-embed only on content change)
  retrieve.py    Phase 3 - Stage 1 vector recall + hard filters
  rerank.py      Phase 4 - Stage 2 LLM re-rank, validated output
  agent.py       Phase 8 - tool-calling loop with Postgres-backed memory
  main.py        Phase 5 - FastAPI (/health, /search)
evals/           Phase 9 - labelled pairs + precision@k
tests/
scripts/
  verify_setup.py
docs/
```

---

## Schema notes

| Column | Why it exists |
|---|---|
| `external_id` | stable id from the board; `UNIQUE` so re-ingesting is idempotent |
| `fingerprint` | title+company+location hash — catches the *same* job posted on two boards |
| `content_hash` | changes only when the text changes, so we re-embed ~30 jobs a night instead of 3,000 |
| `embedding vector(384)` | MiniLM output dimension |
| `is_active` | soft expiry. A job vanishing from a board might mean "filled" or "board was down" — keeping the row lets you tell the difference |
| `last_seen_at` | drives the expiry decision |

**HNSW over IVFFlat:** IVFFlat has to learn its clusters from existing data, so a
daily-changing index needs periodic rebuilds. HNSW needs no training step.

---

## Job-board sources

Tokens in `app/sources.py` are **verified working** against 4,926 live postings
(carried over from the `job-radar` project, 2026-11-29):

- **Greenhouse** — anthropic, scaleai, databricks, ramp, vercel, groww
- **Ashby** — openai, mercor, cohere, deepgram, sarvam, perplexity, modal, elevenlabs, harvey, decagon, sierra, cursor
- **RemoteOK**, **Arbeitnow** — open endpoints, no token

Dead ends already tested, recorded so they don't get retried:

- **Lever** — every token tried returned 404. Skipped.
- **Indian boards** (razorpay, swiggy, zomato, phonepe, meesho, cred, postman, freshworks, browserstack, flipkart, sprinklr, zeta, dream11, innovaccer) — 404 on Greenhouse *and* Lever; they run Darwinbox / Keka / in-house ATS.

Public documented APIs only — no scraping. LinkedIn, Naukri and Indeed forbid it in their
terms and block it in practice.

### One matching lesson worth keeping

Match on **word boundaries, not substrings**. Plain `in` matching made `intern` hit
"Internal Communications" and `ml` hit "html".

---

## Operational rules

- **`.env` is gitignored and must stay that way.** In production, keys go in the host's
  secrets UI (Render env vars), never in code.
- **Rate-limit `/search` before it's public.** It costs money per call — an unlimited
  public LLM endpoint is somebody else burning your Groq credits. Phase 5 adds a per-IP
  cap; also set a spend limit in the Groq console.
- **`/health` must touch the database.** A handler that returns `{"ok": true}` without
  checking anything tells you nothing when the DB is down.
