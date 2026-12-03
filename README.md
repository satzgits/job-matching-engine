# Job–Candidate Matching Engine

### ▶ Live: https://job-matching-engine-wwfo.onrender.com

> Free tier — it sleeps after 15 minutes idle, so the first request may take
> ~50 seconds to wake it. Everything after that is fast.

**Semantic job search with a two-stage retrieval pipeline.** Describe yourself in
plain English; get ranked matches with a written reason for each one.

~4,300 live postings from public company job boards, refreshed daily, searchable
by meaning rather than keywords.

```
"software engineering internship, Python backend, LLMs"

  Stage 1, vectors only          Stage 2, after the LLM read them
  ─────────────────────          ────────────────────────────────
  0.622  SWE - Python Backend    92  Perplexity · Internship, Search Backend Infra
  0.613  Internship, Search…     88  Perplexity · Internship, Search ML Engineer
  0.558  Sr SWE - Agentic  ←     75  Databricks · SWE Intern (2027 Start)
         senior role, wrong
```

Embeddings ranked a **Senior** engineer role third for an internship search —
they capture topic, not seniority, and the two read almost identically. The
re-ranker dropped it and surfaced a Scale AI internship that vector similarity
had buried at 0.467.

---

## Architecture

```
  Greenhouse   Ashby   RemoteOK   Arbeitnow         ← public JSON APIs, not scraping
       └──────────┴────────┴──────────┘
                   │
            app/ingest.py            clean HTML · fingerprint dedup · quality filter
                   │
            content_hash changed? ───no──→ skip
                   │ yes
            app/embed.py             all-MiniLM-L6-v2 → 384-d, ONNX Runtime
                   │
            app/load.py              upsert; re-embed only what changed
                   │
      ╔════════════▼════════════╗
      ║  PostgreSQL + pgvector  ║    vector(384), HNSW cosine, is_active, last_seen_at
      ╚════════════▲════════════╝
                   │
   ────────────────┼────────────────  query path
                   │
      app/retrieve.py   STAGE 1   hard filters + ORDER BY embedding <=> query, LIMIT 50
                   │              ~2 ms server-side
      app/rerank.py     STAGE 2   50 candidates → LLM → top 10, scored, with reasons
                   │              JSON mode · Pydantic · retry · hallucinated-ID filter
                   │              fails → Stage 1 order, labelled "not AI-verified"
      app/main.py       FastAPI   /search · /health · per-IP + global rate limits
```

### Why two stages

| | Stage 1 — recall | Stage 2 — re-rank |
|---|---|---|
| Judges by | vector proximity | actually reading the posting |
| Sees seniority? | **no** | yes |
| Cost | one SQL query | one LLM call |
| Latency | ~2 ms | ~3 s |
| Optimised for | **not missing** the right job | **being right** about the order |

An LLM over all 4,300 postings is unaffordable; embeddings alone can't rank. So
narrow cheaply, then judge well. Recall@50 and precision@10 are measured
separately, because a job Stage 1 loses can never be recovered by Stage 2.

### Hard filters run in the same SQL as the similarity search

```sql
WHERE is_active AND location ILIKE '%remote%'
ORDER BY embedding <=> %(query)s
LIMIT 50
```

Asking a vector store for the nearest 50 and filtering *afterwards* can leave
three results. This is the main reason the index lives in Postgres rather than a
dedicated vector database.

A dealbreaker ("must be remote") is a **rule** and belongs in `WHERE`. A
preference ("prefers startups") is a **signal** and goes to the LLM. Conflating
them means a great on-site job outranks a decent remote one.

---

## Guard rails

The model's output is a proposal, not the result:

| | Guard | Catches |
|---|---|---|
| 1 | JSON mode | prose instead of data |
| 2 | Pydantic schema | wrong shape, score of 5000, one-word reasons |
| 3 | Retry once | transient malformed JSON — model faults only, not transport |
| 4 | **Hallucinated-ID filter** | invented `job_id`s. Models do this |
| — | `fallback()` | everything else → Stage 1 order, `verified=false` |

There is no path where a bad LLM response produces a silent error page. 22 tests
throw malformed JSON, markdown-fenced JSON, bare arrays, invented IDs, and HTTP
502 bodies at it; `rerank()` never raises.

---

## Measured

| | |
|---|---|
| Index | 4,297 postings · 225 companies · 384-d vectors |
| Ingest | 4,318 fetched → 4,297 after dedup, 12.5 s |
| **Re-index cost** | first run 291 s → **subsequent runs 8.7 s** (content hashing: ~1 posting changes, not 4,297) |
| Stage 1 | **~2 ms** server-side, 50/50 under every hard filter |
| Stage 2 | ~3 s · 4,361 prompt + 1,463 completion tokens |
| Container | **882 MB** image, **192 MB** RSS under a hard 512 MB cap |
| **precision@10** | **0.50 → 0.92** after re-ranking, at recall@50 = 1.00 |
| Tests | 84, no API key or GPU required |

### Two bugs worth reading about

**HNSW post-filters.** Asking for 50 remote jobs returned 24. `EXPLAIN ANALYZE`
showed the index walking in distance order and applying `WHERE` afterwards —
*"Rows Removed by Filter: 176"* of 200 candidates. Raising `ef_search` to 400
worked but was slower. `hnsw.iterative_scan = strict_order` (pgvector ≥ 0.8)
returned the full 50 at `ef_search=100` and was **faster**: 6.2 ms vs 13.8 ms.
Regression test pins 50/50.

**Torch was 60% of the memory budget for one function call.** The deploy target
caps at 512 MB; torch alone is ~400–500 MB resident, and it existed only to embed
the user's query — every job vector is already in the database. Swapped to the
same MiniLM weights on ONNX Runtime, after verifying the vectors were
interchangeable: **cosine 1.000000** against the stored embeddings. Image 2.26 GB
→ 882 MB, RSS ~500 MB → 192 MB.

---

## Running it

```bash
cp .env.example .env          # add GROQ_API_KEY from console.groq.com
docker compose up -d --build  # Postgres+pgvector, the app, and Adminer
python -m app.db              # create the schema
python -m app.load            # fetch ~4,300 postings, embed, upsert
```

→ app at `http://localhost:8000`, database browser at `http://localhost:8080`

```bash
python scripts/verify_setup.py            # 8-point environment gate
python scripts/peek.py                    # full database state
python -m app.retrieve "remote backend engineer, Python"
python -m pytest tests/ -q
```

Full command reference in [HOW_TO_RUN.md](HOW_TO_RUN.md).

---

## Evaluation

| | Stage 1 (vectors) | Stage 2 (LLM re-rank) |
|---|---|---|
| precision@3 | 0.533 | **0.875** |
| precision@5 | 0.560 | **0.875** |
| precision@10 | 0.500 | **0.917** |
| recall@50 | **1.000** | — |

The clearest case: an 8-year senior asking for a staff role had
**internships ranked 1st and 2nd** by vector similarity — "Internship, Search
ML Engineer" and "Senior ML Engineer" are topically near-identical.
0.40 → 1.00 after re-ranking.

Method, per-profile results and honest limits in [evals/README.md](evals/README.md).

## Agent

`POST /api/chat` — tool calling with conversation memory in Postgres, so a
follow-up like *"only the remote ones"* re-searches with the new constraint
instead of starting over. Two tools (`search_jobs`, `index_stats`), a
`MAX_STEPS` cap, and the same rule as the re-ranker: the model asks, your code
decides whether to run it.

## Layout

```
app/
  ingest.py     fetch + normalise from 4 job boards
  embed.py      MiniLM → 384-d via ONNX Runtime
  load.py       smart upsert; re-embeds only changed postings
  retrieve.py   Stage 1 — vector recall + hard filters
  rerank.py     Stage 2 — LLM re-rank behind four guards
  models.py     Pydantic contracts for the LLM's output
  ratelimit.py  per-IP and global caps
  agent.py      tool-calling loop + Postgres conversation memory
  main.py       FastAPI
evals/          profiles, labelled set, precision@k harness
scripts/        verify_setup · peek · migrate_to_neon
tests/          74 tests
```

## Stack

Python · FastAPI · PostgreSQL + pgvector · ONNX Runtime · fastembed ·
Groq (`openai/gpt-oss-120b`) · Pydantic · Docker · Neon · Render

## Notes

Postings come from documented public APIs (Greenhouse, Ashby, RemoteOK,
Arbeitnow) — no scraping. Searches are rate-limited (5/visitor/hour, 30/day)
because the ranking model runs on a free tier, and a public LLM endpoint without
a cap is someone else's afternoon spending your credits.

Built by [Savith](https://github.com/satzgits).
