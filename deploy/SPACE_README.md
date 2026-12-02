---
title: Job Matching Engine
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
short_description: Two-stage semantic job search over ~4,300 live postings
---

# Job–Candidate Matching Engine

Describe yourself in plain English and get ranked job matches with a reason
for each one. No keyword filters.

**~4,300 live postings** from public company job boards (Greenhouse, Ashby,
RemoteOK, Arbeitnow), refreshed daily.

## How it works — two stages

| | Stage 1 — recall | Stage 2 — re-rank |
|---|---|---|
| Does | finds the 50 closest postings by *meaning* | an LLM reads those 50 and orders the best 10 |
| How | 384-d MiniLM embeddings in Postgres + pgvector, HNSW cosine index | `openai/gpt-oss-120b` via Groq, JSON mode |
| Cost | one SQL query, ~2 ms | one LLM call, ~3 s |
| Optimised for | **not missing** the right job | **being right** about the order |

Running the LLM over every posting would be unaffordable. But embeddings
only capture topic — they cannot tell a staff engineer role from an
internship, because the two read almost identically. So: narrow cheaply,
then judge well.

Hard filters (remote, location) run in the **same SQL** as the similarity
search. Asking a vector store for the nearest 50 and filtering afterwards
can leave you with three.

## Guard rails

The model's answer is a proposal, not the result:

1. **JSON mode** — it must emit parseable JSON
2. **Pydantic validation** — and match the schema
3. **Retry once** — for model faults, not transport failures
4. **Hallucinated-ID filter** — any `job_id` not in the prompt is discarded

If all of that fails, the app returns Stage 1 order labelled
*"not AI-verified"* rather than an error.

## Limits

Searches are rate-limited (5 per visitor per hour, 30 per day overall)
because the ranking model runs on a free tier.

Built by [Savith](https://github.com/satzgits).
