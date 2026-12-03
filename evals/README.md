# Evaluation

Does the expensive LLM re-rank actually earn its cost, or do the embeddings
already order things well enough?

```bash
python evals/build_set.py --per-profile 10   # regenerate the pairs
python evals/run_eval.py --stage1            # baseline, no LLM calls, free
python evals/run_eval.py                     # both stages
```

## Result

| | Stage 1 (vectors) | Stage 2 (LLM re-rank) | |
|---|---|---|---|
| precision@3 | 0.533 | **0.875** | +0.342 |
| precision@5 | 0.560 | **0.875** | +0.315 |
| precision@10 | 0.500 | **0.917** | +0.417 |
| recall@50 | **1.000** | — | 25/25 surfaced |

Per profile, precision@10:

| Profile | What it tests | Stage 1 | Stage 2 |
|---|---|---|---|
| P1 student, backend | seniority trap (student vs Staff) | 0.80 | **1.00** |
| P2 senior ML | the inverse — senior shown internships | 0.40 | **1.00** |
| P3 remote-only | a hard constraint stated in prose | 0.20 | — |
| P4 vocabulary gap | describes the work, never names the field | 0.20 | **0.67** |
| P5 designer | non-engineering, against an eng-heavy index | 0.90 | **1.00** |

**P2 is the headline.** An 8-year senior asking for a staff role got
*internships* ranked 1st and 2nd by vector similarity — "Internship, Search
ML Engineer" and "Senior ML Engineer" are topically near-identical, and
embeddings cannot see the difference. The re-rank took that from 0.40 to 1.00.

**P3 reads "—" and that is deliberate.** Stage 2 dropped every office-based
job and surfaced ones nobody had labelled, so precision is undefined rather
than zero. Reporting a number there would be invented. It also suggests the
right product fix: "cannot relocate" should become a hard SQL filter, not a
sentence the model has to honour.

## Method

- Five profiles, each chosen for a specific failure mode, not for flattery.
- Pairs drawn from **Stage 1 output**, not Stage 2 — labelling what the LLM
  already liked would be grading it on its own homework.
- Unlabelled jobs are **excluded** from precision, not scored 0. Counting
  them as irrelevant would punish the re-ranker for surfacing something
  nobody judged.
- `recall@50` is measured separately because Stage 2 can only reorder what
  Stage 1 found. A miss there is unrecoverable.

## Limits — read before quoting these numbers

- **50 pairs across 5 profiles is small.** Directional, not a benchmark.
- **The labels were AI-assisted**, applying the written criteria in
  `LABELLING_CRITERIA.md`, and have not been independently reviewed.
- One run. No confidence intervals, no repeats.
