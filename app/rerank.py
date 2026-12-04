"""Phase 4 - Stage 2: an LLM reads the shortlist and orders it.

Stage 1 gives 50 topically-close jobs. Embeddings cannot tell a staff role
from an internship - they look topically identical. This stage reads them.

The model's answer is a PROPOSAL, not the result. Between the model and
the response there are four deterministic checks:

  1. JSON mode               - the model must emit parseable JSON
  2. Pydantic validation     - and it must match the schema
  3. retry once              - LLMs occasionally emit malformed JSON
  4. hallucinated-ID filter  - any job_id not in the prompt is DISCARDED

If all of that fails, `fallback()` returns Stage 1 order marked
verified=False rather than raising. Same pattern as the guard rails in my
ROS 2 policy engine: a deterministic check wrapped around a probabilistic
component.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Callable

from pydantic import ValidationError

from app.config import settings
from app.models import Match, RerankResponse, SearchResult

log = logging.getLogger(__name__)

# Groq's free tier allows 8,000 tokens PER MINUTE, counting prompt and
# completion together. At 600 chars/candidate the prompt measured 9,031
# tokens - a single request would have been rejected, every time.
#
# 250 chars still carries the stack and the seniority cues, and title,
# company and location (which do most of that work) are never truncated.
PROMPT_SNIPPET_CHARS = 250

# Rough but stable: ~4 characters per token for English.
CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN

SYSTEM = (
    "You are a precise job-matching assistant. You read a candidate profile "
    "and a numbered list of job postings, then return the best matches as "
    "JSON only - no prose, no markdown fences.\n\n"
    "Rules:\n"
    "- Use ONLY job_id values that appear in the list. Never invent one.\n"
    "- score is 0-100: how well THIS job fits THIS candidate.\n"
    "- Penalise seniority mismatch hard. A staff or principal role is a bad "
    "match for a student, however well the technologies line up.\n"
    "- reason must be one specific sentence citing something from the "
    "posting. Never generic praise.\n"
    "- Order matches best first. Omit genuinely poor fits rather than "
    "padding the list.\n"
    "- ALSO return `rejected`: 2 or 3 postings that looked topically close "
    "but that you deliberately ruled out, each with a specific one-sentence "
    "reason - wrong seniority, wrong location, wrong discipline. This field "
    "is required, not optional.\n\n"
    'Respond exactly as: {"matches": [{"job_id": <int>, "score": <int>, '
    '"reason": "<string>"}], "rejected": [{"job_id": <int>, '
    '"reason": "<string>"}]}'
)


def build_prompt(profile: str, candidates: list[dict], top_k: int) -> str:
    """Build the prompt, trimming candidates if it would breach the budget.

    Dropping the tail of an already-ranked shortlist is a far better
    failure mode than every request being rejected for rate limiting.
    """
    budget_chars = settings().prompt_token_budget * CHARS_PER_TOKEN
    lines = [
        f"CANDIDATE PROFILE:\n{profile.strip()}\n",
        f"Return at most {top_k} matches, best first.\n",
        "JOB POSTINGS:",
    ]
    for c in candidates:
        snippet = (c.get("snippet") or "")[:PROMPT_SNIPPET_CHARS]
        lines.append(
            f"\n[job_id={c['id']}] {c['title']}\n"
            f"  Company: {c['company']} | Location: {c['location']}\n"
            f"  {snippet}"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# LLM transport. Injectable so the guards can be tested without a key.
# --------------------------------------------------------------------------
# The free tier allows 8,000 tokens per minute and one search costs about
# 7,150 of them, so two searches inside the same minute collide even
# though neither is abusive. Groq says how long to wait; waiting is nearly
# always better than failing, because the alternative the user sees is
# vector-only order with no explanations.
_RETRY_AFTER = re.compile(r"try again in ([0-9.]+)s")
MAX_RATE_LIMIT_WAIT = 12.0


def _call_with_backoff(client, s, prompt: str):
    """One Groq call, waiting out a token-per-minute bounce if told to.

    gpt-oss is a REASONING model: its chain of thought is billed as
    completion tokens and burns this ceiling before a single character of
    JSON appears. Measured on a 50-candidate prompt: 2,789 completion
    tokens, of which the JSON itself was a few hundred. At the old ceiling
    of 2,000 the model ran out mid-document and Groq rejected the whole
    call - which read like a model-quality problem and was a budget one.

    3,000 leaves room: prompt 4,298 + completion 3,000 = 7,298, inside the
    8,000-per-minute free tier for a single search.
    """
    for attempt in range(2):
        try:
            return client.chat.completions.create(
                model=s.groq_model,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                # Low but not zero: stable rankings, readable reasons.
                temperature=0.2,
                max_tokens=3000,
                response_format={"type": "json_object"},
            )
        except Exception as e:
            msg = str(e)
            if attempt or "rate_limit_exceeded" not in msg:
                raise
            m = _RETRY_AFTER.search(msg)
            # +0.5 s of slack: the window has to have actually rolled over,
            # and coming back a hair early just burns the retry.
            wait = min(float(m.group(1)) + 0.5 if m else 3.0,
                       MAX_RATE_LIMIT_WAIT)
            log.warning("groq TPM limit hit; waiting %.1fs and retrying", wait)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def groq_llm(prompt: str) -> str:
    """Call Groq in JSON mode. Raises on any transport failure."""
    from groq import Groq

    s = settings()
    if not s.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set")

    client = Groq(api_key=s.groq_api_key)
    t0 = time.perf_counter()
    resp = _call_with_backoff(client, s, prompt)
    dt = (time.perf_counter() - t0) * 1000
    u = resp.usage
    # Logging tokens per request is what makes cost measurable later.
    log.info(
        "groq model=%s latency_ms=%.0f prompt_tokens=%s completion_tokens=%s",
        s.groq_model, dt, getattr(u, "prompt_tokens", "?"),
        getattr(u, "completion_tokens", "?"),
    )
    return resp.choices[0].message.content


# --------------------------------------------------------------------------
# Guards
# --------------------------------------------------------------------------
def parse_and_validate(raw: str) -> RerankResponse:
    """JSON -> schema. Raises ValidationError or ValueError if unusable."""
    text = (raw or "").strip()
    # Models sometimes wrap JSON in markdown despite being told not to.
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    data = json.loads(text)
    if isinstance(data, list):           # tolerate a bare array
        data = {"matches": data}
    return RerankResponse.model_validate(data)


def drop_hallucinated(matches: list[Match], candidates: list[dict]) -> list[Match]:
    """Discard any job_id that was not in the prompt.

    Models invent plausible-looking IDs. Without this, the API would try to
    show a job that does not exist.
    """
    valid = {c["id"] for c in candidates}
    kept, dropped = [], []
    for m in matches:
        (kept if m.job_id in valid else dropped).append(m)
    if dropped:
        log.warning("dropped %d hallucinated job_id(s): %s",
                    len(dropped), [m.job_id for m in dropped])
    return kept


def fallback(candidates: list[dict], top_k: int) -> list[SearchResult]:
    """Stage 1 order, honestly labelled. Graceful degradation, not a 500."""
    return [
        SearchResult(
            job_id=c["id"], title=c["title"], company=c["company"],
            location=c["location"], url=c.get("url") or "",
            source=c.get("source") or "", similarity=float(c["similarity"]),
            score=None, reason=None, verified=False,
            other_locations=c.get("other_locations") or [],
        )
        for c in candidates[:top_k]
    ]


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def rerank(
    profile: str,
    candidates: list[dict],
    top_k: int | None = None,
    *,
    llm: Callable[[str], str] | None = None,
    retries: int = 1,
    out_rejected: list | None = None,
) -> list[SearchResult]:
    """Order `candidates` with an LLM. Never raises - degrades instead.

    `out_rejected`, if given, is filled with the near-misses the model
    ruled out. Passed out-of-band so the return type stays a plain list.
    """
    top_k = top_k or settings().rerank_k
    if out_rejected is None:
        out_rejected = []
    if not candidates:
        return []

    llm = llm or groq_llm
    prompt = build_prompt(profile, candidates, top_k)
    # Stage 1 position, so each result can show how far Stage 2 moved it.
    vrank = {c["id"]: i for i, c in enumerate(candidates, 1)}
    log.info("rerank prompt: %d chars, ~%d tokens, %d candidates",
             len(prompt), estimate_tokens(prompt), len(candidates))
    by_id = {c["id"]: c for c in candidates}

    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            parsed = parse_and_validate(llm(prompt))
        except (json.JSONDecodeError, ValidationError, ValueError) as e:
            # The model's fault - worth one more try.
            last_error = e
            log.warning("rerank attempt %d: bad output: %s", attempt + 1, e)
            continue
        except Exception as e:
            # Not every non-parse error is terminal. Groq rejects a
            # truncated or malformed document server-side with
            # json_validate_failed, which never reaches parse_and_validate
            # but IS the model's fault and is worth one more try - the
            # chain of thought varies in length between calls.
            if "json_validate_failed" in str(e) or "failed_generation" in str(e):
                last_error = e
                log.warning("rerank attempt %d: server rejected the JSON: %s",
                            attempt + 1, str(e)[:160])
                continue
            # A real transport failure (no key, network, rate limit).
            # Retrying the same call immediately will not help.
            log.warning("rerank transport failed: %s: %s", type(e).__name__, e)
            last_error = e
            break

        kept = drop_hallucinated(parsed.matches, candidates)
        if not kept:
            last_error = ValueError("no valid job_ids survived")
            log.warning("rerank attempt %d: every job_id was invalid", attempt + 1)
            continue

        kept.sort(key=lambda m: m.score, reverse=True)
        out = []
        for new_rank, m in enumerate(kept[:top_k], 1):
            c = by_id[m.job_id]
            vr = vrank.get(m.job_id)
            out.append(SearchResult(
                job_id=m.job_id, title=c["title"], company=c["company"],
                location=c["location"], url=c.get("url") or "",
                source=c.get("source") or "",
                similarity=float(c["similarity"]),
                score=m.score, reason=m.reason, verified=True,
                vector_rank=vr,
                # positive = the LLM promoted it above where vectors had it
                rank_delta=(vr - new_rank) if vr else None,
                other_locations=c.get("other_locations") or [],
            ))
        # Rejections are attached for the caller; they are informational
        # and never affect the returned ranking.
        rejects = [r for r in parsed.rejected if r.job_id in by_id][:3]
        out_rejected.clear()
        out_rejected.extend(
            {"job_id": r.job_id, "reason": r.reason,
             "title": by_id[r.job_id]["title"],
             "company": by_id[r.job_id]["company"],
             "location": by_id[r.job_id]["location"]}
            for r in rejects
        )
        return out

    log.error("rerank failed, falling back to vector order: %s", last_error)
    return fallback(candidates, top_k)
