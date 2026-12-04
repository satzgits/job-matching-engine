"""Phase 5 - the HTTP layer.

    uvicorn app.main:app --reload
    -> http://localhost:8000
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from app.agent import chat as agent_chat, new_session
from app.config import settings
from app.db import connect
from app.facets import (
    compose_profile,
    facets as facet_counts,
    suggest as suggest_terms,
    vocab as vocab_terms,
    warm as warm_facets,
)
from app.insights import matched_skills, skill_gap
from app.ratelimit import RateLimiter
from app.rerank import rerank
from app.retrieve import collapse_variants, diversify, recall

# Stage 1 asks the database for this many times recall_k rows, because two
# passes then thin them out: collapsing location variants, and capping how
# much of the shortlist one company may hold. 4x leaves enough to refill 50.
OVERFETCH = 4

# No employer may hold more than this many of the 50 candidates. Without
# it, one company's boilerplate took up to 36% of the shortlist.
MAX_PER_COMPANY = 3

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the embedding model before serving traffic.

    SentenceTransformer takes ~8 s to load. Lazily, that cost lands on
    whoever makes the first request - measured at 7,629 ms for stage 1,
    against ~30 ms warm. Paying it at startup means no visitor ever does.
    """
    t0 = time.perf_counter()
    try:
        from app.embed import embed_query

        embed_query("warm up the embedding model")
        log.info("embedding model warm in %.1f s", time.perf_counter() - t0)
    except Exception as e:
        # A failed warm-up must not stop the app booting; the first search
        # will just be slow.
        log.warning("warm-up failed (%s); first search will be slow", e)

    try:
        t1 = time.perf_counter()
        warm_facets()
        log.info("facet + suggestion index warm in %.1f s",
                 time.perf_counter() - t1)
    except Exception as e:
        # Same rule: typeahead degrades to nothing rather than the app
        # refusing to boot.
        log.warning("facet warm-up failed (%s); typeahead will be empty", e)
    yield


app = FastAPI(
    title="Job–Candidate Matching Engine",
    description="Two-stage semantic job search: vector recall, then LLM re-rank.",
    version="0.5.0",
    lifespan=lifespan,
)

# 5 per visitor per hour; 30 a day overall, under the ~34 the Groq free
# tier allows, leaving headroom for my own testing.
limiter = RateLimiter(per_ip=5, per_ip_window=3600, global_per_day=30)

STATIC = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=2, max_length=1000)
    session_id: str | None = Field(None, max_length=64)


class ComposeRequest(BaseModel):
    skills: list[str] = Field(default_factory=list, max_length=20)
    roles: list[str] = Field(default_factory=list, max_length=6)
    level: str | None = Field(None, max_length=12)
    free_text: str = Field("", max_length=1200)


class SearchRequest(BaseModel):
    profile: str = Field(..., min_length=15, max_length=2000,
                         description="Describe yourself in plain English")
    remote_only: bool = False
    location: str | None = Field(None, max_length=60)
    top_k: int = Field(10, ge=1, le=20)
    # Bounded lists, not open ones: these go straight into a SQL ANY(),
    # and an unbounded array from a stranger is a free way to make the
    # database do arbitrary work.
    companies: list[str] = Field(default_factory=list, max_length=20)
    sources: list[str] = Field(default_factory=list, max_length=8)
    seniority: list[str] = Field(default_factory=list, max_length=6)


def client_ip(request: Request) -> str:
    # Render and most PaaS put the real client in X-Forwarded-For.
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@lru_cache(maxsize=1)
def _page() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    # Read from disk once, not on every request, and let the browser hold
    # it briefly. Small, but the page is the first thing a cold visitor
    # waits for.
    return HTMLResponse(_page(),
                        headers={"Cache-Control": "public, max-age=300"})


@app.get("/health")
def health() -> JSONResponse:
    """A real health check: it touches the database.

    A handler that returns {"ok": true} without checking anything tells
    you nothing when the database is down, which is exactly when the
    platform needs to know.
    """
    out: dict = {"status": "ok", "checks": {}}
    code = 200
    try:
        t0 = time.perf_counter()
        with connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*), count(embedding) FROM jobs WHERE is_active")
            total, embedded = cur.fetchone()
        out["checks"]["database"] = {
            "ok": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "active_jobs": total,
            "embedded": embedded,
        }
        if total == 0:
            out["status"] = "degraded"
            out["checks"]["database"]["note"] = "no jobs loaded"
    except Exception as e:
        out["status"] = "unhealthy"
        out["checks"]["database"] = {"ok": False, "error": f"{type(e).__name__}"}
        code = 503

    out["checks"]["llm_configured"] = bool(settings().groq_api_key)
    out["usage"] = limiter.stats()
    return JSONResponse(out, status_code=code)


@app.post("/api/search")
def search(req: SearchRequest, request: Request) -> JSONResponse:
    allowed, message, retry_after = limiter.check(client_ip(request))
    if not allowed:
        return JSONResponse(
            {"error": message, "retry_after_seconds": retry_after},
            status_code=429,
            headers={"Retry-After": str(retry_after)},
        )

    t0 = time.perf_counter()
    try:
        with connect() as conn:
            # Over-fetch, then collapse one role posted in several cities
            # into one candidate. Without this the re-ranker can spend six
            # of its fifty slots on the same Datadog internship.
            raw = recall(
                req.profile,
                k=settings().recall_k * OVERFETCH,
                remote_only=req.remote_only,
                location=req.location,
                companies=req.companies or None,
                sources=req.sources or None,
                seniority=req.seniority or None,
                conn=conn,
            )
            # Merge the same role posted in several cities, then stop any
            # one employer from dominating what the model gets to read.
            merged = collapse_variants(raw)
            candidates = diversify(merged, per_company=MAX_PER_COMPANY,
                                   limit=settings().recall_k)
    except Exception as e:
        log.exception("stage 1 failed")
        return JSONResponse(
            {"error": f"Search backend unavailable ({type(e).__name__})"},
            status_code=503,
        )
    stage1_ms = (time.perf_counter() - t0) * 1000

    if not candidates:
        return JSONResponse({
            "results": [], "verified": True,
            "message": "No jobs matched those filters. Try relaxing them.",
            "timing_ms": {"stage1": round(stage1_ms, 1), "stage2": 0.0},
        })

    t1 = time.perf_counter()
    rejected: list = []
    # rerank() never raises: on failure it returns Stage 1 order with
    # verified=False, so a dead LLM degrades the answer instead of
    # breaking the page.
    results = rerank(req.profile, candidates, top_k=req.top_k,
                     out_rejected=rejected)
    stage2_ms = (time.perf_counter() - t1) * 1000

    verified = bool(results and results[0].verified)
    # Full descriptions for the shown jobs only - the 1,200-char snippet
    # is too short for skill frequency to mean anything. ~10 rows.
    shown_ids = [r.job_id for r in results]
    shown = []
    if shown_ids:
        try:
            with connect() as conn, conn.cursor() as cur:
                cur.execute("SELECT id, title, company, description FROM jobs"
                            " WHERE id = ANY(%s)", (shown_ids,))
                shown = [{"id": i, "title": t, "company": co, "description": d}
                         for i, t, co, d in cur.fetchall()]
        except Exception:
            log.warning("skill-gap lookup failed; continuing without it")
    return JSONResponse({
        "results": [r.model_dump() for r in results],
        "verified": verified,
        "message": None if verified else
                   "The ranking model was unavailable, so these are ordered "
                   "by semantic similarity only and are not AI-verified.",
        "candidates_considered": len(candidates),
        # Derived locally, no extra LLM call.
        "rejected": rejected,
        "skill_gap": skill_gap(req.profile, shown),
        "skills_matched": matched_skills(req.profile, shown),
        "timing_ms": {"stage1": round(stage1_ms, 1), "stage2": round(stage2_ms, 1)},
    })


@app.post("/api/chat")
def chat(req: ChatRequest, request: Request) -> JSONResponse:
    """Multi-turn agent. Shares the search rate limit - each turn can make
    several LLM calls, so it is at least as expensive as a search."""
    allowed, message, retry_after = limiter.check(client_ip(request))
    if not allowed:
        return JSONResponse(
            {"error": message, "retry_after_seconds": retry_after},
            status_code=429, headers={"Retry-After": str(retry_after)},
        )

    t0 = time.perf_counter()
    try:
        out = agent_chat(req.message, session_id=req.session_id or new_session())
    except Exception as e:
        log.exception("agent failed")
        return JSONResponse(
            {"error": f"Assistant unavailable ({type(e).__name__})"},
            status_code=503,
        )
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return JSONResponse(out)


@lru_cache(maxsize=1)
def _demo() -> str | None:
    p = STATIC / "demo.json"
    return p.read_text(encoding="utf-8") if p.exists() else None


@app.get("/api/demo")
def demo() -> Response:
    """The saved output of one real search, served as a static file.

    Running a genuine search on page load would spend an LLM call on every
    visitor - including the ones who never type anything - and make them
    watch a spinner before they had asked for anything. Freezing one real
    run costs nothing per visit and is still honest, because the page says
    plainly that it was saved rather than re-run.
    """
    body = _demo()
    if body is None:
        return Response(status_code=404)
    return Response(body, media_type="application/json",
                    headers={"Cache-Control": "public, max-age=600"})


@app.get("/api/suggest")
def suggest(q: str = Query("", max_length=60)) -> dict:
    """Typeahead. Deliberately NOT rate-limited and NOT touching the
    database: it reads an in-memory index, so a keystroke costs nothing.
    Everything it offers is a real value drawn from the live postings."""
    return {"q": q, "suggestions": suggest_terms(q)}


@app.get("/api/vocab")
def vocab() -> dict:
    """The clickable skill and role vocabulary, with live counts."""
    return vocab_terms()


@app.post("/api/compose")
def compose(req: ComposeRequest) -> dict:
    """Turn picked chips into the sentence that will be embedded.

    Done on the server so the browser and the search agree on exactly one
    composition, and returned to the browser so the user can read the
    query before running it. Not rate-limited: it is pure string work.
    """
    return {"profile": compose_profile(req.skills, req.roles, req.level,
                                       req.free_text)}


@app.get("/api/facets")
def facets(
    remote_only: bool = False,
    location: str | None = Query(None, max_length=60),
    companies: list[str] = Query(default_factory=list),
    sources: list[str] = Query(default_factory=list),
    seniority: list[str] = Query(default_factory=list),
) -> dict:
    """How many postings each filter option would leave, given the filters
    already applied. This is what proves the rail is wired to real data:
    a decorative filter cannot produce an honest count."""
    return facet_counts(
        remote_only=remote_only, location=location,
        companies=companies or None, sources=sources or None,
        seniority=seniority or None,
    )


@app.get("/api/stats")
def stats() -> dict:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM jobs WHERE is_active")
        jobs = cur.fetchone()[0]
        cur.execute("SELECT count(DISTINCT company) FROM jobs WHERE is_active")
        companies = cur.fetchone()[0]
        cur.execute("SELECT source, count(*) FROM jobs WHERE is_active GROUP BY source")
        by_source = dict(cur.fetchall())
        cur.execute("SELECT max(last_seen_at) FROM jobs")
        updated = cur.fetchone()[0]
    return {
        "active_jobs": jobs,
        "companies": companies,
        "by_source": by_source,
        "last_refreshed": updated.isoformat() if updated else None,
        "usage": limiter.stats(),
    }
