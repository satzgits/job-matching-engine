"""Phase 3 - Stage 1 of the search: cheap vector recall.

This is the HALF that optimises for RECALL, not precision. Its job is to
make sure the right job is somewhere in the shortlist; Phase 4's LLM then
orders that shortlist properly.

The important design point: the hard filters run in the SAME SQL as the
similarity search. Asking a vector store for the nearest 50 and filtering
afterwards can leave you with 3 results. Filtering inside the query gives
you 50 that already qualify.

    python -m app.retrieve "remote backend engineer, Python"
"""
from __future__ import annotations

import argparse
import re
import time
from collections import Counter

from app.config import settings
from app.db import connect
from app.embed import embed_query

# How much description to hand to the LLM in Phase 4. Full descriptions
# average 6,000 chars; 50 of those would blow the context window and the
# budget.
SNIPPET_CHARS = 1200


# A trailing "(Summer 2027 - Toronto)" or "(Remote)" is a location tag, not
# part of the role. Stripped so the same job posted in six cities collapses
# to one entry.
_TRAILING_PAREN = re.compile(r"\s*[\(\[][^\)\]]*[\)\]]\s*$")


def clean_title(title: str, location: str = "") -> str:
    """The role with location decoration removed, original case kept.

    Both passes repeat until nothing more comes off, because the tags
    stack: "Intern (2027 Start) - Belgrade" needs the dash segment gone
    before the parenthetical is even at the end of the string.
    """
    t = (title or "").strip()
    prev = None
    while prev != t:
        prev = t
        # "... - Belgrade" only when Belgrade really is this row's
        # location, so a genuine title like "Engineer - Backend" survives.
        if " - " in t and location:
            head, _, tail = t.rpartition(" - ")
            if head and tail and tail.strip().casefold() in location.casefold():
                t = head.strip()
        t = _TRAILING_PAREN.sub("", t).strip()
    return t or (title or "").strip()


def _norm_title(title: str, location: str = "") -> str:
    return clean_title(title, location).casefold()


def collapse_variants(rows: list[dict], limit: int | None = None) -> list[dict]:
    """Merge one role posted in several cities into a single candidate.

    Datadog posts "Software Engineering Intern" in Madrid and in Paris.
    They are genuinely two rows - different ids, different URLs - so dedup
    by fingerprint correctly keeps both. But handing both to the re-ranker
    spends two of its fifty slots on one job, and showing both spends two
    of the ten a person reads.

    Collapsing happens BEFORE the re-rank, so the model gets fifty distinct
    roles instead of fifty rows. The dropped locations are kept on the
    survivor rather than thrown away.
    """
    best: dict = {}
    order: list[dict] = []
    for r in rows:
        key = ((r.get("company") or "").casefold(),
               _norm_title(r.get("title") or "", r.get("location") or ""))
        if key in best:
            e = best[key]
            loc = r.get("location")
            if loc and loc != e["location"] and loc not in e["other_locations"]:
                e["other_locations"].append(loc)
            continue
        if limit is not None and len(order) >= limit:
            # Past the limit, keep folding locations into entries already
            # chosen but stop introducing new roles.
            continue
        e = dict(r)
        e["other_locations"] = []
        best[key] = e
        order.append(e)

    # A merged entry stands for several cities, so a title still reading
    # "- Belgrade" next to "Belgrade +4" would be actively misleading.
    for e in order:
        if e["other_locations"]:
            e["title"] = clean_title(e["title"], e.get("location") or "")
    return order


def diversify(rows: list[dict], per_company: int = 3,
              limit: int | None = None) -> list[dict]:
    """Cap how much of the shortlist any one company can hold.

    Pure vector similarity has no diversity constraint, and companies reuse
    the same boilerplate across every posting, so one employer's listings
    all cluster at the same distance from a query. Measured before this
    existed: Anyscale held 18 of 50 candidate slots for an ML query and
    Supabase 13 of 50 for a backend one. A shortlist that is a third one
    company is not a shortlist, and it is exactly why the results looked
    like "OpenAI, OpenAI, OpenAI".

    The same reason search engines cap results per domain.

    Rows arrive in similarity order, so taking the first `per_company` of
    each keeps that company's BEST matches and drops its near-duplicates.
    If there are not enough distinct companies to fill `limit`, the cap is
    relaxed rather than returning a short list - a thin shortlist would
    cost recall, which is Stage 1's whole job.
    """
    limit = len(rows) if limit is None else limit
    seen: Counter = Counter()
    out: list[dict] = []
    overflow: list[dict] = []
    for r in rows:
        if len(out) >= limit:
            break
        co = (r.get("company") or "").casefold()
        if seen[co] < per_company:
            seen[co] += 1
            out.append(r)
        else:
            overflow.append(r)
    for r in overflow:
        if len(out) >= limit:
            break
        out.append(r)
    return out


def recall(
    query: str,
    k: int | None = None,
    **kw,
) -> list[dict]:
    """Embed `query`, then run `recall_with_vector`. See it for the filters."""
    return recall_with_vector(embed_query(query), k, **kw)


def recall_with_vector(
    vec,
    k: int | None = None,
    *,
    remote_only: bool = False,
    location: str | None = None,
    companies: list[str] | None = None,
    exclude_companies: list[str] | None = None,
    sources: list[str] | None = None,
    seniority: list[str] | None = None,
    conn=None,
) -> list[dict]:
    """Return the k jobs closest to an ALREADY-EMBEDDED query vector.

    HARD FILTERS (rules - they remove rows):
        is_active, remote_only, location, companies,
        exclude_companies, sources, seniority

    Anything that is a *preference* rather than a rule belongs in the LLM
    prompt in Phase 4, not here. Turning "prefers startups" into a filter
    would silently hide good matches.
    """
    k = k or settings().recall_k

    where = ["is_active", "embedding IS NOT NULL"]
    params: dict = {"vec": vec, "k": k}

    if remote_only:
        where.append("location ILIKE '%%remote%%'")
    if location:
        where.append("location ILIKE %(location)s")
        params["location"] = f"%{location}%"
    if companies:
        where.append("company = ANY(%(companies)s)")
        params["companies"] = companies
    if exclude_companies:
        where.append("NOT (company = ANY(%(exclude_companies)s))")
        params["exclude_companies"] = exclude_companies
    if sources:
        where.append("source = ANY(%(sources)s)")
        params["sources"] = sources
    if seniority:
        # Derived from the title rather than stored, so the same CASE
        # expression has to be used here and in the facet counts - if the
        # two ever disagreed, the rail would promise 77 internships and
        # the search would return something else.
        from app.facets import SENIORITY_SQL
        where.append(f"({SENIORITY_SQL}) = ANY(%(seniority)s)")
        params["seniority"] = seniority

    sql = f"""
        SELECT id, external_id, title, company, location, url, source,
               left(description, {SNIPPET_CHARS}) AS snippet,
               1 - (embedding <=> %(vec)s) AS similarity
        FROM jobs
        WHERE {' AND '.join(where)}
        ORDER BY embedding <=> %(vec)s
        LIMIT %(k)s
    """

    own_conn = conn is None
    conn = conn or connect()
    try:
        with conn.cursor() as cur:
            # HNSW post-filters: it walks the index in distance order and
            # THEN applies the WHERE clause, so a selective filter can leave
            # far fewer than k rows. Measured here: asking for 50 remote
            # jobs returned 24, because 176 of the 200 index candidates were
            # filtered out.
            #
            # iterative_scan (pgvector >= 0.8) makes the index keep scanning
            # until LIMIT is satisfied. strict_order also keeps exact
            # distance ordering. It returned the full 50 AND ran faster
            # (6.2 ms vs 13.8 ms) at half the ef_search.
            # One statement, not two: against a remote database each
            # execute() is a network round trip. Measured 241 ms RTT from
            # here to us-east-1, so collapsing these saved ~241 ms per
            # search for no behaviour change.
            cur.execute("SET LOCAL hnsw.iterative_scan = strict_order;"
                        " SET LOCAL hnsw.ef_search = 100;")
            cur.execute(sql, params)
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
    finally:
        if own_conn:
            conn.close()


def explain(query: str, **kw) -> str:
    """Show the query plan - proves whether the HNSW index is being used."""
    vec = embed_query(query)
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SET LOCAL hnsw.iterative_scan = strict_order")
        cur.execute("SET LOCAL hnsw.ef_search = 100")
        cur.execute(
            """EXPLAIN (ANALYZE, BUFFERS)
               SELECT id, 1 - (embedding <=> %(vec)s) AS similarity
               FROM jobs WHERE is_active AND embedding IS NOT NULL
               ORDER BY embedding <=> %(vec)s LIMIT %(k)s""",
            {"vec": vec, "k": kw.get("k", settings().recall_k)},
        )
        return "\n".join(r[0] for r in cur.fetchall())


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 vector recall.")
    ap.add_argument("query", help="what you are looking for, in plain English")
    ap.add_argument("-k", type=int, default=10, help="how many to show")
    ap.add_argument("--remote", action="store_true", help="remote only")
    ap.add_argument("--location", help="substring match on location")
    ap.add_argument("--exclude", nargs="*", help="company names to exclude")
    ap.add_argument("--explain", action="store_true", help="show the query plan")
    args = ap.parse_args()

    if args.explain:
        print(explain(args.query, k=args.k))
        return

    # Time the embedding and the search separately: the first embedding
    # includes a ~8 s model load, which has nothing to do with search speed.
    t0 = time.perf_counter()
    vec = embed_query(args.query)
    embed_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    rows = recall_with_vector(
        vec,
        k=args.k,
        remote_only=args.remote,
        location=args.location,
        exclude_companies=args.exclude,
    )
    ms = (time.perf_counter() - t0) * 1000

    print(f'\n  "{args.query}"')
    filters = []
    if args.remote:
        filters.append("remote only")
    if args.location:
        filters.append(f"location~{args.location}")
    if args.exclude:
        filters.append(f"excluding {', '.join(args.exclude)}")
    print(f"  filters: {' | '.join(filters) if filters else 'none'}")
    print(f"  {len(rows)} results | search {ms:.0f} ms | "
          f"embedding {embed_ms:.0f} ms (incl. model load on first call)\n")

    for i, r in enumerate(rows, 1):
        print(f"  {i:>2}. {r['similarity']:.3f}  {r['company']} - {r['title'][:52]}")
        print(f"          {r['location'][:56]}  [{r['source']}]")


if __name__ == "__main__":
    main()
