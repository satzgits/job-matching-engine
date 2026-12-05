"""Phase 2 - ingest -> embed -> upsert into Postgres.

The point of this module is what it does NOT do: it refuses to re-embed a
job whose text has not changed. On the first run every job is new, so
everything is embedded. On every run after that only the handful of edited
postings cost any compute.

    python -m app.load
    python -m app.load --dry-run
"""
from __future__ import annotations

import argparse
import asyncio
import time

from app.db import connect
from app.embed import embed_texts, job_text
from app.ingest import fetch_all

UPSERT = """
INSERT INTO jobs (
    external_id, fingerprint, title, company, location,
    description, url, source, content_hash, embedding,
    is_active, last_seen_at
) VALUES (
    %(external_id)s, %(fingerprint)s, %(title)s, %(company)s, %(location)s,
    %(description)s, %(url)s, %(source)s, %(content_hash)s, %(embedding)s,
    TRUE, NOW()
)
ON CONFLICT (external_id) DO UPDATE SET
    fingerprint  = EXCLUDED.fingerprint,
    title        = EXCLUDED.title,
    company      = EXCLUDED.company,
    location     = EXCLUDED.location,
    description  = EXCLUDED.description,
    url          = EXCLUDED.url,
    source       = EXCLUDED.source,
    content_hash = EXCLUDED.content_hash,
    -- NULL means "text unchanged, keep the vector you already have".
    embedding    = COALESCE(EXCLUDED.embedding, jobs.embedding),
    is_active    = TRUE,
    last_seen_at = NOW()
"""


def _existing_hashes(cur) -> dict[str, str]:
    cur.execute("SELECT external_id, content_hash FROM jobs")
    return dict(cur.fetchall())


def load(jobs: list[dict], dry_run: bool = False) -> dict:
    stats = {
        "fetched": len(jobs),
        "new": 0,
        "changed": 0,
        "unchanged": 0,
        "embedded": 0,
        "deactivated": 0,
    }

    # PHASE 1 - read what we already have, then CLOSE the connection.
    #
    # Embedding ~9,000 postings takes about seven minutes. Doing that inside
    # an open transaction leaves the connection idle-in-transaction for the
    # whole time, and a managed Postgres kills it:
    #
    #   psycopg.OperationalError: consuming input failed: terminating
    #   connection due to idle-in-transaction timeout
    #
    # Local Postgres has no such timeout, so this ran fine for weeks on a
    # laptop and failed the first time it touched the real database - after
    # doing all seven minutes of work, immediately before the write.
    with connect() as conn, conn.cursor() as cur:
        known = _existing_hashes(cur)

    to_embed: list[dict] = []
    for j in jobs:
        prev = known.get(j["external_id"])
        if prev is None:
            stats["new"] += 1
            to_embed.append(j)
        elif prev != j["content_hash"]:
            stats["changed"] += 1
            to_embed.append(j)
        else:
            stats["unchanged"] += 1

    print(f"\n  {stats['new']} new, {stats['changed']} changed, "
          f"{stats['unchanged']} unchanged")
    print(f"  -> embedding {len(to_embed)} of {len(jobs)} "
          f"({100 * len(to_embed) // max(len(jobs), 1)}%)")

    if dry_run:
        print("  dry run: nothing written")
        return stats

    # PHASE 2 - the long CPU-bound part, holding no connection at all.
    vectors: dict[str, list] = {}
    if to_embed:
        t0 = time.perf_counter()
        vecs = embed_texts([job_text(j) for j in to_embed], progress=True)
        dt = time.perf_counter() - t0
        vectors = {j["external_id"]: v for j, v in zip(to_embed, vecs)}
        stats["embedded"] = len(vectors)
        print(f"  embedded {len(vectors)} in {dt:.1f}s "
              f"({len(vectors) / max(dt, 1e-9):.0f}/s)")

    rows = [{**j, "embedding": vectors.get(j["external_id"])} for j in jobs]

    # PHASE 3 - a fresh connection, open only for the write.
    with connect() as conn, conn.cursor() as cur:
        run_start = time.time()
        cur.execute("SELECT NOW()")
        db_now = cur.fetchone()[0]

        t0 = time.perf_counter()
        cur.executemany(UPSERT, rows)
        print(f"  upserted {len(rows)} rows in {time.perf_counter() - t0:.1f}s")

        # Soft expiry, scoped to companies we actually heard from.
        #
        # The naive version - deactivate everything not seen in this run -
        # cost 2,011 postings and 189 of 327 companies in a single refresh,
        # because a handful of boards happened to time out. A board being
        # down is indistinguishable from every one of its jobs being
        # filled, and the naive rule resolves that ambiguity the damaging
        # way: it silently empties the index while the site is live.
        #
        # So a posting is only retired if its employer's board answered
        # THIS run and no longer lists it. If Stripe's board 404s, Stripe's
        # jobs are left exactly as they were.
        seen_companies = sorted({j["company"] for j in jobs if j.get("company")})
        cur.execute(
            "UPDATE jobs SET is_active = FALSE "
            "WHERE is_active AND last_seen_at < %s AND company = ANY(%s)",
            (db_now, seen_companies),
        )
        stats["deactivated"] = cur.rowcount

        # Long-stop, so a board that goes away for good does not leave its
        # postings advertised forever. Two weeks is comfortably longer than
        # any outage worth riding out, and short enough that nobody applies
        # to something long gone.
        cur.execute(
            "UPDATE jobs SET is_active = FALSE "
            "WHERE is_active AND last_seen_at < NOW() - INTERVAL '14 days'",
        )
        stats["expired_14d"] = cur.rowcount
        stats["companies_seen"] = len(seen_companies)

        conn.commit()

    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch, embed and upsert jobs.")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would change, write nothing")
    args = ap.parse_args()

    jobs = asyncio.run(fetch_all())
    stats = load(jobs, dry_run=args.dry_run)

    print("\n  " + "-" * 44)
    for k, v in stats.items():
        print(f"  {k:<14}{v:>8}")

    if not args.dry_run:
        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT count(*), count(embedding), "
                "count(*) FILTER (WHERE is_active) FROM jobs"
            )
            total, embedded, active = cur.fetchone()
        print(f"\n  table now: {total} rows, {embedded} with vectors, {active} active")


if __name__ == "__main__":
    main()
