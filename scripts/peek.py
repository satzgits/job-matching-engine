"""Show the complete state of the database in one command.

    python scripts/peek.py

Answers: is the DB up, what is in it, how big is it, and what is missing.
Safe to run any time - it only reads.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings          # noqa: E402
from app.db import connect               # noqa: E402

BAR = "=" * 68


def section(t):
    print(f"\n{BAR}\n  {t}\n{BAR}")


def main():
    s = settings()
    section("CONNECTION")
    # Never print the password.
    safe = s.database_url
    if "@" in safe:
        safe = safe.split("://")[0] + "://***@" + safe.split("@", 1)[1]
    print(f"  DATABASE_URL : {safe}")
    print(f"  embed model  : {s.embed_model}")
    print(f"  dims         : {s.embed_dim}   recall_k={s.recall_k}  rerank_k={s.rerank_k}")

    try:
        conn = connect()
    except Exception as e:
        print(f"\n  CANNOT CONNECT: {type(e).__name__}: {e}")
        print("\n  Fix: docker compose up -d   (then wait for 'healthy')")
        return 1

    with conn, conn.cursor() as cur:
        section("SERVER")
        cur.execute("SELECT version()")
        print(f"  {cur.fetchone()[0].split(',')[0]}")
        cur.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
        row = cur.fetchone()
        print(f"  pgvector     : {row[0] if row else 'NOT INSTALLED'}")
        cur.execute("SELECT current_database(), current_user, inet_server_port()")
        db, user, port = cur.fetchone()
        print(f"  database     : {db}   user: {user}   container port: {port}")

        section("TABLE: jobs")
        cur.execute("SELECT to_regclass('public.jobs')")
        if cur.fetchone()[0] is None:
            print("  TABLE MISSING. Fix: python -m app.db")
            return 1

        cur.execute("""
            SELECT count(*),
                   count(*) FILTER (WHERE is_active),
                   count(embedding),
                   count(*) FILTER (WHERE embedding IS NULL)
            FROM jobs
        """)
        total, active, embedded, missing = cur.fetchone()
        print(f"  total rows       : {total}")
        print(f"  active           : {active}")
        print(f"  with embedding   : {embedded}")
        print(f"  without embedding: {missing}")

        cur.execute("""
            SELECT pg_size_pretty(pg_total_relation_size('jobs')),
                   pg_size_pretty(pg_database_size(current_database()))
        """)
        tbl, dbsize = cur.fetchone()
        print(f"  table on disk    : {tbl}   (whole database: {dbsize})")

        if total == 0:
            print("\n  Table is EMPTY - this is expected after Phase 1.")
            print("  Phase 1 only fetches and returns dicts; it does not write.")
            print("  Phase 2 (app/load.py) is what fills this table.")
            print("\n  See what Phase 1 would load:  python -m app.ingest")
        else:
            section("BY SOURCE")
            cur.execute("""
                SELECT source, count(*), count(embedding)
                FROM jobs GROUP BY source ORDER BY count(*) DESC
            """)
            print(f"  {'source':<14}{'rows':>8}{'embedded':>10}")
            for src, n, e in cur.fetchall():
                print(f"  {src:<14}{n:>8}{e:>10}")

            section("TOP COMPANIES")
            cur.execute("""
                SELECT company, count(*) FROM jobs
                GROUP BY company ORDER BY count(*) DESC LIMIT 8
            """)
            for c, n in cur.fetchall():
                print(f"  {c:<26}{n:>6}")

            section("NEWEST 5 ROWS")
            cur.execute("""
                SELECT company, title, location, source,
                       (embedding IS NOT NULL) AS has_vec,
                       length(description)
                FROM jobs ORDER BY first_seen_at DESC, id DESC LIMIT 5
            """)
            for c, t, loc, src, vec, dlen in cur.fetchall():
                flag = "vec" if vec else "NO-VEC"
                print(f"  [{src:<10}] {c} - {t[:46]}")
                print(f"               {loc[:44]} | {dlen} chars | {flag}")

            cur.execute("SELECT last_seen_at FROM jobs ORDER BY last_seen_at DESC LIMIT 1")
            r = cur.fetchone()
            if r:
                print(f"\n  most recent last_seen_at: {r[0]}")

        section("INDEXES")
        cur.execute("""
            SELECT indexname, pg_size_pretty(pg_relation_size(indexname::regclass))
            FROM pg_indexes WHERE tablename='jobs' ORDER BY indexname
        """)
        for name, size in cur.fetchall():
            kind = "  <- vector (HNSW)" if "embedding" in name else ""
            print(f"  {name:<26}{size:>10}{kind}")

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
