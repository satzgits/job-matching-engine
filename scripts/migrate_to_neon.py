"""Copy the local jobs table, vectors included, up to Neon.

    python scripts/migrate_to_neon.py            # dry run: compare both ends
    python scripts/migrate_to_neon.py --apply    # create schema and copy

Re-runnable: rows are upserted on external_id, so a second run updates
rather than duplicating.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psycopg
from dotenv import dotenv_values
from pgvector.psycopg import register_vector

from app.db import SCHEMA, connect as connect_local

BATCH = 500
COLS = ("external_id fingerprint title company location description url "
        "source content_hash embedding is_active first_seen_at last_seen_at").split()

INSERT = f"""
INSERT INTO jobs ({', '.join(COLS)})
VALUES ({', '.join(['%s'] * len(COLS))})
ON CONFLICT (external_id) DO UPDATE SET
  {', '.join(f'{c} = EXCLUDED.{c}' for c in COLS if c != 'external_id')}
"""


def neon_url(pooled: bool) -> str:
    url = dotenv_values(".env").get("NEON_DATABASE_URL", "")
    if not url:
        sys.exit("NEON_DATABASE_URL missing from .env")
    # The app uses the -pooler endpoint (many short connections). Bulk
    # loading and DDL are better on the DIRECT endpoint: the pooler runs
    # transaction-mode pooling, which is hostile to long transactions and
    # to CREATE INDEX.
    return url if pooled else url.replace("-pooler", "", 1)


def connect_neon(pooled: bool = False) -> psycopg.Connection:
    # prepare_threshold=None: psycopg3 prepares statements by default,
    # which transaction-mode poolers do not reliably support.
    conn = psycopg.connect(neon_url(pooled), connect_timeout=30,
                           prepare_threshold=None)
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        pass  # extension not created yet; fine on the first run
    return conn


def counts(conn) -> tuple[int, int]:
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass('public.jobs')")
        if cur.fetchone()[0] is None:
            return (-1, -1)
        cur.execute("SELECT count(*), count(embedding) FROM jobs")
        return cur.fetchone()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="actually write")
    args = ap.parse_args()

    with connect_local() as local:
        lt, le = counts(local)
    print(f"  LOCAL : {lt} rows, {le} with vectors")

    with connect_neon() as neon:
        nt, ne = counts(neon)
    print(f"  NEON  : " + ("no jobs table yet" if nt < 0
                           else f"{nt} rows, {ne} with vectors"))

    if not args.apply:
        print("\n  dry run - nothing written. Re-run with --apply")
        return

    # --- schema ---------------------------------------------------------
    print("\n  creating extension + schema on Neon...")
    with connect_neon() as neon, neon.cursor() as cur:
        cur.execute(SCHEMA)
        neon.commit()
    print("  schema ready")

    # --- copy -----------------------------------------------------------
    t0 = time.perf_counter()
    done = 0
    with connect_local() as local, connect_neon() as neon:
        with local.cursor(name="src") as src, neon.cursor() as dst:
            src.itersize = BATCH
            src.execute(f"SELECT {', '.join(COLS)} FROM jobs ORDER BY id")
            while True:
                rows = src.fetchmany(BATCH)
                if not rows:
                    break
                dst.executemany(INSERT, rows)
                neon.commit()
                done += len(rows)
                print(f"    {done}/{lt} rows…", flush=True)
    dt = time.perf_counter() - t0
    print(f"  copied {done} rows in {dt:.1f}s ({done / max(dt, 1e-9):.0f}/s)")

    # --- verify ---------------------------------------------------------
    with connect_neon() as neon:
        nt, ne = counts(neon)
        with neon.cursor() as cur:
            cur.execute("SELECT count(DISTINCT company) FROM jobs")
            comp = cur.fetchone()[0]
            cur.execute("SELECT source, count(*) FROM jobs GROUP BY source ORDER BY 2 DESC")
            by_src = cur.fetchall()
            cur.execute("""SELECT pg_size_pretty(pg_total_relation_size('jobs')),
                                  pg_size_pretty(pg_database_size(current_database()))""")
            tbl, db = cur.fetchone()
    print(f"\n  NEON NOW: {nt} rows, {ne} with vectors, {comp} companies")
    for s, n in by_src:
        print(f"    {s:<12}{n:>6}")
    print(f"  table {tbl} / database {db}")
    print("\n  MATCH" if (nt, ne) == (lt, le) else "\n  MISMATCH - investigate")


if __name__ == "__main__":
    main()
