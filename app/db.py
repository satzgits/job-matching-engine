"""Database connection + schema.

Why a vector column lives in Postgres rather than a separate vector DB:
one store means one transaction, one backup, and hard SQL filters
(location, is_active) apply in the *same* query as the similarity search.
"""
import psycopg
from pgvector.psycopg import register_vector

from app.config import settings

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS jobs (
    id            SERIAL PRIMARY KEY,
    external_id   TEXT UNIQUE NOT NULL,   -- stable id from the source board
    fingerprint   TEXT NOT NULL,          -- title+company+location hash, for dedup
    title         TEXT NOT NULL,
    company       TEXT,
    location      TEXT,
    description   TEXT,
    url           TEXT,
    source        TEXT,                   -- greenhouse | ashby | remoteok | ...
    content_hash  TEXT,                   -- changes only when the text changes
    embedding     vector(384),
    is_active     BOOLEAN DEFAULT TRUE,   -- soft expiry, not DELETE
    first_seen_at TIMESTAMPTZ DEFAULT NOW(),
    last_seen_at  TIMESTAMPTZ DEFAULT NOW()
);

-- HNSW (not IVFFlat): no training step, so a daily-changing index
-- never goes stale.
CREATE INDEX IF NOT EXISTS jobs_embedding_idx
    ON jobs USING hnsw (embedding vector_cosine_ops);

-- Supports the hard filters that run alongside the vector search.
CREATE INDEX IF NOT EXISTS jobs_active_idx   ON jobs (is_active);
CREATE INDEX IF NOT EXISTS jobs_company_idx  ON jobs (company);
CREATE INDEX IF NOT EXISTS jobs_fp_idx       ON jobs (fingerprint);

-- Phase 8: agent conversation memory.
-- In Postgres, not a Python dict: a dict lives in RAM and dies with the
-- process, and a free-tier container restarts often. Turn 3 has to know
-- what happened in turn 1 or it is not an agent, just a chatbot.
CREATE TABLE IF NOT EXISTS conversations (
    id         BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,          -- ties messages into one conversation
    role       TEXT NOT NULL,          -- user | assistant | tool
    content    TEXT NOT NULL,
    tool_name  TEXT,                   -- which tool, when role='tool'
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS conv_session_idx
    ON conversations (session_id, id);
"""


def connect(register: bool = True) -> psycopg.Connection:
    """Open a connection.

    `register=False` is needed before the extension exists: psycopg can only
    learn the `vector` type by looking it up in the database, so registering
    on a fresh database raises "vector type not found". init_schema() creates
    the extension first, then every later connection registers normally.
    """
    url = settings().database_url
    kw = {}
    # Neon's pooled endpoint (-pooler in the host) runs PgBouncer in
    # transaction mode: a connection is handed to a different backend
    # between statements, so a statement prepared on one is missing on the
    # next and psycopg fails with "prepared statement does not exist".
    # psycopg3 auto-prepares after the fifth execution, which means a short
    # script works and a long upsert dies halfway - the worst failure to
    # debug. Disabling the prepare cache costs a little speed and makes the
    # pooled endpoint safe to use for bulk writes.
    if "-pooler" in url:
        kw["prepare_threshold"] = None
    conn = psycopg.connect(url, **kw)
    if register:
        register_vector(conn)
    return conn


def init_schema() -> None:
    with connect(register=False) as conn, conn.cursor() as cur:
        cur.execute(SCHEMA)
        conn.commit()


if __name__ == "__main__":
    init_schema()
    print("schema ready")
