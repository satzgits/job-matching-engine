"""Phase 0 acceptance check. Run this before writing any Phase 1 code.

    python scripts/verify_setup.py

Passing means: deps importable, Postgres reachable, pgvector installed,
schema created, and a 384-dim vector round-trips through the DB.
"""
import sys
from pathlib import Path

# Make the project root importable so `app.*` resolves when run as
# `python scripts/verify_setup.py` from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ok = True


def check(label: str, fn):
    global ok
    try:
        detail = fn()
        print(f"  PASS  {label}" + (f"  ({detail})" if detail else ""))
    except Exception as e:
        ok = False
        print(f"  FAIL  {label}\n          {type(e).__name__}: {e}")


print("Phase 0 verification\n")

check("python >= 3.11", lambda: (_ for _ in ()).throw(RuntimeError(f"got {sys.version_info[:2]}"))
      if sys.version_info < (3, 11) else f"{sys.version_info.major}.{sys.version_info.minor}")

def _imports():
    import fastapi, psycopg, pgvector, httpx, pydantic  # noqa: F401
    return "fastapi, psycopg, pgvector, httpx, pydantic"
check("core deps import", _imports)

def _config():
    from app.config import settings
    s = settings()
    return f"db={s.database_url.rsplit('@', 1)[-1]}, dim={s.embed_dim}"
check("config loads", _config)

def _pg():
    from app.db import connect
    with connect() as c, c.cursor() as cur:
        cur.execute("SELECT version()")
        return cur.fetchone()[0].split(",")[0]
check("postgres reachable", _pg)

def _vector_ext():
    from app.db import connect
    with connect() as c, c.cursor() as cur:
        cur.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
        row = cur.fetchone()
        if not row:
            raise RuntimeError("pgvector not installed - run: python -m app.db")
        return f"pgvector {row[0]}"
check("pgvector extension", _vector_ext)

def _schema():
    from app.db import connect
    with connect() as c, c.cursor() as cur:
        cur.execute("SELECT to_regclass('public.jobs')")
        if cur.fetchone()[0] is None:
            raise RuntimeError("jobs table missing - run: python -m app.db")
        cur.execute("SELECT count(*) FROM jobs")
        return f"jobs table present, {cur.fetchone()[0]} rows"
check("schema present", _schema)

def _roundtrip():
    import numpy as np
    from app.db import connect
    v = np.random.rand(384).astype("float32")
    with connect() as c, c.cursor() as cur:
        cur.execute("SELECT %s::vector(384) <=> %s::vector(384)", (v, v))
        d = cur.fetchone()[0]
        if abs(d) > 1e-6:
            raise RuntimeError(f"self-distance should be ~0, got {d}")
        return "cosine self-distance ~0"
check("384-dim vector round-trip", _roundtrip)

def _embed():
    from sentence_transformers import SentenceTransformer
    from app.config import settings
    m = SentenceTransformer(settings().embed_model)   # cached after first run
    v = m.encode(["backend engineer python postgres"], normalize_embeddings=True)
    if v.shape[1] != settings().embed_dim:
        raise RuntimeError(f"model gives {v.shape[1]} dims, schema expects {settings().embed_dim}")
    return f"MiniLM {v.shape[1]}-d, normalised"
check("embedding model (Phase 2)", _embed)

print("\n" + ("ALL CHECKS PASSED - Phase 0 done, start Phase 1." if ok
              else "SOME CHECKS FAILED - see above."))
sys.exit(0 if ok else 1)
