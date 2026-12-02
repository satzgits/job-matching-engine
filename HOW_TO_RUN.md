# How to run this project

## The one thing that will trip you up

There are two `.venv` folders on your machine. **Only one works for this project.**

| Path | Use it? |
|---|---|
| `C:\Users\gayat\Desktop\MLdl\.venv` | ❌ **NO.** Missing psycopg, pgvector, sentence-transformers |
| `...\Elip🔥\job-matching-engine\.venv` | ✅ **YES.** This one |

Symptom of getting it wrong: `ModuleNotFoundError: No module named 'psycopg'`.

## Every session starts like this

Open **Command Prompt** (cmd) or the VS Code terminal — either is fine:

```bat
cd "C:\Users\gayat\Desktop\MLdl\Intrsps\Campus_rec\Elip🔥\job-matching-engine"
.venv\Scripts\activate
set PYTHONIOENCODING=utf-8
```

Your prompt should now read `(.venv)` **and** you must be inside
`job-matching-engine`. Both matter: `python -m app.ingest` only works from the
project root, because that is where the `app` package lives.

`PYTHONIOENCODING=utf-8` is needed because the 🔥 in the folder name breaks
Windows' legacy console encoding when Python prints the path.

## Do I need WSL? Do I need to install Postgres?

**No to both.**

- Your `docker exec -it jme-db psql ...` worked in plain cmd. That is all you
  need. Docker Desktop uses WSL 2 internally, but you never touch it.
- **Do not install Postgres for Windows.** The container already *is* your
  Postgres. A second one would fight for ports and you would never be sure
  which database you were looking at.

## Commands

### Is the database up?

```bat
docker compose ps
```

Want `jme-db` with status `Up ... (healthy)`. If it is missing or unhealthy:

```bat
docker compose up -d
```

### Browse the database in your browser  ← click this

```
http://localhost:8080
```

Adminer, a database UI, runs alongside Postgres. Log in with:

| Field | Value |
|---|---|
| System | PostgreSQL |
| Server | `db` |
| Username | `jobs` |
| Password | `jobs` |
| Database | `jobs` |

Click **jobs** -> **select** to page through the rows, sort by column and run
SQL in a textbox. This is the easiest way to actually *see* the postings.

Adminer is a local development convenience and is never deployed.

### See everything in the database at once  ← the useful one

```bat
python scripts\peek.py
```

Prints the server version, pgvector version, row counts, how many rows have
embeddings, table size on disk, per-source breakdown, top companies, the
newest rows and every index. Read-only.

### Is the environment correctly set up?

```bat
python scripts\verify_setup.py
```

Eight checks. Must say `ALL CHECKS PASSED`.

### Open a SQL prompt inside the container

```bat
docker exec -it jme-db psql -U jobs -d jobs
```

Then:

| Command | Shows |
|---|---|
| `\dt` | tables |
| `\d jobs` | every column and index of `jobs` |
| `\dx` | installed extensions (pgvector should be listed) |
| `SELECT count(*) FROM jobs;` | how many jobs are loaded |
| `SELECT company, title FROM jobs LIMIT 5;` | a peek at the data |
| `\q` | quit |

Semicolons matter in SQL. Backslash commands don't take one.

### Run Phase 1 (fetch jobs — does not touch the database)

```bat
python -m app.ingest
python -m app.ingest --json docs\sample_jobs.json
python -m app.ingest --source ashby
```

### Run Phase 2 (fetch -> embed -> write to the database)

```bat
python -m app.load --dry-run    :: report what would change, write nothing
python -m app.load              :: actually embed and upsert
```

First run embeds everything (~5 min on CPU). Every run after that embeds
only the postings whose text changed, so it finishes in ~17 seconds.

### Search by meaning (Phase 3)

```bat
python -m app.retrieve "remote backend engineer, Python"
python -m app.retrieve "LLM agents and evals" -k 10 --remote
python -m app.retrieve "software intern" --location India
python -m app.retrieve "data engineer" --exclude OpenAI Anthropic
python -m app.retrieve "backend engineer" --explain     :: show the query plan
```

### Phase 4 - LLM re-rank

Needs a free Groq key from https://console.groq.com -> API Keys. Put it in
`.env`:

```
GROQ_API_KEY=gsk_...
```

Never commit `.env`. It is gitignored; keep it that way.

Without a key the re-ranker still works - it degrades to Stage 1 order with
`verified=False` instead of erroring. All 22 Phase 4 tests pass with no key,
because the LLM is injected.

### Phase 5 - run the web app

```bat
python -m uvicorn app.main:app --reload
```

Then open **http://localhost:8000**

| URL | What it is |
|---|---|
| `/` | the search page |
| `/health` | real health check - touches the database |
| `/api/stats` | index size, sources, searches left today |
| `/docs` | auto-generated API docs (FastAPI) |

**Rate limits are deliberate:** 5 searches per visitor per hour, 30 per day
across everyone. The Groq free tier allows about 34 searches a day in
total, so without the global cap one person could drain the quota and
break the demo for everybody.

### Phase 6 - run everything in Docker

```bat
docker compose up -d --build
```

Brings up three containers: `jme-db` (Postgres+pgvector), `jme-app` (the
API, built from the Dockerfile) and `jme-adminer`. The app waits for the
database to report healthy before it starts.

| | |
|---|---|
| App | http://localhost:8000 |
| Adminer | http://localhost:8080 |

```bat
docker compose logs -f app     :: follow the app's logs
docker compose ps              :: health of each container
docker compose down            :: stop (data kept)
```

Running the app in Docker and running `uvicorn` directly both work. Use
uvicorn with `--reload` while editing; use Docker to check the thing you
are about to deploy actually boots.

### Run the tests

```bat
python -m pytest tests\ -q
```

## Where the data physically lives

```
  your code            the container              the bytes
  app/*.py   ---->   jme-db (Postgres 16)  ---->  docker volume
  localhost:5433        pgvector 0.8.7            job-matching-engine_jme_pgdata
                                                  (46.6 MB)
                                                        |
                                                  sealed inside
                                                        v
                        C:\Users\gayat\AppData\Local\Docker\wsl\disk\
                                        docker_data.vhdx
```

**Nothing is stored in the project folder.** `docker volume inspect` reports
`/var/lib/docker/volumes/...`, but that path is inside Docker's Linux VM — it
does not exist on Windows and you cannot browse it in Explorer. Use
`scripts/peek.py` or `psql` to look at the data.

### Useful volume commands

```bat
docker volume ls                                       :: list volumes
docker volume inspect job-matching-engine_jme_pgdata   :: details
```

### Stopping and restarting

```bat
docker compose stop     :: pause the DB, data kept
docker compose down     :: remove container, data STILL kept (named volume)
docker compose up -d    :: start again, reattaches the same data
```

> ⚠️ `docker compose down -v` **deletes the data volume.** The `-v` is the
> difference between pausing and erasing. After that you must re-run
> `python -m app.db` to recreate the schema.

## Current state

Phases 0, 1 and 2 are complete.

| | |
|---|---|
| Rows in `jobs` | **4,297**, all with 384-d vectors, all active |
| Table on disk | 62 MB (database 69 MB) |
| Sources | ashby 2145 · greenhouse 1759 · arbeitnow 293 · remoteok 100 |
| Companies | 225 |
| First load | 291 s of embedding |
| Second load | **8.7 s** — only 1 changed posting needed re-embedding |
| Vector search | 5-13 ms per query (warm), full 50/50 under every filter |

Phase 4 done: `rerank()` sends the 50 to an LLM and returns an ordered
top-k with a reason each, behind four guards (JSON mode, Pydantic, retry,
hallucinated-ID filter) and a vector-only fallback.

Verified live against Groq on 2026-12-02 with `openai/gpt-oss-120b`:

| | |
|---|---|
| Prompt tokens | 4,361 |
| Completion tokens | 1,463 |
| **Total per search** | **5,824** (73% of the 8,000 TPM free ceiling) |
| Groq latency | 3.8 s |
| Stage 2 end to end | 4.5 s |
| Daily ceiling | ~34 searches (200,000 TPD / 5,824) |

Phase 5 done: FastAPI with `/`, `/health`, `/api/search`, `/api/stats`,
per-IP and global rate limiting, and the embedding model warmed at startup
(stage 1 was 7,629 ms on the first cold request; warm it is ~30 ms).

Phase 6 done. `docker compose up -d --build` runs the whole stack; the app
waits for the database to report healthy first.

| | |
|---|---|
| Image size | 2.26 GB |
| Model baked in | 183 MB, loads offline |
| Boot to healthy | ~20 s (includes the model warm-up) |
| Containerised search | stage 1 39.6 ms, stage 2 3.0 s, verified=True |
| `.env` inside the image | **no** - the key is injected at run time |

Next: Phase 7 - deploy to a public URL (Neon for Postgres, Hugging Face
Spaces for the app).
