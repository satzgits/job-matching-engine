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

Phase 0 and Phase 1 are complete. The `jobs` table exists with all 14 columns
and 6 indexes, and is **empty — which is correct.** Phase 1 only fetches and
returns dicts; Phase 2 (`app/load.py`) is what writes rows.
