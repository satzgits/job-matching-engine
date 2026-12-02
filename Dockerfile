# syntax=docker/dockerfile:1
FROM python:3.12-slim

# PYTHONUNBUFFERED so logs appear immediately in the platform's log viewer
# instead of sitting in a buffer until the process exits.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/opt/models \
    HF_HOME=/opt/models

WORKDIR /app

# ---- dependencies -------------------------------------------------------
# Copied BEFORE the source so this layer is cached. Editing app/main.py
# then rebuilds in seconds instead of re-downloading everything.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---- bake the embedding model into the image ---------------------------
# Otherwise the container downloads it on first boot, which on a free tier
# means the first visitor after every cold start waits for it.
RUN python -c "from fastembed import TextEmbedding; \
TextEmbedding(model_name='sentence-transformers/all-MiniLM-L6-v2').embed(['warm'])" \
 && python -c "import os; print('model cache:', \
sum(os.path.getsize(os.path.join(r,f)) for r,_,fs in os.walk('/opt/models') \
for f in fs)//10**6, 'MB')"

# ---- application --------------------------------------------------------
COPY app ./app

# Run as a non-root user.
RUN useradd --create-home --uid 10001 appuser \
 && chown -R appuser:appuser /app /opt/models
USER appuser

EXPOSE 8000

# JSON form (so Docker does not wrap this in another shell) invoking sh
# explicitly, because PaaS platforms inject $PORT at RUN time and plain
# exec form would pass the literal "${PORT}".
#
# `exec` matters: without it, sh stays PID 1 and uvicorn never receives
# SIGTERM, so the platform kills it after the grace period on every
# redeploy instead of letting it close connections cleanly.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
