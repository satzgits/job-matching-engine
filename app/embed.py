"""Phase 2 - turn job text into 384-dimension vectors.

Runs all-MiniLM-L6-v2 through ONNX Runtime (via fastembed) rather than
PyTorch. Same weights, same output - verified at cosine 1.000000 against
the vectors already stored in the database - but roughly 150 MB of RAM
instead of ~500 MB, which is the difference between fitting a 512 MB free
tier and being OOM-killed on boot.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from app.config import settings

# MiniLM-L6-v2 has max_seq_length=256 tokens (~1000 chars). Anything past
# that is silently DISCARDED by the tokeniser, so there is no point feeding
# it a 6,000-character description. We build a deliberate, front-loaded
# string instead and let the title and location carry real weight.
DESCRIPTION_BUDGET = 1200


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=settings().embed_model)


def job_text(job: dict) -> str:
    """The exact string that gets embedded.

    Order matters: the model truncates from the END, so the most
    identifying fields go first.
    """
    return (
        f"{job['title']}. "
        f"Company: {job['company']}. "
        f"Location: {job['location']}. "
        f"{job['description'][:DESCRIPTION_BUDGET]}"
    )


def _normalise(v: np.ndarray) -> np.ndarray:
    """Force unit length.

    pgvector's cosine operator assumes it, and the stored vectors were
    written with normalize_embeddings=True. Explicit here so a change in
    the backend's default can never silently break distances.
    """
    n = np.linalg.norm(v)
    return v / n if n else v


def embed_texts(texts: list[str], batch_size: int = 64, progress: bool = False):
    """Embed a list of strings -> array of 384-float unit vectors."""
    if not texts:
        return np.zeros((0, settings().embed_dim), dtype="float32")
    out = list(_model().embed(texts, batch_size=batch_size))
    return np.vstack([_normalise(np.asarray(v, dtype="float32")) for v in out])


def embed_query(text: str) -> np.ndarray:
    """Embed a single search query.

    Must use the same model and the same normalisation as the jobs, or the
    distances are meaningless.
    """
    return embed_texts([text])[0]
