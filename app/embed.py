"""Phase 2 - turn job text into 384-dimension vectors.

The model is loaded once and cached, because loading it costs seconds and
embedding a batch costs milliseconds.
"""
from __future__ import annotations

from functools import lru_cache

from app.config import settings

# MiniLM-L6-v2 has max_seq_length=256 tokens (~1000 chars). Anything past
# that is silently DISCARDED by the tokeniser, so there is no point feeding
# it a 6,000-character description. We build a deliberate, front-loaded
# string instead and let the title and location carry real weight.
DESCRIPTION_BUDGET = 1200


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings().embed_model)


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


def embed_texts(texts: list[str], batch_size: int = 64, progress: bool = False):
    """Embed a list of strings -> list of 384-float vectors.

    normalize_embeddings=True makes every vector unit length, which is what
    lets pgvector's cosine operator behave predictably.
    """
    if not texts:
        return []
    return _model().encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=progress,
        convert_to_numpy=True,
    )


def embed_query(text: str):
    """Embed a single search query.

    Must use the same model and the same normalisation as the jobs, or the
    distances are meaningless.
    """
    return embed_texts([text])[0]
