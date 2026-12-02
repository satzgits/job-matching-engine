"""Phase 2 tests. The model loads once and is cached across tests."""
import numpy as np

from app.config import settings
from app.embed import DESCRIPTION_BUDGET, embed_query, embed_texts, job_text

JOB = {
    "title": "Backend Engineer",
    "company": "Acme",
    "location": "Remote",
    "description": "We need Python and Postgres. " * 200,
}


class TestJobText:
    def test_title_comes_first(self):
        # The tokeniser truncates from the end, so identifying fields must
        # lead or they get discarded.
        assert job_text(JOB).startswith("Backend Engineer.")

    def test_includes_company_and_location(self):
        t = job_text(JOB)
        assert "Acme" in t and "Remote" in t

    def test_description_is_budgeted(self):
        # Feeding 6,000 chars to a 256-token model wastes the call.
        assert len(job_text(JOB)) <= 100 + DESCRIPTION_BUDGET


class TestEmbedding:
    def test_dimension_matches_schema(self):
        v = embed_query("python backend")
        assert v.shape == (settings().embed_dim,)

    def test_vectors_are_normalised(self):
        # pgvector's cosine operator relies on this.
        v = embed_query("python backend")
        assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5

    def test_empty_input_returns_empty(self):
        assert len(embed_texts([])) == 0

    def test_similar_text_scores_higher_than_unrelated(self):
        a = embed_query("backend engineer writing Python APIs")
        b = embed_query("python developer building web services")
        c = embed_query("pastry chef in a bakery")
        assert float(a @ b) > float(a @ c)

    def test_deterministic(self):
        assert np.allclose(embed_query("same text"), embed_query("same text"))
