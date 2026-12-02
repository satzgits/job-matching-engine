"""Phase 3 tests. These need the database loaded (python -m app.load)."""
import pytest

from app.db import connect
from app.embed import embed_query
from app.retrieve import recall, recall_with_vector

QUERY = "backend engineer working with Python and databases"


@pytest.fixture(scope="module")
def conn():
    with connect() as c:
        with c.cursor() as cur:
            cur.execute("SELECT count(*) FROM jobs WHERE is_active AND embedding IS NOT NULL")
            if cur.fetchone()[0] < 100:
                pytest.skip("database not loaded - run: python -m app.load")
        yield c


@pytest.fixture(scope="module")
def vec():
    return embed_query(QUERY)


class TestShape:
    def test_returns_requested_count(self, vec, conn):
        assert len(recall_with_vector(vec, k=7, conn=conn)) == 7

    def test_k_is_filled_even_with_a_hard_filter(self, vec, conn):
        # Regression: HNSW post-filters, so this returned 24/50 until
        # hnsw.iterative_scan was enabled.
        assert len(recall_with_vector(vec, k=50, remote_only=True, conn=conn)) == 50

    def test_has_every_field_phase_4_needs(self, vec, conn):
        row = recall_with_vector(vec, k=1, conn=conn)[0]
        assert {"id", "external_id", "title", "company", "location",
                "url", "source", "snippet", "similarity"} <= set(row)

    def test_ordered_by_similarity_descending(self, vec, conn):
        rows = recall_with_vector(vec, k=20, conn=conn)
        assert all(rows[i]["similarity"] >= rows[i + 1]["similarity"]
                   for i in range(len(rows) - 1))

    def test_similarity_is_a_fraction(self, vec, conn):
        for r in recall_with_vector(vec, k=20, conn=conn):
            assert -1.0 <= r["similarity"] <= 1.0


class TestHardFilters:
    """A hard filter is a RULE. Nothing it excludes may ever appear."""

    def test_remote_only_excludes_non_remote(self, vec, conn):
        rows = recall_with_vector(vec, k=50, remote_only=True, conn=conn)
        assert all("remote" in r["location"].lower() for r in rows)

    def test_location_filter(self, vec, conn):
        rows = recall_with_vector(vec, k=30, location="India", conn=conn)
        assert rows and all("india" in r["location"].lower() for r in rows)

    def test_exclude_companies(self, vec, conn):
        rows = recall_with_vector(vec, k=50,
                                  exclude_companies=["OpenAI", "Anthropic"], conn=conn)
        assert all(r["company"] not in {"OpenAI", "Anthropic"} for r in rows)

    def test_source_filter(self, vec, conn):
        rows = recall_with_vector(vec, k=30, sources=["greenhouse"], conn=conn)
        assert rows and all(r["source"] == "greenhouse" for r in rows)

    def test_filters_compose(self, vec, conn):
        rows = recall_with_vector(vec, k=50, remote_only=True,
                                  exclude_companies=["OpenAI"], conn=conn)
        assert all("remote" in r["location"].lower() and r["company"] != "OpenAI"
                   for r in rows)

    def test_impossible_filter_returns_empty_not_error(self, vec, conn):
        rows = recall_with_vector(vec, k=10,
                                  companies=["NoSuchCompanyExists"], conn=conn)
        assert rows == []


class TestRelevance:
    def test_finds_topically_right_jobs(self, conn):
        rows = recall("machine learning engineer, LLMs and evaluation",
                      k=10, conn=conn)
        blob = " ".join(f"{r['title']} {r['snippet']}" for r in rows).lower()
        assert any(t in blob for t in ("machine learning", "ml", "llm", "ai"))

    def test_different_queries_give_different_results(self, conn):
        a = {r["id"] for r in recall("backend engineer Python", k=10, conn=conn)}
        b = {r["id"] for r in recall("graphic designer brand identity", k=10, conn=conn)}
        assert a != b
