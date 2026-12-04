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


# ---------------------------------------------------------------------------
# Collapsing location variants. Pure logic - no database.
# ---------------------------------------------------------------------------
from app.retrieve import clean_title, collapse_variants  # noqa: E402


def row(i, company, title, location, sim=0.9):
    return {"id": i, "company": company, "title": title, "location": location,
            "similarity": sim, "url": f"u{i}", "source": "greenhouse",
            "snippet": ""}


class TestCleanTitle:
    def test_strips_a_trailing_parenthetical(self):
        assert clean_title("SWE Intern, Backend (Summer 2027 - Toronto)",
                           "Toronto, Canada") == "SWE Intern, Backend"

    def test_strips_stacked_tags(self):
        # The dash segment has to go before the parenthetical is even last.
        assert clean_title("Software Engineering Intern (2027 Start) - Belgrade",
                           "Belgrade, Serbia") == "Software Engineering Intern"

    def test_keeps_a_dash_that_is_not_a_location(self):
        # The thing that makes this safe: "Backend" is not in "Remote".
        assert clean_title("Engineer - Backend", "Remote") == "Engineer - Backend"
        assert clean_title("Software Engineer - New Grad",
                           "London, United Kingdom") == "Software Engineer - New Grad"

    def test_never_returns_empty(self):
        assert clean_title("(Remote)", "Remote") == "(Remote)"

    def test_handles_missing_input(self):
        assert clean_title("", "") == ""
        assert clean_title(None, None) == ""


class TestCollapseVariants:
    def test_same_role_different_cities_becomes_one(self):
        out = collapse_variants([
            row(1, "Datadog", "Software Engineering Intern", "Madrid, Spain"),
            row(2, "Datadog", "Software Engineering Intern", "Paris, France"),
        ])
        assert len(out) == 1
        assert out[0]["other_locations"] == ["Paris, France"]

    def test_the_best_ranked_row_survives(self):
        """Rows arrive in similarity order, so the first one seen is the
        closest match and is the one that must be kept."""
        out = collapse_variants([
            row(1, "Datadog", "SWE Intern", "Madrid, Spain", sim=0.91),
            row(2, "Datadog", "SWE Intern", "Paris, France", sim=0.70),
        ])
        assert out[0]["id"] == 1 and out[0]["similarity"] == 0.91

    def test_different_companies_never_merge(self):
        out = collapse_variants([
            row(1, "Datadog", "SWE Intern", "Madrid, Spain"),
            row(2, "Stripe", "SWE Intern", "Madrid, Spain"),
        ])
        assert len(out) == 2

    def test_genuinely_different_roles_never_merge(self):
        out = collapse_variants([
            row(1, "Stripe", "Backend Engineer", "Remote"),
            row(2, "Stripe", "Frontend Engineer", "Remote"),
        ])
        assert len(out) == 2

    def test_limit_caps_distinct_roles_not_input_rows(self):
        rows = [row(i, "Co", f"Role {i}", "Remote") for i in range(10)]
        assert len(collapse_variants(rows, limit=3)) == 3

    def test_locations_still_merge_past_the_limit(self):
        """A city beyond the cut-off must still attach to its role rather
        than vanish, or the "+3" count would under-report."""
        rows = [row(0, "Co", "Role A", "Madrid, Spain"),
                row(1, "Co", "Role B", "Remote"),
                row(2, "Co", "Role A", "Paris, France")]
        out = collapse_variants(rows, limit=2)
        assert len(out) == 2
        assert out[0]["other_locations"] == ["Paris, France"]

    def test_duplicate_location_is_not_listed_twice(self):
        out = collapse_variants([
            row(1, "Co", "Role", "Remote"),
            row(2, "Co", "Role", "Remote"),
        ])
        assert out[0]["other_locations"] == []

    def test_merged_title_loses_its_city(self):
        out = collapse_variants([
            row(1, "Databricks", "SWE Intern (2027 Start) - Belgrade",
                "Belgrade, Serbia"),
            row(2, "Databricks", "SWE Intern (2027 Start) - London",
                "London, United Kingdom"),
        ])
        assert out[0]["title"] == "SWE Intern"

    def test_an_unmerged_title_is_left_alone(self):
        out = collapse_variants([row(1, "Co", "SWE Intern - Belgrade",
                                     "Belgrade, Serbia")])
        assert out[0]["title"] == "SWE Intern - Belgrade"

    def test_input_rows_are_not_mutated(self):
        rows = [row(1, "Co", "Role", "Madrid"), row(2, "Co", "Role", "Paris")]
        collapse_variants(rows)
        assert "other_locations" not in rows[0]


from app.retrieve import diversify  # noqa: E402


class TestDiversify:
    """One employer must not own the shortlist.

    Companies reuse boilerplate across postings, so without a cap their
    listings cluster at the same distance from any query. Measured before
    this existed: Anyscale held 18 of 50 slots on an ML query.
    """

    def test_caps_one_company(self):
        rows = [row(i, "OpenAI", f"Role {i}", "SF") for i in range(10)]
        rows += [row(100 + i, "Stripe", f"Role {i}", "SF") for i in range(10)]
        out = diversify(rows, per_company=3, limit=6)
        assert sum(1 for r in out if r["company"] == "OpenAI") == 3

    def test_keeps_each_company_s_best_matches(self):
        """Rows arrive in similarity order, so the cap must keep the first
        ones seen, not an arbitrary three."""
        rows = [row(i, "OpenAI", f"Role {i}", "SF", sim=1.0 - i / 100)
                for i in range(10)]
        out = diversify(rows, per_company=3)
        assert [r["id"] for r in out[:3]] == [0, 1, 2]

    def test_more_companies_survive_the_cap(self):
        rows = []
        for c in ("A", "B", "C", "D"):
            rows += [row(len(rows) + j, c, f"{c}{j}", "SF") for j in range(5)]
        assert len({r["company"] for r in diversify(rows, 2, limit=8)}) == 4

    def test_relaxes_rather_than_returning_a_short_list(self):
        """Recall is Stage 1's whole job. If there are not enough distinct
        companies, a thin shortlist is worse than a repetitive one."""
        rows = [row(i, "OnlyCo", f"Role {i}", "SF") for i in range(20)]
        assert len(diversify(rows, per_company=3, limit=10)) == 10

    def test_backfill_preserves_similarity_order(self):
        rows = [row(i, "OnlyCo", f"Role {i}", "SF") for i in range(6)]
        out = diversify(rows, per_company=2, limit=6)
        assert [r["id"] for r in out] == [0, 1, 2, 3, 4, 5]

    def test_limit_is_respected(self):
        rows = [row(i, f"Co{i}", "Role", "SF") for i in range(40)]
        assert len(diversify(rows, per_company=3, limit=12)) == 12

    def test_no_limit_returns_everything(self):
        rows = [row(i, "OnlyCo", f"Role {i}", "SF") for i in range(7)]
        assert len(diversify(rows, per_company=2)) == 7

    def test_company_matching_ignores_case(self):
        rows = [row(1, "OpenAI", "a", "SF"), row(2, "openai", "b", "SF"),
                row(3, "OPENAI", "c", "SF"), row(4, "OpenAI", "d", "SF")]
        out = diversify(rows, per_company=2, limit=2)
        assert len(out) == 2

    def test_empty_input(self):
        assert diversify([], per_company=3, limit=10) == []
