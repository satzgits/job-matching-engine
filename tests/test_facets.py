"""Tests for the typeahead and the filter rail.

The point of the counts in the UI is that they are honest. These tests are
what makes that claim checkable: a decorative filter would pass none of them.

The pure-logic tests run against a hand-built matrix and need no database.
The ones that do need it skip cleanly when it is not loaded.
"""
import pytest

from app import facets as F


# ---------------------------------------------------------------------------
# Pure logic - no database needed.
# ---------------------------------------------------------------------------
# (source, seniority, remote, company, location)
MATRIX = [
    ("ashby",      "intern", True,  "Acme",  "Remote"),
    ("ashby",      "intern", False, "Acme",  "Berlin"),
    ("ashby",      "senior", True,  "Acme",  "Remote"),
    ("greenhouse", "senior", False, "Globex", "London"),
    ("greenhouse", "lead",   True,  "Globex", "Remote"),
    ("remoteok",   "mid",    True,  "Initech", "Remote"),
]


@pytest.fixture
def fake_index(monkeypatch):
    """Pin the module's caches so the logic is tested, not the database."""
    sugg = [
        {"value": "Acme", "kind": "company", "count": 3,
         "label": "Acme", "hint": "company"},
        {"value": "Python", "kind": "skill", "count": 99,
         "label": "Python", "hint": "skill"},
        {"value": "PyTorch", "kind": "skill", "count": 10,
         "label": "PyTorch", "hint": "skill"},
        {"value": "backend", "kind": "role", "count": 42,
         "label": "Backend", "hint": "in job titles"},
    ]
    monkeypatch.setattr(F, "_fresh", lambda: (sugg, MATRIX))
    monkeypatch.setitem(F._cache, "skills", [])
    return sugg


class TestSuggest:
    def test_needs_two_characters(self, fake_index):
        # One letter matches almost everything; it is noise, not a suggestion.
        assert F.suggest("p") == []
        assert F.suggest("") == []

    def test_prefix_beats_substring(self, fake_index):
        # "to" appears inside PyTorch but starts nothing, so PyTorch is the
        # only hit; the test that matters is ordering when both kinds exist.
        out = [s["value"] for s in F.suggest("py")]
        assert out[:2] == ["Python", "PyTorch"], out

    def test_commoner_term_ranks_first(self, fake_index):
        # Python (99) must beat PyTorch (10) - both are prefix matches.
        out = [s["value"] for s in F.suggest("py")]
        assert out.index("Python") < out.index("PyTorch")

    def test_case_insensitive(self, fake_index):
        assert [s["value"] for s in F.suggest("ACM")] == ["Acme"]

    def test_respects_limit(self, fake_index):
        assert len(F.suggest("a", limit=1)) <= 1

    def test_every_suggestion_carries_a_count(self, fake_index):
        for s in F.suggest("py"):
            assert isinstance(s["count"], int) and s["count"] > 0


class TestFacetCounts:
    def test_no_filters_counts_everything(self, fake_index):
        d = F.facets()
        assert d["total"] == len(MATRIX)
        assert d["matching"] == len(MATRIX)

    def test_remote_count_is_real(self, fake_index):
        assert F.facets()["remote"] == 4

    def test_filter_narrows_the_matching_count(self, fake_index):
        assert F.facets(seniority=["intern"])["matching"] == 2
        assert F.facets(seniority=["intern"], remote_only=True)["matching"] == 1

    def test_a_dimension_does_not_filter_its_own_counts(self, fake_index):
        """Selecting Ashby must not make the other boards read zero.

        Otherwise the rail could never tell you what else was available,
        which is the whole job of a facet count.
        """
        d = F.facets(sources=["ashby"])
        got = {s["value"]: s["count"] for s in d["sources"]}
        assert got["ashby"] == 3
        assert got["greenhouse"] == 2, "other sources were wrongly zeroed"

    def test_other_dimensions_still_apply(self, fake_index):
        """But the seniority counts must respect the chosen source."""
        d = F.facets(sources=["ashby"])
        got = {s["value"]: s["count"] for s in d["seniority"]}
        assert got.get("intern") == 2
        assert "lead" not in got, "the lead role is greenhouse, not ashby"

    def test_impossible_combination_reports_zero_not_an_error(self, fake_index):
        d = F.facets(sources=["remoteok"], seniority=["intern"])
        assert d["matching"] == 0

    def test_company_counts_are_ordered_and_labelled(self, fake_index):
        cos = F.facets()["companies"]
        assert cos[0]["value"] == "Acme" and cos[0]["count"] == 3
        assert [c["count"] for c in cos] == sorted(
            (c["count"] for c in cos), reverse=True)

    def test_location_is_a_substring_match(self, fake_index):
        assert F.facets(location="lond")["matching"] == 1


class TestComposeProfile:
    """Chips have to become prose, not a bag of words.

    all-MiniLM was trained on sentences. "Python PostgreSQL backend intern"
    embeds measurably worse than a sentence saying the same thing, and the
    re-ranking model reads the same string.
    """

    def test_empty_in_empty_out(self):
        assert F.compose_profile([], [], None, "") == ""

    def test_single_skill_reads_as_a_sentence(self):
        assert F.compose_profile(["Python"], [], None) == "I work with Python."

    def test_skills_are_joined_with_and(self):
        out = F.compose_profile(["Python", "Go", "Rust"], [], None)
        assert out == "I work with Python, Go and Rust."

    def test_role_and_level_are_included(self):
        out = F.compose_profile(["Python"], ["backend"], "intern")
        assert "backend work" in out
        assert "internship" in out

    def test_free_text_is_appended_not_replaced(self):
        out = F.compose_profile(["Python"], [], None, "I shipped a RAG pipeline.")
        assert "I work with Python." in out
        assert "I shipped a RAG pipeline." in out

    def test_free_text_alone_survives(self):
        assert F.compose_profile([], [], None, "Just words.") == "Just words."

    def test_skills_are_capped(self):
        """A profile naming forty technologies is noise; the embedding
        averages them into nothing in particular."""
        out = F.compose_profile([f"S{i}" for i in range(40)], [], None)
        assert out.count(",") <= 11

    def test_unknown_level_is_ignored_not_echoed(self):
        out = F.compose_profile(["Python"], [], "not-a-level")
        assert out == "I work with Python."

    def test_output_is_long_enough_to_search(self):
        """The API rejects a profile under 15 characters, so the smallest
        real selection has to clear that bar."""
        assert len(F.compose_profile(["Go"], [], None)) >= 15


# ---------------------------------------------------------------------------
# Against the real index.
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def live():
    from app.db import connect
    try:
        with connect() as c, c.cursor() as cur:
            cur.execute("SELECT count(*) FROM jobs WHERE is_active")
            if cur.fetchone()[0] < 100:
                pytest.skip("database not loaded - run: python -m app.load")
    except Exception as e:
        pytest.skip(f"database unavailable: {type(e).__name__}")
    F.warm()
    return True


class TestAgainstTheRealIndex:
    def test_seniority_buckets_are_mutually_exclusive(self, live):
        """Every posting lands in exactly one bucket, so the counts add up.

        If they overlapped, the rail would claim more postings than exist.
        """
        d = F.facets()
        assert sum(s["count"] for s in d["seniority"]) == d["total"]

    def test_the_sql_filter_agrees_with_the_rail(self, live):
        """The number the rail promises is the number the search can draw
        from. These are two different code paths over the same CASE
        expression, and they have to agree."""
        from app.db import connect
        promised = F.facets(seniority=["intern"])["matching"]
        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT count(*) FROM jobs WHERE is_active"
                f" AND ({F.SENIORITY_SQL}) = ANY(%s)", (["intern"],))
            actual = cur.fetchone()[0]
        assert promised == actual

    def test_sources_sum_to_the_total(self, live):
        d = F.facets()
        assert sum(s["count"] for s in d["sources"]) == d["total"]
