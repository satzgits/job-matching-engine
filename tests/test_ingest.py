"""Tests for the pure functions in Phase 1 - no network required."""
from app.ingest import clean_html, content_hash, job_fingerprint, _norm


class TestCleanHtml:
    def test_strips_tags(self):
        assert clean_html("<p>We are <b>hiring</b></p>") == "We are hiring"

    def test_unescapes_entities(self):
        assert clean_html("R&amp;D team") == "R&D team"

    def test_collapses_whitespace(self):
        assert clean_html("<p>a</p>\n\n   <p>b</p>") == "a b"

    def test_skips_script_and_style(self):
        out = clean_html("<style>.a{color:red}</style><p>Real text</p>"
                         "<script>alert('x')</script>")
        assert out == "Real text"

    def test_handles_none_and_empty(self):
        assert clean_html(None) == ""
        assert clean_html("") == ""

    def test_survives_malformed_html(self):
        # Must not raise - a broken posting should degrade, not crash the run.
        assert "hiring" in clean_html("<p><b>hiring</p></div")

    def test_nbsp_becomes_space(self):
        assert clean_html("a&nbsp;b") == "a b"


class TestFingerprint:
    def test_deterministic(self):
        a = job_fingerprint("Backend Engineer", "Acme", "Remote")
        b = job_fingerprint("Backend Engineer", "Acme", "Remote")
        assert a == b and len(a) == 32

    def test_case_and_space_insensitive(self):
        # Same role posted on two boards with different capitalisation.
        assert job_fingerprint("Backend Engineer", "Acme", "Remote") == \
               job_fingerprint("  backend engineer ", "ACME", "remote")

    def test_different_role_differs(self):
        assert job_fingerprint("Backend Engineer", "Acme", "Remote") != \
               job_fingerprint("Frontend Engineer", "Acme", "Remote")


class TestContentHash:
    def test_changes_when_description_changes(self):
        a = content_hash("Backend Engineer", "We need Python.")
        b = content_hash("Backend Engineer", "We need Python and Go.")
        assert a != b

    def test_stable_when_nothing_changed(self):
        # This is what stops Phase 2 re-embedding 3,000 unchanged jobs.
        assert content_hash("T", "D") == content_hash("T", "D")


class TestNorm:
    LONG = "x" * 200

    def test_rejects_short_description(self):
        assert _norm(external_id="1", title="Engineer", company="Acme",
                     location="Remote", description="Apply here!",
                     url="u", source="test") is None

    def test_rejects_empty_title(self):
        assert _norm(external_id="1", title="", company="Acme",
                     location="Remote", description=self.LONG,
                     url="u", source="test") is None

    def test_accepts_good_row_with_all_db_columns(self):
        row = _norm(external_id="1", title="Engineer", company="Acme",
                    location="Remote", description=self.LONG,
                    url="u", source="test")
        assert set(row) == {"external_id", "fingerprint", "title", "company",
                            "location", "description", "url", "source",
                            "content_hash"}

    def test_blank_location_defaults(self):
        row = _norm(external_id="1", title="Engineer", company="Acme",
                    location="   ", description=self.LONG,
                    url="u", source="test")
        assert row["location"] == "Unspecified"

    def test_description_is_truncated(self):
        row = _norm(external_id="1", title="Engineer", company="Acme",
                    location="Remote", description="y" * 50_000,
                    url="u", source="test")
        assert len(row["description"]) == 20_000
