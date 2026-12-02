"""Phase 5 API tests.

The LLM is monkeypatched out: these tests must not spend the Groq free
tier, and they must pass in CI where there is no key.
"""
import pytest
from fastapi.testclient import TestClient

from app import main
from app.models import SearchResult
from app.ratelimit import RateLimiter


@pytest.fixture
def client(monkeypatch):
    # Fresh limiter per test, or tests leak state into each other.
    monkeypatch.setattr(main, "limiter",
                        RateLimiter(per_ip=5, per_ip_window=3600, global_per_day=30))

    def fake_rerank(profile, candidates, top_k=10, **kw):
        return [SearchResult(
            job_id=c["id"], title=c["title"], company=c["company"],
            location=c["location"], url=c.get("url") or "",
            source=c.get("source") or "", similarity=float(c["similarity"]),
            score=90, reason="Mocked reason, long enough to pass validation.",
            verified=True,
        ) for c in candidates[:top_k]]

    monkeypatch.setattr(main, "rerank", fake_rerank)
    return TestClient(main.app)


class TestHealth:
    def test_touches_the_database(self, client):
        r = client.get("/health")
        assert r.status_code in (200, 503)
        body = r.json()
        # A health check that does not look at its dependencies is useless.
        assert "database" in body["checks"]
        assert "active_jobs" in body["checks"]["database"] or \
               body["checks"]["database"]["ok"] is False

    def test_reports_whether_the_llm_is_configured(self, client):
        assert "llm_configured" in client.get("/health").json()["checks"]


class TestPage:
    def test_serves_html(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "<!doctype html>" in r.text.lower()
        assert "Job Matching Engine" in r.text


class TestValidation:
    def test_rejects_too_short_profile(self, client):
        assert client.post("/api/search", json={"profile": "hi"}).status_code == 422

    def test_rejects_missing_profile(self, client):
        assert client.post("/api/search", json={}).status_code == 422

    def test_rejects_out_of_range_top_k(self, client):
        r = client.post("/api/search",
                        json={"profile": "python backend engineer here", "top_k": 500})
        assert r.status_code == 422


class TestSearch:
    PROFILE = "Final-year student, Python and FastAPI, wants an internship."

    def test_returns_results(self, client):
        r = client.post("/api/search", json={"profile": self.PROFILE, "top_k": 3})
        assert r.status_code == 200
        body = r.json()
        assert len(body["results"]) <= 3
        assert body["verified"] is True
        assert "stage1" in body["timing_ms"] and "stage2" in body["timing_ms"]

    def test_every_result_has_the_fields_the_ui_needs(self, client):
        body = client.post("/api/search",
                           json={"profile": self.PROFILE, "top_k": 2}).json()
        for r in body["results"]:
            assert {"job_id", "title", "company", "location", "url",
                    "similarity", "score", "reason", "verified"} <= set(r)

    def test_remote_filter_is_applied(self, client):
        body = client.post("/api/search",
                           json={"profile": self.PROFILE, "remote_only": True,
                                 "top_k": 10}).json()
        assert all("remote" in r["location"].lower() for r in body["results"])


class TestRateLimit:
    PROFILE = "Final-year student, Python and FastAPI, wants an internship."

    def test_blocks_after_the_per_ip_allowance(self, client):
        for _ in range(5):
            assert client.post("/api/search", json={"profile": self.PROFILE}).status_code == 200
        r = client.post("/api/search", json={"profile": self.PROFILE})
        assert r.status_code == 429
        assert "Retry-After" in r.headers
        assert r.json()["retry_after_seconds"] > 0

    def test_global_cap_protects_the_llm_budget(self, monkeypatch, client):
        # One visitor must not be able to drain the whole daily quota.
        monkeypatch.setattr(main, "limiter",
                            RateLimiter(per_ip=100, per_ip_window=3600, global_per_day=2))
        for _ in range(2):
            assert client.post("/api/search", json={"profile": self.PROFILE}).status_code == 200
        r = client.post("/api/search", json={"profile": self.PROFILE})
        assert r.status_code == 429
        assert "budget" in r.json()["error"].lower()


class TestLimiterUnit:
    def test_allows_then_blocks(self):
        rl = RateLimiter(per_ip=2, per_ip_window=3600, global_per_day=100)
        assert rl.check("1.1.1.1")[0] is True
        assert rl.check("1.1.1.1")[0] is True
        assert rl.check("1.1.1.1")[0] is False

    def test_limits_are_per_ip(self):
        rl = RateLimiter(per_ip=1, per_ip_window=3600, global_per_day=100)
        assert rl.check("1.1.1.1")[0] is True
        assert rl.check("2.2.2.2")[0] is True

    def test_stats_count_down(self):
        rl = RateLimiter(per_ip=10, per_ip_window=3600, global_per_day=5)
        rl.check("1.1.1.1")
        assert rl.stats() == {"searches_today": 1, "daily_budget": 5,
                              "remaining_today": 4}
