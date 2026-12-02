"""Phase 4 tests. No API key and no network: the LLM is injected.

These are the tests that matter, because they prove the system survives a
badly behaved model.
"""
import json

import pytest

from app.models import Match
from app.rerank import (
    build_prompt,
    drop_hallucinated,
    fallback,
    parse_and_validate,
    rerank,
)

CANDIDATES = [
    {"id": 11, "title": "Backend Engineer", "company": "Acme",
     "location": "Remote", "url": "u11", "source": "ashby",
     "snippet": "Python and Postgres.", "similarity": 0.61},
    {"id": 22, "title": "Staff Engineer", "company": "Globex",
     "location": "Berlin", "url": "u22", "source": "greenhouse",
     "snippet": "10+ years required.", "similarity": 0.55},
    {"id": 33, "title": "SWE Intern", "company": "Initech",
     "location": "Bengaluru, India", "url": "u33", "source": "ashby",
     "snippet": "2027 graduates.", "similarity": 0.50},
]
PROFILE = "Final-year student, Python, FastAPI, wants an internship."


def fake(payload) -> callable:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return lambda _prompt: text


class TestPrompt:
    def test_contains_profile_and_every_candidate(self):
        p = build_prompt(PROFILE, CANDIDATES, 10)
        assert "Final-year student" in p
        for c in CANDIDATES:
            assert f"job_id={c['id']}" in p

    def test_snippet_is_capped(self):
        big = [{**CANDIDATES[0], "snippet": "x" * 5000}]
        assert len(build_prompt(PROFILE, big, 10)) < 2000


class TestParsing:
    def test_accepts_clean_json(self):
        r = parse_and_validate('{"matches":[{"job_id":11,"score":90,"reason":"Python and Postgres match"}]}')
        assert r.matches[0].job_id == 11

    def test_strips_markdown_fences(self):
        r = parse_and_validate('```json\n{"matches":[{"job_id":11,"score":90,"reason":"good enough match here"}]}\n```')
        assert r.matches[0].score == 90

    def test_tolerates_bare_array(self):
        r = parse_and_validate('[{"job_id":11,"score":50,"reason":"a plausible reason"}]')
        assert len(r.matches) == 1

    def test_rejects_malformed_json(self):
        with pytest.raises(Exception):
            parse_and_validate("{not json")

    def test_rejects_out_of_range_score(self):
        with pytest.raises(Exception):
            parse_and_validate('{"matches":[{"job_id":11,"score":5000,"reason":"too high a score"}]}')

    def test_rejects_too_short_reason(self):
        with pytest.raises(Exception):
            parse_and_validate('{"matches":[{"job_id":11,"score":50,"reason":"ok"}]}')


class TestHallucinationGuard:
    def test_drops_ids_not_in_the_prompt(self):
        ms = [Match(job_id=11, score=90, reason="this one is real"),
              Match(job_id=9999, score=99, reason="this id was invented")]
        kept = drop_hallucinated(ms, CANDIDATES)
        assert [m.job_id for m in kept] == [11]

    def test_keeps_all_valid_ids(self):
        ms = [Match(job_id=c["id"], score=50, reason="a valid reason here")
              for c in CANDIDATES]
        assert len(drop_hallucinated(ms, CANDIDATES)) == 3


class TestRerank:
    def test_happy_path_sorted_by_score(self):
        out = rerank(PROFILE, CANDIDATES, top_k=3, llm=fake({"matches": [
            {"job_id": 11, "score": 70, "reason": "Python backend, remote"},
            {"job_id": 33, "score": 95, "reason": "Internship for 2027 grads"},
        ]}))
        assert [r.job_id for r in out] == [33, 11]
        assert out[0].score == 95 and out[0].verified is True

    def test_reason_and_score_are_attached(self):
        out = rerank(PROFILE, CANDIDATES, top_k=1, llm=fake({"matches": [
            {"job_id": 33, "score": 95, "reason": "Explicitly for 2027 graduates"}]}))
        assert out[0].reason == "Explicitly for 2027 graduates"

    def test_respects_top_k(self):
        out = rerank(PROFILE, CANDIDATES, top_k=1, llm=fake({"matches": [
            {"job_id": 11, "score": 70, "reason": "a perfectly fine reason"},
            {"job_id": 33, "score": 95, "reason": "another fine reason here"}]}))
        assert len(out) == 1

    def test_hallucinated_ids_never_reach_output(self):
        out = rerank(PROFILE, CANDIDATES, top_k=3, llm=fake({"matches": [
            {"job_id": 777, "score": 99, "reason": "this job does not exist"},
            {"job_id": 11, "score": 60, "reason": "this one actually exists"}]}))
        assert [r.job_id for r in out] == [11]

    def test_falls_back_when_json_is_broken(self):
        out = rerank(PROFILE, CANDIDATES, top_k=2, llm=fake("not json at all"))
        assert len(out) == 2
        assert all(r.verified is False and r.score is None for r in out)
        # Fallback must preserve Stage 1 ordering.
        assert [r.job_id for r in out] == [11, 22]

    def test_falls_back_when_every_id_is_invalid(self):
        out = rerank(PROFILE, CANDIDATES, top_k=2, llm=fake({"matches": [
            {"job_id": 555, "score": 99, "reason": "entirely invented job"}]}))
        assert all(r.verified is False for r in out)

    def test_falls_back_when_transport_raises(self):
        def dead(_):
            raise ConnectionError("groq unreachable")
        out = rerank(PROFILE, CANDIDATES, top_k=3, llm=dead)
        assert len(out) == 3 and all(r.verified is False for r in out)

    def test_never_raises_whatever_the_model_does(self):
        for bad in ["", "null", "{}", '{"matches":null}', "[]", "<html>502</html>"]:
            out = rerank(PROFILE, CANDIDATES, top_k=2, llm=fake(bad))
            assert isinstance(out, list)

    def test_retries_once_then_succeeds(self):
        calls = {"n": 0}

        def flaky(_):
            calls["n"] += 1
            if calls["n"] == 1:
                return "garbage"
            return json.dumps({"matches": [
                {"job_id": 11, "score": 80, "reason": "worked on the retry"}]})

        out = rerank(PROFILE, CANDIDATES, top_k=1, llm=flaky, retries=1)
        assert calls["n"] == 2 and out[0].verified is True

    def test_empty_candidates_returns_empty(self):
        assert rerank(PROFILE, [], top_k=5, llm=fake("{}")) == []


class TestFallback:
    def test_marks_results_unverified(self):
        for r in fallback(CANDIDATES, 3):
            assert r.verified is False and r.score is None and r.reason is None

    def test_respects_top_k(self):
        assert len(fallback(CANDIDATES, 2)) == 2
