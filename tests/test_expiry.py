"""The rule that decides whether thousands of postings disappear.

Two incidents produced this gate, both real:

  1. A handful of boards timed out mid-refresh. Soft expiry retired
     anything not seen, which cost 2,011 postings and dropped the index
     from 327 companies to 138. Fixed by scoping expiry to companies whose
     board actually answered.

  2. The scheduled GitHub Actions run got 403 from all 50 Greenhouse
     boards - datacenter IPs are blocked - so two thirds of the index was
     unreachable and the run still reported success. Scoping by company
     was not enough: the run should not have been allowed to retire
     anything at all.

Hence a run-level gate on top of the per-company one. These tests exist
because the gate is only exercised on a bad day, and a guard rail that has
never been tested is a guess.
"""
import pytest

from app.load import MIN_COVERAGE, expiry_allowed


class TestExpiryAllowed:
    def test_a_complete_run_may_expire(self):
        allowed, cov = expiry_allowed(468, 468)
        assert allowed and cov == 1.0

    def test_the_greenhouse_403_run_may_not(self):
        """The real numbers from the failed scheduled run: 251 companies
        answered out of 468 active. It retired 1,093 postings. It must
        now retire none."""
        allowed, cov = expiry_allowed(251, 468)
        assert not allowed
        assert cov == pytest.approx(0.536, abs=0.001)

    def test_the_timeout_run_may_not(self):
        """138 of 327 companies - the first incident."""
        allowed, _ = expiry_allowed(138, 327)
        assert not allowed

    def test_a_normal_run_with_a_few_boards_down_still_expires(self):
        """Losing a board or two is routine and must not stop expiry, or
        filled roles would stay advertised forever."""
        allowed, cov = expiry_allowed(460, 468)
        assert allowed and cov > MIN_COVERAGE

    def test_exactly_at_the_threshold_is_allowed(self):
        allowed, _ = expiry_allowed(80, 100)
        assert allowed, "the threshold is a floor, not an exclusive bound"

    def test_just_below_the_threshold_is_refused(self):
        allowed, _ = expiry_allowed(79, 100)
        assert not allowed

    def test_an_empty_index_is_not_gated(self):
        """The very first load has nothing active to compare against, and
        dividing by zero there would crash the loader on a fresh database."""
        allowed, cov = expiry_allowed(0, 0)
        assert allowed and cov == 1.0

    def test_a_run_that_saw_nothing_is_refused(self):
        """Every board down is the strongest possible signal that this run
        knows nothing - and the naive rule would have emptied the index."""
        allowed, _ = expiry_allowed(0, 468)
        assert not allowed

    def test_growth_beyond_the_current_index_is_allowed(self):
        """Adding new boards means seeing more companies than are active.
        Coverage above 1.0 must not be treated as anomalous."""
        allowed, cov = expiry_allowed(600, 468)
        assert allowed and cov > 1.0
