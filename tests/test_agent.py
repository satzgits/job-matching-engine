"""Phase 8 tests. The LLM is stubbed; the tools and memory are real."""
import pytest

from app.agent import TOOLS, load_history, new_session, run_tool, save_message


class TestToolSchemas:
    def test_both_tools_declared(self):
        names = {t["function"]["name"] for t in TOOLS}
        assert names == {"search_jobs", "index_stats"}

    def test_search_requires_a_query(self):
        fn = next(t["function"] for t in TOOLS
                  if t["function"]["name"] == "search_jobs")
        assert fn["parameters"]["required"] == ["query"]

    def test_every_parameter_is_described(self):
        # The description IS the interface the model reads.
        for t in TOOLS:
            for spec in t["function"]["parameters"].get("properties", {}).values():
                assert spec.get("description")


class TestRunTool:
    """A tool must never raise - the model should get an error it can read."""

    def test_unknown_tool_returns_error_not_exception(self):
        out = run_tool("delete_everything", {})
        assert "error" in out and "No such tool" in out["error"]

    def test_bad_arguments_return_error(self):
        out = run_tool("search_jobs", {"not_a_real_arg": 1})
        assert "error" in out

    def test_missing_required_argument_returns_error(self):
        assert "error" in run_tool("search_jobs", {})


@pytest.mark.usefixtures()
class TestMemory:
    def test_roundtrip(self):
        sid = new_session()
        save_message(sid, "user", "hello there")
        save_message(sid, "assistant", "hi, what are you after?")
        hist = load_history(sid)
        assert [m["role"] for m in hist] == ["user", "assistant"]
        assert hist[0]["content"] == "hello there"

    def test_sessions_are_isolated(self):
        a, b = new_session(), new_session()
        save_message(a, "user", "session A message")
        save_message(b, "user", "session B message")
        assert load_history(a)[0]["content"] == "session A message"
        assert len(load_history(b)) == 1

    def test_tool_rows_are_not_replayed(self):
        # Regression: replaying a role:tool message on a later turn is
        # rejected with 400 "tool_call_id is missing", because it is only
        # valid directly after the assistant turn that requested it.
        sid = new_session()
        save_message(sid, "user", "find me jobs")
        save_message(sid, "tool", '{"count": 3}', tool_name="search_jobs")
        save_message(sid, "assistant", "here are three")
        roles = [m["role"] for m in load_history(sid)]
        assert "tool" not in roles
        assert roles == ["user", "assistant"]

    def test_history_is_ordered_oldest_first(self):
        sid = new_session()
        for i in range(4):
            save_message(sid, "user", f"message {i}")
        assert [m["content"] for m in load_history(sid)] == \
               [f"message {i}" for i in range(4)]
