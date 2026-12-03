"""Phase 8 - an agent, not a chatbot.

The difference is a loop and a memory:

    user message
        -> model decides: answer, or call a tool?
        -> YOUR CODE runs the tool and feeds the result back
        -> model sees the result, may call another tool
        -> eventually answers
    every turn persisted, so turn 3 knows what happened in turn 1

Two boundaries that matter:

* The model never executes anything. It emits a JSON request naming a tool
  and its arguments; this module decides whether to honour it. That is the
  whole security model - same shape as the guard rails in rerank().
* MAX_STEPS caps the loop. A confused model will happily call tools
  forever, and every call costs tokens.
"""
from __future__ import annotations

import json
import logging
import uuid
from typing import Callable

from app.config import settings
from app.db import connect
from app.rerank import groq_llm  # noqa: F401  (kept for symmetry/tests)
from app.retrieve import recall

log = logging.getLogger(__name__)

# A confused model loops. Each iteration is an LLM call, so this is a
# spend cap as much as a correctness one.
MAX_STEPS = 4

# How much history to replay. Unbounded history eventually exceeds the
# context window and the token budget.
HISTORY_TURNS = 12

SYSTEM = (
    "You are a job search assistant with access to a live index of about "
    "4,300 postings from company job boards.\n\n"
    "Use the search_jobs tool whenever the user describes what they want, "
    "refines a previous search, or asks about availability. Do not invent "
    "job listings: if you have not searched, say so.\n\n"
    "When the user refines ('only remote ones', 'what about India', 'why "
    "that second one?'), use the conversation history to understand what "
    "they are referring to, and search again with the new constraint.\n\n"
    "Answers are shown in a chat bubble, so write plain short lines. "
    "Never use markdown tables - they render as raw pipe characters. "
    "List jobs as one line each:  Company - Title (Location). "
    "Three or four lines of prose maximum around the list. Name specific "
    "companies and titles from the tool results, and never claim a job "
    "exists unless it appeared in one."
)

# Tool schemas. This is the contract the model sees - names, types and
# descriptions are the entire interface, so they are written for a reader
# who has no other context.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": (
                "Search live job postings by meaning. Returns matching jobs "
                "with company, title, location and a relevance score."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "What the person is looking for, in plain "
                            "English. Include skills, seniority and role "
                            "type, e.g. 'entry level backend engineer, "
                            "Python and Postgres'."
                        ),
                    },
                    "remote_only": {
                        "type": "boolean",
                        "description": "Only return remote positions.",
                    },
                    "location": {
                        "type": "string",
                        "description": (
                            "Filter by location substring, e.g. 'India', "
                            "'Berlin'. Omit for anywhere."
                        ),
                    },
                    "limit": {
                        "type": "integer",
                        "description": "How many to return, 1-10. Default 5.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "index_stats",
            "description": (
                "Facts about the index itself: how many postings, how many "
                "companies, which sources, when it was last refreshed. Use "
                "this for questions about coverage, not about specific jobs."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


# --------------------------------------------------------------------------
# Tool implementations. These run in OUR process, not the model's.
# --------------------------------------------------------------------------
def _tool_search_jobs(query: str, remote_only: bool = False,
                      location: str | None = None, limit: int = 5) -> dict:
    limit = max(1, min(int(limit or 5), 10))
    rows = recall(query, k=max(limit * 4, 20),
                  remote_only=bool(remote_only), location=location)
    return {
        "count": len(rows[:limit]),
        "jobs": [
            {
                "company": r["company"],
                "title": r["title"],
                "location": r["location"],
                "url": r["url"],
                "relevance": round(float(r["similarity"]), 3),
            }
            for r in rows[:limit]
        ],
    }


def _tool_index_stats() -> dict:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT count(*), count(DISTINCT company),
                              max(last_seen_at) FROM jobs WHERE is_active""")
        total, companies, updated = cur.fetchone()
        cur.execute("""SELECT source, count(*) FROM jobs WHERE is_active
                       GROUP BY source ORDER BY 2 DESC""")
        by_source = dict(cur.fetchall())
    return {
        "active_jobs": total,
        "companies": companies,
        "sources": by_source,
        "last_refreshed": updated.isoformat() if updated else None,
    }


TOOL_IMPLS: dict[str, Callable] = {
    "search_jobs": _tool_search_jobs,
    "index_stats": _tool_index_stats,
}


def run_tool(name: str, args: dict) -> dict:
    """Execute a tool the model asked for.

    Every failure is returned as data, not raised: the model should get a
    chance to recover or explain, rather than the request 500ing.
    """
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        # The model invented a tool. Same class of problem as a
        # hallucinated job_id, handled the same way.
        log.warning("model requested unknown tool %r", name)
        return {"error": f"No such tool: {name}"}
    try:
        return impl(**args)
    except TypeError as e:
        return {"error": f"Bad arguments for {name}: {e}"}
    except Exception as e:
        log.exception("tool %s failed", name)
        return {"error": f"{name} failed: {type(e).__name__}"}


# --------------------------------------------------------------------------
# Memory - Postgres, not a dict
# --------------------------------------------------------------------------
def save_message(session_id: str, role: str, content: str,
                 tool_name: str | None = None) -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO conversations (session_id, role, content, tool_name)"
            " VALUES (%s, %s, %s, %s)",
            (session_id, role, content[:8000], tool_name),
        )
        conn.commit()


def load_history(session_id: str, limit: int = HISTORY_TURNS) -> list[dict]:
    """Most recent `limit` messages, oldest first - user and assistant only.

    Tool rows are deliberately excluded. A `role:tool` message is only
    valid immediately after the assistant message whose tool_call_id it
    answers; replaying one on a later turn is rejected outright:

        400 - 'messages.2' : for 'role:tool' ...
              property 'tool_call_id' is missing

    They stay in the table for audit and debugging, but the model does not
    need them: whatever the tool returned is already reflected in the
    assistant's reply, which IS replayed. Conversation context is what was
    said, not the plumbing underneath it.
    """
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT role, content FROM conversations"
            " WHERE session_id = %s AND role IN ('user', 'assistant')"
            " ORDER BY id DESC LIMIT %s",
            (session_id, limit),
        )
        rows = cur.fetchall()
    return [{"role": r, "content": c} for r, c in reversed(rows)]


def new_session() -> str:
    return uuid.uuid4().hex[:16]


# --------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------
def chat(message: str, session_id: str | None = None, *,
         client=None, max_steps: int = MAX_STEPS) -> dict:
    """One user turn. Returns the reply plus what the agent actually did."""
    session_id = session_id or new_session()
    s = settings()

    if client is None:
        from groq import Groq

        if not s.groq_api_key:
            return {"session_id": session_id, "steps": [],
                    "reply": "The assistant is unavailable: no API key is "
                             "configured. Search still works on the main page.",
                    "ok": False}
        client = Groq(api_key=s.groq_api_key)

    messages = [{"role": "system", "content": SYSTEM}]
    messages += load_history(session_id)
    messages.append({"role": "user", "content": message})
    save_message(session_id, "user", message)

    steps: list[dict] = []

    for step in range(max_steps):
        try:
            resp = client.chat.completions.create(
                model=s.groq_model, messages=messages, tools=TOOLS,
                tool_choice="auto", temperature=0.3, max_tokens=900,
            )
        except Exception as e:
            log.warning("agent LLM call failed: %s", e)
            return {"session_id": session_id, "steps": steps, "ok": False,
                    "reply": "I could not reach the language model. The "
                             "search page still works."}

        msg = resp.choices[0].message
        calls = getattr(msg, "tool_calls", None)

        if not calls:
            reply = (msg.content or "").strip() or "I don't have an answer."
            save_message(session_id, "assistant", reply)
            return {"session_id": session_id, "steps": steps, "ok": True,
                    "reply": reply}

        messages.append({
            "role": "assistant", "content": msg.content or "",
            "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name,
                              "arguments": c.function.arguments}}
                for c in calls
            ],
        })

        for call in calls:
            name = call.function.name
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            log.info("agent step %d: %s(%s)", step + 1, name, args)

            result = run_tool(name, args)
            steps.append({"tool": name, "args": args,
                          "result_summary": _summarise(name, result)})
            save_message(session_id, "tool", json.dumps(result)[:4000],
                         tool_name=name)
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "name": name, "content": json.dumps(result)})

    # Ran out of steps. Say so rather than pretending.
    reply = ("I looked at several angles but could not settle on an answer. "
             "Try asking more specifically.")
    save_message(session_id, "assistant", reply)
    return {"session_id": session_id, "steps": steps, "ok": False,
            "reply": reply}


def _summarise(name: str, result: dict) -> str:
    if "error" in result:
        return result["error"]
    if name == "search_jobs":
        return f"{result.get('count', 0)} jobs"
    if name == "index_stats":
        return f"{result.get('active_jobs', 0)} jobs, {result.get('companies', 0)} companies"
    return "ok"
