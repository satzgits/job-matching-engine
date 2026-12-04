"""Typeahead suggestions and live facet counts.

Both of these exist for one reason: to make the filters provably real.
A decorative filter cannot produce an honest count. If the rail says
"Anthropic 635" and the search then returns Anthropic jobs, the filter
demonstrably reached the database.

DESIGN NOTE - why this is all in memory.

The obvious implementation queries Postgres on every keystroke and on
every filter click. Measured round-trip time from here to the Neon
instance in us-east-1 is ~240 ms, so "python" would cost six round trips
and a filter click would cost one more. The typeahead would feel broken.

So both indexes are built ONCE and cached:

  * the suggestion index  - ~225 companies + ~100 skills + title phrases,
                            roughly 20 KB
  * the facet matrix      - one small row per active posting (source,
                            seniority, remote, company), ~200 KB for 4,300

Every suggestion and every facet re-count is then pure Python over those,
which is instant and costs the database nothing. They are rebuilt on a
TTL so the daily refresh eventually shows up.
"""
from __future__ import annotations

import re
import threading
import time
from collections import Counter

from app.db import connect
from app.insights import SKILLS

# Rebuild the cached indexes after this long. The index itself only
# changes once a day (the 02:00 UTC refresh), so this is generous.
TTL_SECONDS = 15 * 60

# Seniority is derived from the title, not stored. The order matters:
# the branches are evaluated top-down so each posting lands in exactly
# one bucket. "Senior Staff Engineer" is staff, not senior.
#
# \y is Postgres' word boundary. Without it "lead" matches "leadership"
# and "sr" matches "usr".
SENIORITY_SQL = r"""
    CASE
      WHEN title ~* '\y(intern|internship|trainee|new grad|graduate)\y'
        THEN 'intern'
      WHEN title ~* '\y(staff|principal|distinguished|director|head|vp|chief|lead)\y'
        THEN 'lead'
      WHEN title ~* '\y(senior|sr)\y'
        THEN 'senior'
      WHEN title ~* '\y(junior|jr|associate)\y' OR title ~* 'entry.level'
        THEN 'junior'
      ELSE 'mid'
    END
"""

SENIORITY_LABELS = {
    "intern": "Internship",
    "junior": "Junior",
    "mid": "Mid-level",
    "senior": "Senior",
    "lead": "Staff / Lead",
}
SENIORITY_ORDER = ["intern", "junior", "mid", "senior", "lead"]

SOURCE_LABELS = {
    "greenhouse": "Greenhouse",
    "ashby": "Ashby",
    "remoteok": "RemoteOK",
    "arbeitnow": "Arbeitnow",
}

# Words that are in almost every title and so carry no signal as a
# suggestion. "Engineer · 1,900 postings" helps nobody.
_STOP_TITLE_WORDS = {
    "engineer", "engineering", "senior", "staff", "manager", "the", "and",
    "of", "for", "to", "a", "an", "in", "at", "i", "ii", "iii", "intern",
    "lead", "principal", "director", "specialist", "associate", "junior",
    "new", "grad", "sr", "jr", "team", "remote", "us", "&", "-",
}

_lock = threading.Lock()
_skill_lock = threading.Lock()
_cache: dict = {"built_at": 0.0, "suggest": None, "matrix": None,
                "skills": None, "skills_state": "cold"}


# ---------------------------------------------------------------------------
# Building the caches
# ---------------------------------------------------------------------------
def _build_core(conn) -> tuple[list[dict], list[tuple]]:
    """Companies, title phrases and the facet matrix. Measured at 10 ms.

    Deliberately does NOT count skills. See _build_skills for why.
    """
    with conn.cursor() as cur:
        # One query for everything: each execute() is a network round
        # trip, measured at ~240 ms to us-east-1.
        cur.execute(f"""
            SELECT source,
                   {SENIORITY_SQL} AS seniority,
                   (location ILIKE '%%remote%%') AS remote,
                   company,
                   location,
                   title
            FROM jobs
            WHERE is_active
        """)
        rows = cur.fetchall()

    matrix = [r[:5] for r in rows]

    out: list[dict] = []
    for company, n in Counter(r[3] for r in rows if r[3]).items():
        out.append({"value": company, "kind": "company", "count": n,
                    "label": company, "hint": "company"})

    word: Counter = Counter()
    for r in rows:
        for w in re.findall(r"[A-Za-z+#.]{3,}", r[5] or ""):
            lw = w.lower()
            if lw not in _STOP_TITLE_WORDS:
                word[lw] += 1
    for w, n in word.most_common(120):
        out.append({"value": w, "kind": "role", "count": n,
                    "label": w.title(), "hint": "in job titles"})

    out.sort(key=lambda d: -d["count"])
    return out, matrix


def _build_skills() -> list[dict]:
    """Count how many live postings mention each skill.

    This is the expensive one: 94 word-boundary regexes against ~25 MB of
    description text, measured at 28 s. It is one scan with a FILTER per
    skill rather than 94 separate queries, and it still takes 28 s.

    Word-boundary regex rather than ILIKE '%go%', which would count every
    posting containing "going" - the same lesson as insights.py.

    Because 28 s is far too long to make the service boot behind, this
    runs on a background thread. Until it finishes, typeahead offers
    companies and role words only; skills fold in when they are ready.
    """
    filters = ", ".join(
        f"count(*) FILTER (WHERE description ~* %(p{i})s) AS s{i}"
        for i in range(len(SKILLS))
    )
    params = {
        f"p{i}": r"\y" + re.escape(s).replace(r"\ ", r"[\s-]") + r"\y"
        for i, s in enumerate(SKILLS)
    }
    with connect() as conn, conn.cursor() as cur:
        cur.execute(f"SELECT {filters} FROM jobs WHERE is_active", params)
        counts = cur.fetchone()
    return [
        {"value": s, "kind": "skill", "count": int(n),
         "label": s, "hint": "skill"}
        for s, n in zip(SKILLS, counts) if n
    ]


def _skills_worker() -> None:
    try:
        skills = _build_skills()
        with _skill_lock:
            _cache["skills"] = skills
            _cache["skills_state"] = "ready"
    except Exception:  # pragma: no cover - background, must never crash
        with _skill_lock:
            _cache["skills_state"] = "failed"


def _start_skills() -> None:
    """Kick off the skill scan once, in the background."""
    with _skill_lock:
        if _cache["skills_state"] in ("building", "ready"):
            return
        _cache["skills_state"] = "building"
    # daemon=True so a shutdown is never held up by a 28 s query.
    threading.Thread(target=_skills_worker, name="skill-index",
                     daemon=True).start()


def _fresh() -> tuple[list[dict], list[tuple]]:
    """Return the cached indexes, rebuilding them if they have expired."""
    now = time.time()
    if _cache["suggest"] is not None and now - _cache["built_at"] < TTL_SECONDS:
        return _cache["suggest"], _cache["matrix"]
    with _lock:
        # Re-check inside the lock: two requests can race to here, and the
        # build is the expensive part. The loser should not repeat it.
        now = time.time()
        if _cache["suggest"] is not None and now - _cache["built_at"] < TTL_SECONDS:
            return _cache["suggest"], _cache["matrix"]
        with connect() as conn:
            sugg, matrix = _build_core(conn)
        _cache.update(suggest=sugg, matrix=matrix, built_at=time.time())
    _start_skills()
    return _cache["suggest"], _cache["matrix"]


def warm() -> None:
    """Build the caches at startup so no visitor pays for them."""
    _fresh()


# ---------------------------------------------------------------------------
# Typeahead
# ---------------------------------------------------------------------------
def suggest(q: str, limit: int = 8) -> list[dict]:
    """Suggestions for a partial word, best first.

    Ranked so that a prefix match beats a match in the middle of a word,
    and within each group the commoner thing wins. Typing "pyt" should
    offer Python before Pytorch because there are more Python postings.
    """
    q = (q or "").strip().lower()
    if len(q) < 2:
        return []
    sugg, _ = _fresh()
    # Skills arrive on a background thread; before they land, the
    # typeahead is companies and role words only rather than empty.
    pool = sugg + (_cache["skills"] or [])

    scored = []
    for s in pool:
        v = s["value"].lower()
        if v.startswith(q):
            rank = 0
        elif q in v:
            rank = 1
        else:
            continue
        scored.append((rank, -s["count"], s))

    scored.sort(key=lambda t: (t[0], t[1]))
    seen: set[str] = set()
    out = []
    for _, _, s in scored:
        key = s["value"].lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------------------
# Facet counts
# ---------------------------------------------------------------------------
def _matches(row, *, remote_only, location, companies, sources, seniority,
             skip: str | None = None) -> bool:
    """Does this posting survive the filters? `skip` omits one dimension.

    Omitting the dimension being counted is what makes a facet rail
    usable: if selecting "Ashby" made every other source read 0, the
    counts would tell you nothing about what else you could pick.
    """
    src, sen, remote, company, loc = row
    if skip != "remote" and remote_only and not remote:
        return False
    if location and location.lower() not in (loc or "").lower():
        return False
    if skip != "company" and companies and company not in companies:
        return False
    if skip != "source" and sources and src not in sources:
        return False
    if skip != "seniority" and seniority and sen not in seniority:
        return False
    return True


def facets(*, remote_only: bool = False, location: str | None = None,
           companies: list[str] | None = None,
           sources: list[str] | None = None,
           seniority: list[str] | None = None,
           top_companies: int = 10) -> dict:
    """Counts for every filter option, given the filters already applied."""
    _, matrix = _fresh()
    f = dict(remote_only=remote_only, location=location,
             companies=companies, sources=sources, seniority=seniority)

    matching = sum(1 for r in matrix if _matches(r, **f))

    by_source: Counter = Counter()
    by_seniority: Counter = Counter()
    by_company: Counter = Counter()
    remote_n = 0
    for r in matrix:
        if _matches(r, **f, skip="source"):
            by_source[r[0]] += 1
        if _matches(r, **f, skip="seniority"):
            by_seniority[r[1]] += 1
        if _matches(r, **f, skip="company"):
            by_company[r[3]] += 1
        if _matches(r, **f, skip="remote") and r[2]:
            remote_n += 1

    return {
        "total": len(matrix),
        "matching": matching,
        "remote": remote_n,
        "sources": [
            {"value": s, "label": SOURCE_LABELS.get(s, s.title()),
             "count": by_source.get(s, 0)}
            for s, _ in sorted(by_source.items(), key=lambda kv: -kv[1])
        ],
        "seniority": [
            {"value": s, "label": SENIORITY_LABELS[s],
             "count": by_seniority.get(s, 0)}
            for s in SENIORITY_ORDER if by_seniority.get(s, 0)
        ],
        "companies": [
            {"value": c, "label": c, "count": n}
            for c, n in by_company.most_common(top_companies) if c
        ],
    }
