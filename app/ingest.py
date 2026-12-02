"""Phase 1 - fetch job postings from public board APIs and normalise them.

This module does NOT touch the database and does NOT embed anything. It
returns a list of plain dicts whose keys match the `jobs` table columns, so
Phase 2 can embed and upsert them without knowing where they came from.

Run it directly to see what comes back:

    python -m app.ingest                  # stats only
    python -m app.ingest --json jobs.json # also dump for inspection
    python -m app.ingest --source ashby   # one source, for debugging
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import html
import json
import re
from html.parser import HTMLParser

import httpx

from app.sources import (
    ARBEITNOW_URL,
    ASHBY,
    ASHBY_URL,
    GREENHOUSE,
    GREENHOUSE_URL,
    MAX_CONCURRENCY,
    REMOTEOK_URL,
    REQUEST_TIMEOUT,
    USER_AGENT,
)

HEADERS = {"User-Agent": USER_AGENT, "Accept": "application/json"}

# A description shorter than this is a stub ("Apply here!") - embedding it
# produces a meaningless vector that pollutes search results.
MIN_DESCRIPTION_CHARS = 80
# Guard against a pathological 500 KB posting bloating the row.
MAX_DESCRIPTION_CHARS = 20_000


# --------------------------------------------------------------------------
# HTML cleaning
# --------------------------------------------------------------------------
class _TextExtractor(HTMLParser):
    """Collect visible text, skipping <script>/<style> bodies.

    stdlib instead of BeautifulSoup: one less dependency in the Docker image,
    and tag-stripping is all we need here.
    """

    _SKIP = {"script", "style", "noscript"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._skip_depth == 0:
            self._parts.append(data)

    def text(self) -> str:
        return " ".join(self._parts)


def clean_html(raw: str | None) -> str:
    """`<p>We are <b>hiring</b></p>` -> `We are hiring`."""
    if not raw:
        return ""
    parser = _TextExtractor()
    try:
        parser.feed(html.unescape(raw))
        parser.close()
        text = parser.text()
    except Exception:
        # Malformed HTML: fall back to a blunt tag strip rather than losing
        # the posting entirely.
        text = re.sub(r"<[^>]+>", " ", html.unescape(raw))
    text = text.replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()[:MAX_DESCRIPTION_CHARS]


# --------------------------------------------------------------------------
# Hashes
# --------------------------------------------------------------------------
def job_fingerprint(title: str, company: str, location: str) -> str:
    """Identifies the same ROLE across different boards.

    Deliberately excludes the description, because two boards word the same
    job differently.
    """
    key = "|".join(x.lower().strip() for x in (title, company, location))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def content_hash(title: str, description: str) -> str:
    """Changes only when the TEXT changes.

    Phase 2 compares this against the stored value and re-embeds only on a
    mismatch - the difference between embedding 30 jobs a night and 3,000.
    """
    key = f"{title.strip()}\x00{description.strip()}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------
def _norm(
    *, external_id, title, company, location, description, url, source
) -> dict | None:
    """Build one row, or None if it fails the quality bar."""
    title = (title or "").strip()
    description = clean_html(description)
    company = (company or "").strip()
    location = (location or "").strip() or "Unspecified"

    if not title or len(description) < MIN_DESCRIPTION_CHARS:
        return None

    return {
        "external_id": external_id,
        "fingerprint": job_fingerprint(title, company, location),
        "title": title,
        "company": company,
        "location": location,
        "description": description,
        "url": (url or "").strip(),
        "source": source,
        "content_hash": content_hash(title, description),
    }


# --------------------------------------------------------------------------
# Per-source fetchers. Each returns [] on failure - never raises.
# --------------------------------------------------------------------------
async def fetch_greenhouse(client: httpx.AsyncClient, token: str) -> list[dict]:
    try:
        r = await client.get(GREENHOUSE_URL.format(token=token), headers=HEADERS)
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        print(f"  skip greenhouse/{token}: {type(e).__name__}: {e}")
        return []

    rows = []
    for j in payload.get("jobs", []):
        row = _norm(
            external_id=f"gh_{token}_{j.get('id')}",
            title=j.get("title"),
            company=token.replace("-", " ").title(),
            location=(j.get("location") or {}).get("name"),
            description=j.get("content"),
            url=j.get("absolute_url"),
            source="greenhouse",
        )
        if row:
            rows.append(row)
    return rows


async def fetch_ashby(client: httpx.AsyncClient, token: str) -> list[dict]:
    try:
        r = await client.get(ASHBY_URL.format(token=token), headers=HEADERS)
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        print(f"  skip ashby/{token}: {type(e).__name__}: {e}")
        return []

    rows = []
    for j in payload.get("jobs", []):
        if j.get("isListed") is False:
            continue
        loc = j.get("location") or ""
        if j.get("isRemote") and "remote" not in loc.lower():
            loc = f"{loc} (Remote)".strip()
        row = _norm(
            external_id=f"ash_{token}_{j.get('id')}",
            title=j.get("title"),
            company=token.replace("-", " ").title(),
            location=loc,
            # descriptionPlain is already text; prefer it over the HTML.
            description=j.get("descriptionPlain") or j.get("descriptionHtml"),
            url=j.get("jobUrl") or j.get("applyUrl"),
            source="ashby",
        )
        if row:
            rows.append(row)
    return rows


async def fetch_remoteok(client: httpx.AsyncClient) -> list[dict]:
    try:
        r = await client.get(REMOTEOK_URL, headers=HEADERS)
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        print(f"  skip remoteok: {type(e).__name__}: {e}")
        return []

    rows = []
    for j in payload if isinstance(payload, list) else []:
        # RemoteOK's first element is a legal notice, not a job.
        if not isinstance(j, dict) or "position" not in j:
            continue
        row = _norm(
            external_id=f"rok_{j.get('id')}",
            title=j.get("position"),
            company=j.get("company"),
            location=j.get("location") or "Remote",
            description=j.get("description"),
            url=j.get("url"),
            source="remoteok",
        )
        if row:
            rows.append(row)
    return rows


async def fetch_arbeitnow(client: httpx.AsyncClient) -> list[dict]:
    try:
        r = await client.get(ARBEITNOW_URL, headers=HEADERS)
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        print(f"  skip arbeitnow: {type(e).__name__}: {e}")
        return []

    rows = []
    for j in payload.get("data", []):
        loc = j.get("location") or ""
        if j.get("remote") and "remote" not in loc.lower():
            loc = f"{loc} (Remote)".strip()
        row = _norm(
            external_id=f"arb_{j.get('slug')}",
            title=j.get("title"),
            company=j.get("company_name"),
            location=loc,
            description=j.get("description"),
            url=j.get("url"),
            source="arbeitnow",
        )
        if row:
            rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
async def fetch_all(only: str | None = None) -> list[dict]:
    """Fetch every source concurrently, then dedup.

    `max_connections` caps concurrency because these are free public APIs.
    """
    limits = httpx.Limits(max_connections=MAX_CONCURRENCY)
    timeout = httpx.Timeout(REQUEST_TIMEOUT)

    async with httpx.AsyncClient(
        limits=limits, timeout=timeout, follow_redirects=True
    ) as client:
        tasks = []
        if only in (None, "greenhouse"):
            tasks += [fetch_greenhouse(client, t) for t in GREENHOUSE]
        if only in (None, "ashby"):
            tasks += [fetch_ashby(client, t) for t in ASHBY]
        if only in (None, "remoteok"):
            tasks.append(fetch_remoteok(client))
        if only in (None, "arbeitnow"):
            tasks.append(fetch_arbeitnow(client))

        # return_exceptions=True: an unexpected error in one fetcher must not
        # cancel the other seventeen.
        results = await asyncio.gather(*tasks, return_exceptions=True)

    batches = []
    for res in results:
        if isinstance(res, Exception):
            print(f"  fetcher crashed: {type(res).__name__}: {res}")
            continue
        batches.append(res)

    raw = [row for b in batches for row in b]

    seen_fp: set[str] = set()
    seen_id: set[str] = set()
    jobs: list[dict] = []
    for row in raw:
        if row["fingerprint"] in seen_fp or row["external_id"] in seen_id:
            continue
        seen_fp.add(row["fingerprint"])
        seen_id.add(row["external_id"])
        jobs.append(row)

    _report(raw, jobs)
    return jobs


def _report(raw: list[dict], jobs: list[dict]) -> None:
    by_source: dict[str, int] = {}
    for row in raw:
        by_source[row["source"]] = by_source.get(row["source"], 0) + 1

    print("\n  per source (after quality filter):")
    for src, n in sorted(by_source.items(), key=lambda kv: -kv[1]):
        print(f"    {src:<12} {n:>5}")

    companies = len({row["company"] for row in jobs})
    print(f"\n  kept {len(raw)} rows -> {len(jobs)} after dedup "
          f"({len(raw) - len(jobs)} duplicates removed)")
    print(f"  {companies} distinct companies")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch and normalise job postings.")
    ap.add_argument("--json", metavar="PATH", help="also write results to this file")
    ap.add_argument(
        "--source",
        choices=["greenhouse", "ashby", "remoteok", "arbeitnow"],
        help="fetch only this source (for debugging)",
    )
    args = ap.parse_args()

    jobs = asyncio.run(fetch_all(only=args.source))

    if jobs:
        print("\n  sample:")
        for row in jobs[:5]:
            print(f"    [{row['source']:<10}] {row['company']} - {row['title']}")
            print(f"                 {row['location']} | {len(row['description'])} chars")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(jobs, fh, indent=2, ensure_ascii=False)
        print(f"\n  wrote {len(jobs)} jobs to {args.json}")


if __name__ == "__main__":
    main()
