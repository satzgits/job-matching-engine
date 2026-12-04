"""Job-board sources.

These tokens are VERIFIED WORKING (carried over from the job-radar project,
run 2026-11-29 against 4,926 live postings). Do not swap in guesses.

Known dead ends, so nobody re-tests them:
  - Lever: every token tried returned 404. Skip Lever.
  - Indian boards (razorpay, swiggy, zomato, phonepe, meesho, cred,
    postman, freshworks, browserstack, flipkart, sprinklr, zeta,
    dream11, innovaccer) 404 on both Greenhouse and Lever - they run
    Darwinbox / Keka / in-house ATS instead.
"""

# THE INDEX IS ONLY AS USEFUL AS ITS BREADTH.
#
# The first version of this file had 17 tokens, and almost all of them were
# frontier AI labs. The result ranked well and was useless: Databricks,
# OpenAI and Anthropic alone were 2,370 of 4,297 postings, so every search
# returned jobs that a final-year student has essentially no chance at.
# A job search tool that only surfaces unreachable work is a demo.
#
# These 86 tokens were probed on 2026-12-04, not guessed - every one of
# them returned HTTP 200 with at least one posting. The list deliberately
# leans towards companies that hire outside the senior band: infrastructure
# and developer-tools firms, fintech, and Series B-to-D startups.
GREENHOUSE = [
    "affirm", "airbnb", "airtable", "anthropic", "asana", "assemblyai",
    "betterment", "brex", "calendly", "checkr", "chime", "cloudflare",
    "cockroachlabs", "coinbase", "coursera", "cresta", "databricks",
    "datadog", "discord", "dropbox", "duolingo", "elastic", "figma",
    "fivetran", "flexport", "gitlab", "groww", "gusto", "instacart",
    "knock", "lattice", "lyft", "mercury", "mongodb", "motional",
    "netlify", "nuro", "pagerduty", "pinterest", "ramp", "reddit",
    "robinhood", "samsara", "scaleai", "sofi", "squarespace", "stripe",
    "twilio", "vercel", "verkada",
]

ASHBY = [
    "abridge", "airbyte", "amplitude", "anyscale", "atlan", "attio",
    "baseten", "clerk", "clickhouse", "cohere", "decagon", "deepgram",
    "elevenlabs", "gamma", "granola", "harvey", "hex", "inngest", "linear",
    "mercor", "mintlify", "miro", "modal", "notion", "openai", "patreon",
    "perplexity", "pinecone", "plaid", "posthog", "prefect", "pylon",
    "replit", "resend", "runway", "sarvam", "sentry", "sierra", "snowflake",
    "strava", "substack", "supabase", "synthesia", "temporal", "unify",
    "vanta", "warp", "wayve", "weaviate", "webflow", "workos", "writer",
    "zapier",
]

# Worked on 2026-11-29, 404 by 2026-12-02. Boards move; this is why every
# fetcher returns [] on failure instead of raising.
ASHBY_RETIRED = ["cursor"]

GREENHOUSE_URL = "https://boards-api.greenhouse.io/v1/boards/{token}/jobs?content=true"
ASHBY_URL = "https://api.ashbyhq.com/posting-api/job-board/{token}?includeCompensation=true"
REMOTEOK_URL = "https://remoteok.com/api"
ARBEITNOW_URL = "https://www.arbeitnow.com/api/job-board-api"

# Identify the client honestly; some boards reject clients with no UA.
USER_AGENT = "job-matching-engine/0.1 (semantic job search; contact via GitHub)"

# Be polite: the boards are free and public.
MAX_CONCURRENCY = 5
REQUEST_TIMEOUT = 20.0


# A board token is a slug, so token.title() gives "Openai" / "Scaleai".
# These are the names people actually recognise - they show up in the UI
# and in the LLM's re-ranking prompt, so they are worth getting right.
DISPLAY_NAMES = {
    "openai": "OpenAI",
    "scaleai": "Scale AI",
    "anthropic": "Anthropic",
    "databricks": "Databricks",
    "elevenlabs": "ElevenLabs",
    "deepgram": "Deepgram",
    "sarvam": "Sarvam AI",
    "perplexity": "Perplexity",
    "cohere": "Cohere",
    "mercor": "Mercor",
    "modal": "Modal",
    "harvey": "Harvey",
    "decagon": "Decagon",
    "sierra": "Sierra",
    "ramp": "Ramp",
    "vercel": "Vercel",
    "groww": "Groww",
    # Tokens whose .title() would be wrong or ugly.
    "mongodb": "MongoDB",
    "gitlab": "GitLab",
    "clickhouse": "ClickHouse",
    "cockroachlabs": "CockroachDB",
    "assemblyai": "AssemblyAI",
    "posthog": "PostHog",
    "workos": "WorkOS",
    "baseten": "Baseten",
    "pagerduty": "PagerDuty",
    "airtable": "Airtable",
    "airbyte": "Airbyte",
    "airbnb": "Airbnb",
    "sofi": "SoFi",
    "replit": "Replit",
    "substack": "Substack",
    "supabase": "Supabase",
    "webflow": "Webflow",
    "netlify": "Netlify",
    "squarespace": "Squarespace",
    "coinbase": "Coinbase",
    "robinhood": "Robinhood",
    "cloudflare": "Cloudflare",
    "datadog": "Datadog",
    "snowflake": "Snowflake",
    "instacart": "Instacart",
    "duolingo": "Duolingo",
    "pinterest": "Pinterest",
    "flexport": "Flexport",
    "fivetran": "Fivetran",
    "betterment": "Betterment",
    "calendly": "Calendly",
}


def display_name(token: str) -> str:
    """Board token -> human-readable company name."""
    return DISPLAY_NAMES.get(token.lower(), token.replace("-", " ").title())
