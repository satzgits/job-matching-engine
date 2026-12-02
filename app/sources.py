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

GREENHOUSE = ["anthropic", "scaleai", "databricks", "ramp", "vercel", "groww"]

ASHBY = [
    "openai", "mercor", "cohere", "deepgram", "sarvam", "perplexity",
    "modal", "elevenlabs", "harvey", "decagon", "sierra",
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
}


def display_name(token: str) -> str:
    """Board token -> human-readable company name."""
    return DISPLAY_NAMES.get(token.lower(), token.replace("-", " ").title())
