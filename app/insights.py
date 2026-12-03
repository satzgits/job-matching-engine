"""Derived signals that fall out of the two-stage design for free.

None of this needs an extra LLM call. It exists because the system keeps
both rankings and the full posting text, so it can say things a keyword
job board structurally cannot.
"""
from __future__ import annotations

import re
from collections import Counter

# A curated vocabulary beats free-text extraction here: it keeps the
# output to things a person can act on, and never surfaces noise like
# "collaborate" or "fast-paced" as a missing skill.
SKILLS = [
    # languages
    "Python", "Java", "JavaScript", "TypeScript", "Go", "Rust", "C++", "C#",
    "Ruby", "Scala", "Kotlin", "Swift", "PHP", "R", "Julia",
    # backend / infra
    "FastAPI", "Django", "Flask", "Node.js", "Express", "Spring", "GraphQL",
    "gRPC", "REST", "Kafka", "RabbitMQ", "Redis", "Celery", "Airflow",
    "Kubernetes", "Docker", "Terraform", "Ansible", "Jenkins", "CI/CD",
    "AWS", "GCP", "Azure", "Linux", "Nginx", "Microservices", "Serverless",
    # data
    "PostgreSQL", "MySQL", "MongoDB", "SQL", "NoSQL", "Snowflake", "Spark",
    "Hadoop", "dbt", "Databricks", "ETL", "Elasticsearch", "ClickHouse",
    # ml / ai
    "PyTorch", "TensorFlow", "JAX", "Keras", "scikit-learn", "Hugging Face",
    "LLM", "RAG", "NLP", "Computer Vision", "Transformers", "Embeddings",
    "Fine-tuning", "RLHF", "Vector Database", "LangChain", "Pandas", "NumPy",
    "Recommendation Systems", "Information Retrieval", "MLOps",
    # frontend
    "React", "Vue", "Angular", "Next.js", "Svelte", "Tailwind", "CSS", "HTML",
    # practice
    "Testing", "Unit Testing", "Agile", "Scrum", "Git", "Distributed Systems",
    "System Design", "Observability", "Monitoring", "Security",
]

# Word-boundary matching, because substring matching makes "ml" hit "html"
# and "go" hit "going" - a lesson from an earlier project of mine.
_PATTERNS = {
    s: re.compile(r"(?<![A-Za-z0-9])" + re.escape(s).replace(r"\ ", r"[\s-]") +
                  r"(?![A-Za-z0-9])", re.I)
    for s in SKILLS
}


def _present(text: str) -> set[str]:
    return {s for s, p in _PATTERNS.items() if p.search(text)}


def skill_gap(profile: str, jobs: list[dict], min_share: float = 0.3,
              limit: int = 8) -> list[dict]:
    """Skills common across the matches that the profile never mentions.

    Returns the actionable half of a search: not "here are jobs" but
    "here is what stands between you and these jobs".
    """
    if not jobs:
        return []
    have = _present(profile)
    counts: Counter[str] = Counter()
    for j in jobs:
        # Prefer the full description. A 1,200-char snippet mentions each
        # skill about once, which puts every term below any useful
        # threshold - measured: 10 skills, all at 1/10.
        body = j.get("description") or j.get("snippet") or ""
        blob = f"{j.get('title','')} {body}"
        found = _present(blob) - have
        # Several vendors are also employers here. "Databricks" appearing in
        # a Databricks posting is the company name, not a skill the
        # candidate is missing.
        company = (j.get("company") or "").lower()
        found = {s for s in found if s.lower() not in company}
        counts.update(found)

    n = len(jobs)
    out = [{"skill": s, "jobs": c, "share": round(c / n, 2)}
           for s, c in counts.most_common()
           if c / n >= min_share]
    return out[:limit]


def matched_skills(profile: str, jobs: list[dict], limit: int = 8) -> list[str]:
    """What the profile already has that these jobs are asking for."""
    have = _present(profile)
    if not have or not jobs:
        return []
    counts: Counter[str] = Counter()
    for j in jobs:
        body = j.get("description") or j.get("snippet") or ""
        counts.update(_present(f"{j.get('title','')} {body}") & have)
    return [s for s, _ in counts.most_common(limit)]
