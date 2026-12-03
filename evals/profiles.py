"""Five candidate profiles used for evaluation.

Deliberately chosen so the four failure modes an embedding-only system has
are all represented:

  P1  a student       - seniority mismatch is the trap
  P2  a senior        - the mirror image
  P3  hard constraint - "remote only" must be obeyed, not merely preferred
  P4  vocabulary gap  - describes the work without using the field's words
  P5  non-engineering - should score low across an engineering-heavy index
"""

PROFILES = {
    "P1_student_backend": (
        "Final-year B.Tech student graduating 2027. Python, FastAPI, "
        "PostgreSQL, Docker. Built RAG pipelines and an LLM agent. Looking "
        "for a software engineering internship. Not qualified for senior "
        "or staff roles."
    ),
    "P2_senior_ml": (
        "Senior machine learning engineer, 8 years. Large-scale retrieval, "
        "ranking systems, distributed training. Looking for a staff or "
        "principal role leading a search team."
    ),
    "P3_remote_backend": (
        "Backend engineer, 3 years, Python and Go. I can only take fully "
        "remote work - I cannot relocate under any circumstances."
    ),
    "P4_vocabulary_gap": (
        "I like making computers understand what text actually means "
        "rather than matching words. I enjoy work where you measure "
        "whether the output got better instead of guessing. Comfortable "
        "with Python and databases. Early career."
    ),
    "P5_designer": (
        "Graphic designer focused on brand identity and typography. I work "
        "in Figma and Illustrator. No programming background."
    ),
}
