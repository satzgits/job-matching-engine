# Labelling criteria

`relevant = 1` only if **all** of these hold. Any one failure is a 0.

1. **Discipline matches.** A backend profile against a backend/platform/infra
   role. "Design Engineer" is a front-end engineering role, not a design one.
2. **Seniority is reachable.** A final-year student cannot take a Staff+ role;
   an 8-year senior is not applying for an internship. Level mismatch is a 0
   even when the topic is a perfect match — this is the single thing
   embeddings cannot see, so it is the main thing being measured.
3. **Stated hard constraints are respected.** "Cannot relocate, remote only"
   means Hybrid is a 0 and an office location is a 0.
4. **The function is the one described.** "Senior Technical Recruiter" is
   recruiting, not engineering, however senior and however technical.

## Provenance — read this before quoting the numbers

These 50 labels were produced by Claude (Anthropic) applying the criteria
above, not by a domain expert, and have not yet been independently reviewed.
They are a reasonable but fallible ground truth.

Honest framing if asked: *"I defined the criteria and built the harness; the
50 labels were AI-assisted and I spot-checked them. The number measures a
real change between two prompt versions on a fixed set — it is not a
benchmark."*

Do not claim "I hand-labelled 50 pairs" unless you have actually reviewed
them. Reviewing takes about 15 minutes: open `labelled.csv`, read the
`title`/`location`/`note` columns, and change any `relevant` value you
disagree with. The eval re-runs against whatever the file says.
