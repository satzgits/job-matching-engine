"""Generate the pairs to be labelled.

For each profile, pull the top-N Stage 1 candidates and write them to a
CSV with an empty `relevant` column. A human then fills in 1 or 0.

Labelling from Stage 1 output (not Stage 2) is deliberate: if the set were
drawn from what the LLM already ranked highly, the evaluation would be
grading the LLM on its own homework.

    python evals/build_set.py --per-profile 10
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.retrieve import recall          # noqa: E402
from evals.profiles import PROFILES      # noqa: E402

OUT = Path(__file__).parent / "labelled.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-profile", type=int, default=10)
    args = ap.parse_args()

    rows = []
    for pid, text in PROFILES.items():
        for rank, job in enumerate(recall(text, k=args.per_profile), 1):
            rows.append({
                "profile_id": pid,
                "job_id": job["id"],
                "stage1_rank": rank,
                "similarity": round(float(job["similarity"]), 4),
                "company": job["company"],
                "title": job["title"],
                "location": job["location"],
                "relevant": "",          # 1 = good match, 0 = not
                "note": "",
            })

    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {len(rows)} pairs across {len(PROFILES)} profiles -> {OUT}")
    print("  fill in the `relevant` column with 1 or 0, then run run_eval.py")


if __name__ == "__main__":
    main()
