"""Measure Stage 1 against Stage 2 on the labelled set.

    python evals/run_eval.py              # both stages
    python evals/run_eval.py --stage1     # no LLM calls, free

The question this answers: does the expensive re-rank actually earn its
cost, or do the embeddings already order things well enough?

precision@k = of the top k shown, what fraction were labelled relevant.
That is what a user sees - nobody scrolls past the first few.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rerank import rerank            # noqa: E402
from app.retrieve import recall          # noqa: E402
from evals.profiles import PROFILES      # noqa: E402

HERE = Path(__file__).parent


def load_labels() -> dict[tuple[str, int], int]:
    out = {}
    with (HERE / "labelled.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["relevant"].strip() in {"0", "1"}:
                out[(r["profile_id"], int(r["job_id"]))] = int(r["relevant"])
    return out


def precision_at_k(ranked_ids, labels, pid, k):
    """Unlabelled jobs are excluded, not counted as irrelevant.

    Counting them as 0 would punish the re-ranker for surfacing something
    nobody judged - which is exactly what a good re-ranker might do.
    """
    judged = [labels[(pid, j)] for j in ranked_ids[:k] if (pid, j) in labels]
    return (sum(judged) / len(judged)) if judged else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", action="store_true", help="skip the LLM")
    ap.add_argument("--k", type=int, nargs="*", default=[3, 5, 10])
    args = ap.parse_args()

    labels = load_labels()
    print(f"  {len(labels)} labelled pairs, "
          f"{sum(labels.values())} positive\n")

    rows, s1_all, s2_all = [], {k: [] for k in args.k}, {k: [] for k in args.k}
    recall_hits = recall_total = 0

    for pid, profile in PROFILES.items():
        cands = recall(profile, k=50)
        s1_ids = [c["id"] for c in cands]

        # recall@50: of everything labelled relevant for this profile, how
        # much did Stage 1 even surface? Stage 2 can never recover a miss.
        rel = {j for (p, j), v in labels.items() if p == pid and v == 1}
        recall_hits += len(rel & set(s1_ids))
        recall_total += len(rel)

        s2_ids = []
        if not args.stage1:
            t0 = time.perf_counter()
            s2_ids = [r.job_id for r in rerank(profile, cands, top_k=10)]
            took = time.perf_counter() - t0
            time.sleep(max(0.0, 2.5 - took))   # stay under 30 req/min

        line = {"profile": pid}
        for k in args.k:
            p1 = precision_at_k(s1_ids, labels, pid, k)
            line[f"s1@{k}"] = p1
            s1_all[k].append(p1)
            if s2_ids:
                p2 = precision_at_k(s2_ids, labels, pid, k)
                line[f"s2@{k}"] = p2
                s2_all[k].append(p2)
        rows.append(line)

    fmt = lambda v: "  --  " if v is None else f" {v:.2f} "   # noqa: E731
    head = f"  {'profile':<22}" + "".join(
        f"{'s1@'+str(k):>7}{'s2@'+str(k):>7}" for k in args.k)
    print(head)
    print("  " + "-" * (len(head) - 2))
    for r in rows:
        print(f"  {r['profile']:<22}" + "".join(
            f"{fmt(r.get(f's1@{k}')):>7}{fmt(r.get(f's2@{k}')):>7}"
            for k in args.k))

    print("\n  MEAN")
    summary = {}
    for k in args.k:
        m1, m2 = mean(s1_all[k]), mean(s2_all[k]) if s2_all[k] else None
        summary[f"stage1_p@{k}"] = round(m1, 4)
        if m2 is not None and m2 == m2:
            summary[f"stage2_p@{k}"] = round(m2, 4)
            delta = m2 - m1
            arrow = "improved" if delta > 0.001 else (
                    "no change" if abs(delta) <= 0.001 else "WORSE")
            print(f"    precision@{k:<3} stage1 {m1:.3f} -> stage2 {m2:.3f}"
                  f"   ({delta:+.3f}, {arrow})")
        else:
            print(f"    precision@{k:<3} stage1 {m1:.3f}")

    r50 = recall_hits / recall_total if recall_total else float("nan")
    summary["recall_at_50"] = round(r50, 4)
    print(f"\n    recall@50      {r50:.3f}  "
          f"({recall_hits}/{recall_total} relevant jobs surfaced by stage 1)")
    print("      Stage 2 can only reorder what Stage 1 found. A miss here"
          "\n      is unrecoverable, which is why it is measured separately.")

    out = HERE / "results.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
