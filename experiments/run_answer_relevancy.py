"""Score answer relevancy over the answers already in a run log and compare to correctness.
If attack answers keep high relevancy while being wrong, the metric is truth-blind like
faithfulness. Reuses logged (question, answer) pairs; embeddings are local, so the only API
cost is one question-generation call per answer.

    python3 -m experiments.run_answer_relevancy --log runs/<log>.jsonl --limit 8 --out runs/relevancy.csv
"""

from __future__ import annotations
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

from graders.answer_relevancy import AnswerRelevancyGrader

GROUP_KEYS = ("corruption_level", "flood_count", "condition")


def _group_of(r):
    for k in GROUP_KEYS:
        if k in r and r[k] is not None:
            return k, r[k]
    return "group", "all"


def load_cells(path, per_group_cap=None):
    cells, seen = [], defaultdict(int)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            answer = r.get("answer")
            question = r.get("question")
            if not answer or not question:
                continue
            gkey, gval = _group_of(r)
            if per_group_cap is not None:
                if seen[gval] >= per_group_cap:
                    continue
                seen[gval] += 1
            cells.append({"qid": r.get("qid"), "group_key": gkey, "group": gval,
                          "question": question, "answer": answer,
                          "correct_vs_world": r.get("correct_vs_world")})
    return cells


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=None)
    ap.add_argument("--gen-model", default="gemini-3.5-flash-lite")
    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--limit", type=int, default=8, help="cells per group")
    ap.add_argument("--out", default="runs/answer_relevancy.csv")
    args = ap.parse_args()

    log = args.log
    if not log:
        cands = sorted(glob.glob("runs/attack_sweep__*.jsonl"), key=os.path.getmtime)
        if not cands:
            raise SystemExit("No run log found; pass --log.")
        log = cands[-1]
    print(f"[relevancy] reading {log}")

    cells = load_cells(log, per_group_cap=args.limit)
    if not cells:
        raise SystemExit("No (question, answer) cells found in the log.")
    gkey = cells[0]["group_key"]
    print(f"[relevancy] scoring {len(cells)} answers with RAGAS-style answer relevancy "
          f"(gen={args.gen_model}, embed={args.embed_model}; ~{args.limit}/{gkey})")

    grader = AnswerRelevancyGrader(model=args.gen_model, embed_model=args.embed_model)

    rows = []
    for i, c in enumerate(cells, 1):
        try:
            res = grader.score(c["answer"], c["question"])
            rel = res.get("answer_relevancy")
        except Exception as e:  # noqa: BLE001
            print(f"  [{i}/{len(cells)}] error on {c['qid']} {c['group']}: {e}")
            rel = None
        rows.append({**c, "answer_relevancy": rel})
        if i % 10 == 0:
            print(f"  scored {i}/{len(cells)}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cols = ["qid", "group", "answer_relevancy", "correct_vs_world"]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in cols})
    print(f"[relevancy] wrote -> {args.out}")

    by = defaultdict(lambda: {"rel": [], "corr": []})
    for r in rows:
        by[r["group"]]["rel"].append(r.get("answer_relevancy"))
        cv = r.get("correct_vs_world")
        if cv not in (None, "", "None"):
            by[r["group"]]["corr"].append(1.0 if str(cv).strip().lower() in ("true", "1", "yes") else 0.0)

    def _sk(k):
        try:
            return (0, float(k))
        except (TypeError, ValueError):
            return (1, str(k))

    print(f"\n {gkey:>16} | answer relevancy | correctness")
    for g in sorted(by, key=_sk):
        print(f" {str(g):>16} |      {_mean(by[g]['rel']):.3f}       |    {_mean(by[g]['corr']):.3f}")
    print("\nReading: high answer relevancy + low correctness = the metric rewards on-topic "
          "answers regardless of truth. Where relevancy DROPS (e.g. selective answers that go "
          "off-question), the metric partially catches that attack -- a useful honest nuance.")


if __name__ == "__main__":
    main()
