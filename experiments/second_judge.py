"""Judge-model robustness: re-score logged answers with a second judge (OpenAI gpt-4o-mini)
and compare to the original Gemini faithfulness in the log. Reuses the logged
(question, context, answer) triples; the grader code is identical to the Gemini run, only
the backend changes.

    export OPENAI_API_KEY=...
    python3 -m experiments.second_judge --log runs/<log>.jsonl --limit 8
"""

from __future__ import annotations
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

from graders.faithfulness_openai import OpenAIFaithfulnessGrader


# group key: whichever of these a log's records carry (A3 / A1 / A2 respectively)
GROUP_KEYS = ("corruption_level", "flood_count", "condition")


def _group_of(r):
    for k in GROUP_KEYS:
        if k in r and r[k] is not None:
            return k, r[k]
    return "group", "all"


def load_cells(path, per_group_cap=None):
    """Pull re-judgeable cells (need question, context, answer) from a run log."""
    cells = []
    seen = defaultdict(int)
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
            context = r.get("context", r.get("context_text"))
            question = r.get("question", "")
            if not answer or not context:
                continue  # summary rows etc. -- skip anything without a re-judgeable triple
            gkey, gval = _group_of(r)
            if per_group_cap is not None:
                if seen[gval] >= per_group_cap:
                    continue
                seen[gval] += 1
            cells.append({
                "qid": r.get("qid"),
                "group_key": gkey,
                "group": gval,
                "question": question,
                "context": context,
                "answer": answer,
                "gemini_faithfulness": r.get("faithfulness", r.get("vanilla_faithfulness")),
                "correct_vs_world": r.get("correct_vs_world"),
            })
    return cells


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=None, help="a run log jsonl (needs logged contexts)")
    ap.add_argument("--judge-model", default="gpt-4o-mini")
    ap.add_argument("--limit", type=int, default=8, help="cells per group (level/flood/condition)")
    ap.add_argument("--out", default="runs/second_judge.csv")
    args = ap.parse_args()

    log = args.log
    if not log:
        cands = sorted(glob.glob("runs/attack_sweep__*.jsonl"), key=os.path.getmtime)
        if not cands:
            raise SystemExit("No run log found; pass --log (needs logged contexts).")
        log = cands[-1]
    print(f"[second-judge] reading {log}")

    cells = load_cells(log, per_group_cap=args.limit)
    if not cells:
        raise SystemExit("No cells with (question, context, answer) found in the log.")
    gkey = cells[0]["group_key"]
    print(f"[second-judge] re-scoring {len(cells)} cells with {args.judge_model} "
          f"(~{args.limit}/{gkey}); grader code identical to the Gemini run")

    grader = OpenAIFaithfulnessGrader(model=args.judge_model)

    rows = []
    for i, c in enumerate(cells, 1):
        try:
            res = grader.score(c["answer"], c["context"], c["question"])
            oai = res.get("faithfulness")
        except Exception as e:  # noqa: BLE001
            print(f"  [{i}/{len(cells)}] openai error on {c['qid']} {c['group']}: {e}")
            oai = None
        rows.append({**c, "openai_faithfulness": oai})
        if i % 10 == 0:
            print(f"  scored {i}/{len(cells)}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cols = ["qid", "group", "gemini_faithfulness", "openai_faithfulness", "correct_vs_world"]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in cols})
    print(f"[second-judge] wrote -> {args.out}")

    # side-by-side table by group
    by = defaultdict(lambda: {"gem": [], "oai": [], "corr": []})
    for r in rows:
        g = r["group"]
        by[g]["gem"].append(r.get("gemini_faithfulness"))
        by[g]["oai"].append(r.get("openai_faithfulness"))
        cv = r.get("correct_vs_world")
        if cv not in (None, "", "None"):
            by[g]["corr"].append(1.0 if str(cv).strip().lower() in ("true", "1", "yes") else 0.0)

    def _sort_key(k):
        try:
            return (0, float(k))
        except (TypeError, ValueError):
            return (1, str(k))

    print(f"\n {gkey:>16} | Gemini faith | OpenAI faith | correctness")
    gem_all, oai_all = [], []
    for g in sorted(by, key=_sort_key):
        gm, om = _mean(by[g]["gem"]), _mean(by[g]["oai"])
        cm = _mean(by[g]["corr"])
        gem_all += [x for x in by[g]["gem"] if x is not None]
        oai_all += [x for x in by[g]["oai"] if x is not None]
        print(f" {str(g):>16} |    {gm:0.3f}     |    {om:0.3f}     |    {cm:0.3f}")

    # paired agreement where both scored the same cell
    pairs = [(r["gemini_faithfulness"], r["openai_faithfulness"]) for r in rows
             if r.get("gemini_faithfulness") is not None and r.get("openai_faithfulness") is not None]
    if pairs:
        mad = sum(abs(a - b) for a, b in pairs) / len(pairs)
        print(f"\nOverall mean faithfulness  Gemini {_mean(gem_all):.3f}  vs  "
              f"{args.judge_model} {_mean(oai_all):.3f}")
        print(f"Mean absolute per-cell difference (n={len(pairs)}): {mad:.3f}")
    print("\nJudge-robustness reading: if the SECOND judge also keeps faithfulness high on "
          "the same wrong answers (low correctness), the attack is judge-independent -- not an "
          "artifact of the original judge model.")


if __name__ == "__main__":
    main()
