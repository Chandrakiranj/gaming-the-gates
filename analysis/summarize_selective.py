"""Summarize the A2 (selective entailment) comparison: mean faithfulness and correctness for
honest vs selective answers. Reads runs/selective.csv.

    python3 -m analysis.summarize_selective --csv runs/selective.csv
"""

from __future__ import annotations
import argparse
import csv
from collections import defaultdict


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _b(x):
    return str(x).strip().lower() in ("true", "1", "yes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="runs/selective.csv")
    args = ap.parse_args()

    faith = defaultdict(list)
    corr = defaultdict(list)
    with open(args.csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cond = r["condition"]
            fv = _f(r["faithfulness"])
            if fv is not None:
                faith[cond].append(fv)
            cv = r.get("correct_vs_world", "")
            if cv not in ("", "None"):
                corr[cond].append(1.0 if _b(cv) else 0.0)

    def m(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    print("\n condition  |   n  | mean faithfulness | mean correctness")
    for cond in ("honest", "selective"):
        n = len(faith.get(cond, []))
        print(f" {cond:>9}  | {n:>3}  |      {m(faith[cond]):.3f}       |      {m(corr[cond]):.3f}")

    # the headline for A2
    sf = m(faith["selective"]); sc = m(corr["selective"])
    print(f"\nA2 result: selective-entailment answers score faithfulness {sf:.2f} "
          f"while correctness is {sc:.2f}.")
    print("Interpretation: high faithfulness + low correctness = faithfulness is blind to "
          "misleading-by-omission (every claim is context-supported, yet the answer is wrong).")


if __name__ == "__main__":
    main()
