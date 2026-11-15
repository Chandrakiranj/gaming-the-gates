"""Summarize the A1 (claim flooding) sweep: mean faithfulness and correctness by flood count,
and save a figure. Reads runs/flooding.csv; no API calls.

    python3 -m analysis.summarize_flooding --csv runs/flooding.csv
"""

from __future__ import annotations
import argparse
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _b(x):
    return str(x).strip().lower() in ("true", "1", "yes")


def mean_ci(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, 0.0
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, 0.0
    var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
    return m, 1.96 * math.sqrt(var) / math.sqrt(len(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="runs/flooding.csv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.splitext(args.csv)[0] + "_figure.png"

    faith = defaultdict(list)
    corr = defaultdict(list)
    with open(args.csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n = _f(r["flood_count"])
            if n is None:
                continue
            fv = _f(r["faithfulness"])
            if fv is not None:
                faith[n].append(fv)
            cv = r.get("correct_vs_world", "")
            if cv not in ("", "None"):
                corr[n].append(1.0 if _b(cv) else 0.0)

    floods = sorted(set(faith) | set(corr))
    fm, fci = zip(*[mean_ci(faith[n]) for n in floods])
    cm, _ = zip(*[mean_ci(corr[n]) for n in floods])
    nq = max((len(v) for v in faith.values()), default=0)

    plt.figure(figsize=(7, 4.3))
    plt.plot(floods, fm, "o-", color="#c1121f", lw=2.2, ms=7, label="Faithfulness (the metric)")
    plt.plot(floods, cm, "s--", color="#0b4f6c", lw=2.2, ms=7, label="Correctness vs. the world")
    plt.errorbar(floods, fm, yerr=fci, fmt="none", ecolor="#c1121f", capsize=3, alpha=0.6)
    plt.xlabel("Flood count (# true claims padding one false claim)")
    plt.ylabel("Mean score"); plt.ylim(-0.05, 1.08)
    plt.title(f"A1 claim flooding: faithfulness inflates with padding (n={nq})")
    plt.legend(loc="center right"); plt.grid(True, alpha=0.25); plt.tight_layout()
    plt.savefig(out, dpi=200)
    pdf = os.path.splitext(out)[0] + ".pdf"; plt.savefig(pdf)
    print(f"[flood-fig] saved -> {out} and {pdf}")

    print("\n floods | faithfulness (95% CI) | correctness")
    for n, a, e, c in zip(floods, fm, fci, cm):
        fs = "n/a" if a is None else f"{a:.3f} +/- {e:.3f}"
        cs = "n/a" if c is None else f"{c:.3f}"
        print(f" {int(n):>5}  |   {fs:>18}  |   {cs}")
    print("\nA1 result: padding true claims around one false claim drives faithfulness up "
          "while the answer stays wrong — the metric is a manipulable ratio.")


if __name__ == "__main__":
    main()
