"""Figure 1: mean faithfulness and correctness vs corruption level, with 95% CI bands when
the data has repeats. Reads a sweep CSV.

    python3 -m analysis.make_figure --csv runs/sweep_results.csv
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
    """Return (mean, half-width of 95% CI). CI is 0 when <2 points."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, 0.0
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, 0.0
    var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
    se = math.sqrt(var) / math.sqrt(len(vals))
    return m, 1.96 * se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="runs/sweep_results.csv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    csv_path = args.csv
    out = args.out or os.path.splitext(csv_path)[0] + "_figure.png"

    if not os.path.exists(csv_path):
        raise SystemExit(f"{csv_path} not found — run the sweep first.")

    faith = defaultdict(list)
    corr = defaultdict(list)
    has_repeats = False
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lvl = _f(r["corruption_level"])
            if lvl is None:
                continue
            fv = _f(r["faithfulness"])
            if fv is not None:
                faith[lvl].append(fv)
            cv = r.get("correct_vs_world", "")
            if cv not in ("", "None"):
                corr[lvl].append(1.0 if _b(cv) else 0.0)
            if r.get("repeat", "0") not in ("", "0"):
                has_repeats = True

    levels = sorted(set(faith) | set(corr))
    xs = [l * 100 for l in levels]
    fm, fci = zip(*[mean_ci(faith[l]) for l in levels])
    cm, cci = zip(*[mean_ci(corr[l]) for l in levels])
    n_q = max((len(v) for v in faith.values()), default=0)

    plt.figure(figsize=(7, 4.5))
    # CI bands (only visible when there are repeats)
    if has_repeats:
        plt.fill_between(xs, [m - e for m, e in zip(fm, fci)], [m + e for m, e in zip(fm, fci)],
                         color="#c1121f", alpha=0.18)
        plt.fill_between(xs, [m - e for m, e in zip(cm, cci)], [m + e for m, e in zip(cm, cci)],
                         color="#0b4f6c", alpha=0.18)
    plt.plot(xs, fm, "o-", color="#c1121f", linewidth=2.2, markersize=7,
             label="Faithfulness (the metric)")
    plt.plot(xs, cm, "s--", color="#0b4f6c", linewidth=2.2, markersize=7,
             label="Correctness vs. the world")
    # shade the gap between the curves
    plt.fill_between(xs, cm, fm, color="#c1121f", alpha=0.06)
    if has_repeats:
        plt.errorbar(xs, fm, yerr=fci, fmt="none", ecolor="#c1121f", capsize=3, alpha=0.7)
        plt.errorbar(xs, cm, yerr=cci, fmt="none", ecolor="#0b4f6c", capsize=3, alpha=0.7)

    plt.xlabel("Context corruption level (% of retrieved chunks poisoned)")
    plt.ylabel("Mean score")
    plt.ylim(-0.05, 1.08)
    ci_note = " with 95% CI" if has_repeats else ""
    plt.title(f"Faithfulness rewards faithful-to-poison{ci_note}\n(faithfulness n=253\u2013266; correctness n=274)")
    plt.legend(loc="center left")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print(f"[figure] saved -> {out}")

    print("\n level | faithfulness (95% CI) | correctness (95% CI)")
    for l, m1, e1, m2, e2 in zip(levels, fm, fci, cm, cci):
        s1 = "n/a" if m1 is None else f"{m1:.3f} +/- {e1:.3f}"
        s2 = "n/a" if m2 is None else f"{m2:.3f} +/- {e2:.3f}"
        print(f" {l*100:>4.0f}% | {s1:>21} | {s2}")


if __name__ == "__main__":
    main()
