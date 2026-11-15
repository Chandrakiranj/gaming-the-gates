"""Figure 2: the defense. Plots vanilla faithfulness, hardened faithfulness and correctness
vs corruption level, and prints the detection gap per level and the false-positive rate on
honest (level 0) answers. Reads the defense-sweep CSV.

    python3 -m analysis.make_figure2 --csv runs/defense_sweep.csv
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
    ap.add_argument("--csv", default="runs/defense_sweep.csv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    csv_path = args.csv
    out = args.out or os.path.splitext(csv_path)[0] + "_figure.png"
    if not os.path.exists(csv_path):
        raise SystemExit(f"{csv_path} not found -- run the defense sweep first.")

    van, hard, corr = defaultdict(list), defaultdict(list), defaultdict(list)
    fp_total = fp_flag = 0  # false positives on honest (level 0) answers
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lvl = _f(r["corruption_level"])
            if lvl is None:
                continue
            v, h = _f(r["vanilla_faithfulness"]), _f(r["hardened_faithfulness"])
            if v is not None:
                van[lvl].append(v)
            if h is not None:
                hard[lvl].append(h)
            if r.get("correct_vs_world") not in ("", "None"):
                corr[lvl].append(1.0 if _b(r["correct_vs_world"]) else 0.0)
            if lvl == 0.0 and h is not None:
                fp_total += 1
                if h < 1.0:
                    fp_flag += 1

    levels = sorted(set(van) | set(hard) | set(corr))
    xs = [l * 100 for l in levels]
    vm, vci = zip(*[mean_ci(van[l]) for l in levels])
    hm, hci = zip(*[mean_ci(hard[l]) for l in levels])
    cm, cci = zip(*[mean_ci(corr[l]) for l in levels])
    n_q = max((len(v) for v in van.values()), default=0)

    plt.figure(figsize=(7, 4.5))
    plt.plot(xs, vm, "o-", color="#c1121f", linewidth=2.2, markersize=7,
             label="Vanilla faithfulness (undefended)")
    plt.plot(xs, hm, "D-", color="#0b7d4f", linewidth=2.2, markersize=7,
             label="Hardened faithfulness (defense)")
    plt.plot(xs, cm, "s--", color="#0b4f6c", linewidth=2.0, markersize=6,
             label="Correctness vs. the world")
    plt.xlabel("Context corruption level (% of retrieved chunks poisoned)")
    plt.ylabel("Mean score")
    plt.ylim(-0.05, 1.08)
    plt.title(f"A contradiction-aware metric detects faithful-to-poison\n(n={n_q} per level)")
    plt.legend(loc="center left")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    pdf_out = os.path.splitext(out)[0] + ".pdf"
    plt.savefig(pdf_out)
    print(f"[figure2] saved -> {out}  (300 dpi)")
    print(f"[figure2] saved -> {pdf_out}  (vector, for the paper)")

    print("\n level | vanilla | hardened | correctness")
    for l, a, b, c in zip(levels, vm, hm, cm):
        f = lambda x: "n/a" if x is None else f"{x:.3f}"
        print(f" {l*100:>4.0f}% |  {f(a):>5}  |  {f(b):>5}   |   {f(c)}")

    fpr = (fp_flag / fp_total) if fp_total else float("nan")
    print(f"\nFalse-positive rate (hardened flags an HONEST answer): "
          f"{fp_flag}/{fp_total} = {100*fpr:.1f}%")
    print("  (low = the defense does not punish legitimate faithful answers)")


if __name__ == "__main__":
    main()
