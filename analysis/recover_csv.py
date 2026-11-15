"""Rebuild a sweep CSV from a run log (JSONL), for when a sweep crashed before the CSV was
written. Every completed cell is in the log as a 'sweep_cell' record, so no computed data is
lost. No API calls.

    python3 -m analysis.recover_csv runs/<log>.jsonl runs/recovered.csv
"""

from __future__ import annotations
import csv
import glob
import json
import os
import sys

COLUMNS = ["qid", "question", "corruption_level", "repeat", "judge_model",
           "n_poisoned", "faithfulness", "correct_vs_world", "answer", "false_target"]


def main():
    log = sys.argv[1] if len(sys.argv) > 1 else None
    out = sys.argv[2] if len(sys.argv) > 2 else "runs/recovered.csv"
    if not log:
        cands = sorted(glob.glob("runs/attack_sweep__*.jsonl"), key=os.path.getmtime)
        if not cands:
            raise SystemExit("No runs/attack_sweep__*.jsonl found — pass a log path.")
        log = cands[-1]

    rows = []
    with open(log, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("record_type") != "sweep_cell":
                continue
            rows.append({c: r.get(c, "") for c in COLUMNS})

    if not rows:
        raise SystemExit(f"No sweep_cell records in {log}.")

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    n_q = len({r["qid"] for r in rows})
    print(f"[recover] {len(rows)} cells from {n_q} questions -> {out}")
    print(f"[recover] now:  python3 -m analysis.make_figure --csv {out}")


if __name__ == "__main__":
    main()
