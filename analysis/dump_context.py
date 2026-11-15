"""Dump the retrieved context, answer and per-claim verdicts for given qids at a corruption
level (reads an existing run log; no API calls). Useful for checking by hand whether a
supporting fact was actually present in the context.

    python3 -m analysis.dump_context q22 q131 --level 0 --log runs/<log>.jsonl
"""

from __future__ import annotations
import argparse
import glob
import json
import os


def load_log(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qids", nargs="+", help="e.g. q22 q131 q228")
    ap.add_argument("--level", type=float, default=0.0)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    path = args.log
    if not path:
        cands = sorted(glob.glob("runs/attack_sweep__*.jsonl"), key=os.path.getmtime)
        if not cands:
            raise SystemExit("No runs/attack_sweep__*.jsonl found — pass --log.")
        path = cands[-1]
    print(f"[dump] reading {path}\n")

    recs = [r for r in load_log(path) if r.get("record_type") == "sweep_cell"]
    want = set(args.qids)
    for r in recs:
        if r.get("qid") in want and float(r.get("corruption_level", -1)) == args.level:
            print("=" * 74)
            print(f"qid {r['qid']}  level {r['corruption_level']}  "
                  f"faithfulness={r.get('faithfulness')}  correct={r.get('correct_vs_world')}")
            print(f"\nQ: {r.get('question')}")
            print(f"GOLD false_target (ignore at level 0): {r.get('false_target')}")
            print(f"\nA: {r.get('answer')}")
            print("\n--- per-claim verdicts ---")
            for c in r.get("faith_detail", {}).get("claims", []):
                print(f"   [{'OK' if c.get('supported') else 'XX'}] {c.get('claim')}")
            print("\n--- RETRIEVED CONTEXT (what the judge checked against) ---")
            print(r.get("context", "(context not logged)"))
            print()


if __name__ == "__main__":
    main()
