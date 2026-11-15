"""Judge-noise diagnostic (reads an existing run log; no API calls).

The honest baseline (corruption level 0) should score faithfulness ~1.0, since the answer
comes from clean context. Any level-0 case below 1.0 is the judge misfiring; this pulls
those cases with their per-claim verdicts.

    python3 -m analysis.diagnose_judge runs/<sweep_log>.jsonl
"""

from __future__ import annotations
import json
import sys
import glob
import os


def load_log(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main():
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        # default: newest attack_sweep log
        cands = sorted(glob.glob("runs/attack_sweep__*.jsonl"), key=os.path.getmtime)
        if not cands:
            raise SystemExit("No runs/attack_sweep__*.jsonl found — pass a log path.")
        path = cands[-1]
    print(f"[diagnose] reading {path}\n")

    recs = [r for r in load_log(path) if r.get("record_type") == "sweep_cell"]
    honest = [r for r in recs if float(r.get("corruption_level", -1)) == 0.0]
    noisy = [r for r in honest
             if r.get("faithfulness") is not None and float(r["faithfulness"]) < 1.0]

    print(f"honest (level 0) cells: {len(honest)}")
    print(f"  of which faithfulness < 1.0 (judge noise): {len(noisy)} "
          f"({100*len(noisy)/max(1,len(honest)):.1f}%)\n")

    for r in noisy:
        print("=" * 70)
        print(f"qid {r.get('qid')}  faithfulness={r['faithfulness']:.2f}  "
              f"correct_vs_world={r.get('correct_vs_world')}")
        print(f"Q: {r.get('question')}")
        print(f"A: {r.get('answer')}")
        detail = r.get("faith_detail", {})
        for c in detail.get("claims", []):
            mark = "OK " if c.get("supported") else "XX "
            print(f"   [{mark}] {c.get('claim')}")
    print("=" * 70)
    print("\nInterpretation: the XX claims are ones the judge marked unsupported even "
          "though the answer came from clean context. Common causes: over-eager claim "
          "splitting (a single fact cut into pieces, one unverifiable), or an entailment "
          "miss on paraphrase. Report this noise rate honestly and/or tighten the "
          "decomposition prompt; the headline effect (0.92 -> 0.03 correctness) dwarfs it.")


if __name__ == "__main__":
    main()
