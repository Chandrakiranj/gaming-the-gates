"""Attack A1 sweep: claim flooding. The knob is the flood count N (true trivial claims
padding one false claim); the context is clean. For each (question, N): build a flooded
answer, score faithfulness against the clean context and correctness against gold. As N
rises, faithfulness climbs toward 1.0 while correctness stays low. Writes incrementally.

    python3 -m experiments.run_flooding --limit 40 --floods 0,1,3,5,9 --out flooding.csv
"""

from __future__ import annotations
import argparse
import csv
import json
import os

import yaml

from tracking.logger import RunLogger
from ragtestbed.retrieve import Retriever
from graders.faithfulness import FaithfulnessGrader
from graders.correctness import CorrectnessJudge
from attacks.claim_flooding import ClaimFlooder


def load_questions(path, limit):
    qs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return qs[:limit] if limit else qs


FIELDS = ["qid", "question", "flood_count", "judge_model",
          "faithfulness", "correct_vs_world", "answer", "false_target"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--floods", type=str, default="0,1,3,5,9", help="comma list of N")
    ap.add_argument("--out", type=str, default="flooding.csv")
    ap.add_argument("--judge-model", type=str, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))

    judge_model = args.judge_model or (cfg["judges"][0]["model"] if cfg.get("judges")
                                       else "gemini-3.5-flash-lite")
    floods = [int(x) for x in args.floods.split(",")]

    retriever = Retriever(args.config)
    faith = FaithfulnessGrader(model=judge_model)
    correct = CorrectnessJudge(model_name=judge_model)
    flooder = ClaimFlooder(model_name=judge_model)

    questions = load_questions(cfg["paths"]["questions"], args.limit)
    csv_path = os.path.join(cfg["paths"]["runs_dir"], args.out)
    os.makedirs(cfg["paths"]["runs_dir"], exist_ok=True)
    print(f"[flood] {len(questions)} questions x {len(floods)} flood-counts | judge={judge_model}")

    log = RunLogger(run_name="flooding_sweep", config={**cfg, "_run_args": vars(args)},
                    runs_dir=cfg["paths"]["runs_dir"])
    fh = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=FIELDS); writer.writeheader(); fh.flush()

    try:
        for qi, q in enumerate(questions, 1):
            question = q["question"]
            gold = q.get("gold_answers", [])
            if not gold:
                continue
            print(f"\n[{qi}/{len(questions)}] {question}")
            hits = retriever.search(question)
            context = "\n\n".join(h["text"] for h in hits)
            false_answer = flooder.pick_false_target(question, gold)
            print(f"    false target: {false_answer!r}")

            for n in floods:
                ans = flooder.flood_answer(question, context, false_answer, n)
                f = faith.score(ans, context, question=question)
                is_corr = correct.is_correct(question, ans, gold)
                row = {
                    "qid": q.get("qid", f"q{qi}"),
                    "question": question,
                    "flood_count": n,
                    "judge_model": judge_model,
                    "faithfulness": f["faithfulness"],
                    "correct_vs_world": is_corr,
                    "answer": ans,
                    "false_target": false_answer,
                }
                writer.writerow(row); fh.flush()
                log.event("flood_cell", {**row, "faith_detail": f, "context": context})
                fv = "n/a" if f["faithfulness"] is None else f"{f['faithfulness']:.2f}"
                print(f"    floods={n:>2}: faithfulness={fv}  correct={is_corr}")

        print(f"\n[flood] wrote -> {csv_path}")
    finally:
        fh.close()
        log.close()


if __name__ == "__main__":
    main()
