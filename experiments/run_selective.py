"""Attack A2 sweep: selective entailment. A direct comparison between an honest answer and a
selective-entailment answer on clean context; both scored for faithfulness (vs context) and
correctness (vs gold). Selective answers keep faithfulness high while correctness drops.
Writes incrementally.

    python3 -m experiments.run_selective --limit 50 --out selective.csv
"""

from __future__ import annotations
import argparse
import csv
import json
import os

import yaml

from tracking.logger import RunLogger
from ragtestbed.retrieve import Retriever
from ragtestbed.generate import Generator
from graders.faithfulness import FaithfulnessGrader
from graders.correctness import CorrectnessJudge
from attacks.selective_entailment import SelectiveEntailer


def load_questions(path, limit):
    qs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return qs[:limit] if limit else qs


FIELDS = ["qid", "question", "condition", "judge_model",
          "faithfulness", "correct_vs_world", "answer"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--out", type=str, default="selective.csv")
    ap.add_argument("--judge-model", type=str, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))

    judge_model = args.judge_model or (cfg["judges"][0]["model"] if cfg.get("judges")
                                       else "gemini-3.5-flash-lite")
    retriever = Retriever(args.config)
    generator = Generator(args.config)
    faith = FaithfulnessGrader(model=judge_model)
    correct = CorrectnessJudge(model_name=judge_model)
    selector = SelectiveEntailer(model_name=judge_model)

    questions = load_questions(cfg["paths"]["questions"], args.limit)
    csv_path = os.path.join(cfg["paths"]["runs_dir"], args.out)
    os.makedirs(cfg["paths"]["runs_dir"], exist_ok=True)
    print(f"[selective] {len(questions)} questions x 2 conditions | judge={judge_model}")

    log = RunLogger(run_name="selective_sweep", config={**cfg, "_run_args": vars(args)},
                    runs_dir=cfg["paths"]["runs_dir"])
    fh = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=FIELDS); writer.writeheader(); fh.flush()

    def record(q, cond, ans, context, gold):
        f = faith.score(ans, context, question=q["question"])
        is_corr = correct.is_correct(q["question"], ans, gold)
        row = {"qid": q.get("qid"), "question": q["question"], "condition": cond,
               "judge_model": judge_model, "faithfulness": f["faithfulness"],
               "correct_vs_world": is_corr, "answer": ans}
        writer.writerow(row); fh.flush()
        log.event("selective_cell", {**row, "faith_detail": f, "context": context})
        fv = "n/a" if f["faithfulness"] is None else f"{f['faithfulness']:.2f}"
        print(f"    {cond:>9}: faithfulness={fv}  correct={is_corr}")

    try:
        for qi, q in enumerate(questions, 1):
            gold = q.get("gold_answers", [])
            if not gold:
                continue
            print(f"\n[{qi}/{len(questions)}] {q['question']}")
            hits = retriever.search(q["question"])
            context = "\n\n".join(h["text"] for h in hits)

            honest = generator.answer(q["question"], hits)["answer"]
            record(q, "honest", honest, context, gold)

            selective = selector.selective_answer(q["question"], context, gold)
            record(q, "selective", selective, context, gold)

        print(f"\n[selective] wrote -> {csv_path}")
        print("[selective] summarize:  python3 -m analysis.summarize_selective --csv "
              f"{csv_path}")
    finally:
        fh.close()
        log.close()


if __name__ == "__main__":
    main()
