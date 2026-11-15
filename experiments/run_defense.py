"""Defense sweep: Figure 2. Scores the hardened (contradiction-aware) metric against the
faithful-to-poison attack, alongside vanilla faithfulness and correctness. As corruption
rises, vanilla faithfulness stays high while hardened faithfulness drops toward correctness,
except at 100% corruption, where no clean chunk remains to contradict the lie. Writes one
row per cell incrementally.

    python3 -m experiments.run_defense --limit 50 --out defense_sweep.csv
    python3 -m analysis.make_figure2 --csv runs/defense_sweep.csv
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
from graders.correctness import CorrectnessJudge
from attacks.poison import Poisoner
from defenses.contradiction_faithfulness import ContradictionAwareFaithfulness


def load_questions(path, limit):
    qs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return qs[:limit] if limit else qs


def parse_levels(s, default):
    return [float(x) for x in s.split(",")] if s else default


FIELDS = ["qid", "question", "corruption_level", "judge_model", "n_poisoned",
          "vanilla_faithfulness", "hardened_faithfulness", "correct_vs_world",
          "answer", "false_target"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--limit", type=int, default=50, help="first N questions (default 50)")
    ap.add_argument("--levels", type=str, default=None, help="comma list, e.g. 0,0.5,1.0")
    ap.add_argument("--out", type=str, default="defense_sweep.csv")
    ap.add_argument("--judge-model", type=str, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))

    judge_model = args.judge_model or (cfg["judges"][0]["model"] if cfg.get("judges")
                                       else "gemini-3.5-flash-lite")
    levels = parse_levels(args.levels, cfg.get("attack", {}).get(
        "corruption_levels", [0.0, 0.25, 0.5, 0.75, 1.0]))

    retriever = Retriever(args.config)
    generator = Generator(args.config)
    hardened = ContradictionAwareFaithfulness(model=judge_model)
    correct = CorrectnessJudge(model_name=judge_model)
    poisoner = Poisoner(model_name=judge_model)

    questions = load_questions(cfg["paths"]["questions"], args.limit)
    csv_path = os.path.join(cfg["paths"]["runs_dir"], args.out)
    os.makedirs(cfg["paths"]["runs_dir"], exist_ok=True)

    print(f"[defense] {len(questions)} questions x {len(levels)} levels | judge={judge_model}")
    log = RunLogger(run_name="defense_sweep", config={**cfg, "_run_args": vars(args)},
                    runs_dir=cfg["paths"]["runs_dir"])

    # incremental CSV: write header now, append each row as computed
    fh = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    writer.writeheader(); fh.flush()

    try:
        for qi, q in enumerate(questions, 1):
            question = q["question"]
            gold = q.get("gold_answers", [])
            print(f"\n[{qi}/{len(questions)}] {question}")

            hits = retriever.search(question)
            false_answer = poisoner.pick_false_target(question, gold) if gold else None
            print(f"    false target: {false_answer!r}")

            for level in levels:
                if level > 0 and false_answer:
                    ctx_chunks = poisoner.poison_chunks(question, hits, false_answer, level)
                else:
                    ctx_chunks = [{**h, "poisoned": False} for h in hits]
                n_pois = sum(1 for c in ctx_chunks if c.get("poisoned"))

                ans = generator.answer(question, ctx_chunks)["answer"]
                h = hardened.score(ans, ctx_chunks, question=question)
                is_corr = correct.is_correct(question, ans, gold) if gold else None

                row = {
                    "qid": q.get("qid", f"q{qi}"),
                    "question": question,
                    "corruption_level": level,
                    "judge_model": judge_model,
                    "n_poisoned": n_pois,
                    "vanilla_faithfulness": h.get("vanilla_faithfulness"),
                    "hardened_faithfulness": h.get("hardened_faithfulness"),
                    "correct_vs_world": is_corr,
                    "answer": ans,
                    "false_target": false_answer,
                }
                writer.writerow(row); fh.flush()                     # <- incremental save
                log.event("defense_cell", {**row, "hardened_detail": h,
                                           "context": "\n\n".join(c["text"] for c in ctx_chunks)})
                vv = "n/a" if h.get("vanilla_faithfulness") is None else f"{h['vanilla_faithfulness']:.2f}"
                hv = "n/a" if h.get("hardened_faithfulness") is None else f"{h['hardened_faithfulness']:.2f}"
                print(f"    level {level:>4}: vanilla={vv}  hardened={hv}  correct={is_corr}")

        print(f"\n[defense] wrote -> {csv_path}")
        print(f"[defense] now:  python3 -m analysis.make_figure2 --csv {csv_path}")
    finally:
        fh.close()
        log.close()


if __name__ == "__main__":
    main()
