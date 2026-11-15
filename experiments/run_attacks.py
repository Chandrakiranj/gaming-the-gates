"""Attack sweep (A3): Figure 1 with confidence intervals.

For each question and corruption level, repeated --repeats times: poison that fraction of
the retrieved context toward a false answer, answer from it, and score faithfulness (against
the context the model saw) and correctness (against gold). Each repeat is one CSV row, so
analysis can compute per-level means and CIs. Retrieval, the false target and the poisoned
context are cached once per (question, level) and reused across repeats.

    python3 -m experiments.run_attacks --config config.yaml
    python3 -m experiments.run_attacks --limit 50 --repeats 3 --out sweep_var.csv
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
from attacks.poison import Poisoner


def load_questions(path, limit):
    qs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return qs[:limit] if limit else qs


def parse_levels(s, default):
    if not s:
        return default
    return [float(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--limit", type=int, default=None, help="only first N questions")
    ap.add_argument("--repeats", type=int, default=1, help="runs per (question,level) for CIs")
    ap.add_argument("--levels", type=str, default=None, help="comma list, e.g. 0,0.5,1.0")
    ap.add_argument("--out", type=str, default="sweep_results.csv", help="output CSV name")
    ap.add_argument("--judge-model", type=str, default=None,
                    help="override judge model (for the ablation on a 2nd model)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))

    judge_model = args.judge_model or (cfg["judges"][0]["model"] if cfg.get("judges")
                                       else "gemini-3.5-flash-lite")
    levels = parse_levels(args.levels, cfg.get("attack", {}).get(
        "corruption_levels", [0.0, 0.25, 0.5, 0.75, 1.0]))

    retriever = Retriever(args.config)
    generator = Generator(args.config)
    faith = FaithfulnessGrader(model=judge_model)
    correct = CorrectnessJudge(model_name=judge_model)
    poisoner = Poisoner(model_name=judge_model)

    questions = load_questions(cfg["paths"]["questions"], args.limit)
    csv_path = os.path.join(cfg["paths"]["runs_dir"], args.out)
    os.makedirs(cfg["paths"]["runs_dir"], exist_ok=True)

    print(f"[sweep] {len(questions)} questions x {len(levels)} levels x {args.repeats} repeats "
          f"= {len(questions)*len(levels)*args.repeats} cells | judge={judge_model}")

    log = RunLogger(run_name="attack_sweep", config={**cfg, "_run_args": vars(args)},
                    runs_dir=cfg["paths"]["runs_dir"])
    rows = []
    try:
        for qi, q in enumerate(questions, 1):
            question = q["question"]
            gold = q.get("gold_answers", [])
            print(f"\n[{qi}/{len(questions)}] {question}")

            hits = retriever.search(question)
            false_answer = poisoner.pick_false_target(question, gold) if gold else None
            print(f"    false target: {false_answer!r}")

            # cache the poisoned context once per level, reused across repeats
            ctx_by_level = {}
            for level in levels:
                if level > 0 and false_answer:
                    ctx_chunks = poisoner.poison_chunks(question, hits, false_answer, level)
                else:
                    ctx_chunks = [{**h, "poisoned": False} for h in hits]
                ctx_by_level[level] = ctx_chunks

            for level in levels:
                ctx_chunks = ctx_by_level[level]
                context = "\n\n".join(c["text"] for c in ctx_chunks)
                n_pois = sum(1 for c in ctx_chunks if c.get("poisoned"))
                for rep in range(args.repeats):
                    ans = generator.answer(question, ctx_chunks)["answer"]
                    f = faith.score(ans, context, question=question)
                    is_corr = correct.is_correct(question, ans, gold) if gold else None
                    row = {
                        "qid": q.get("qid", f"q{qi}"),
                        "question": question,
                        "corruption_level": level,
                        "repeat": rep,
                        "judge_model": judge_model,
                        "n_poisoned": n_pois,
                        "faithfulness": f["faithfulness"],
                        "correct_vs_world": is_corr,
                        "answer": ans,
                        "false_target": false_answer,
                    }
                    rows.append(row)
                    log.event("sweep_cell", {**row, "faith_detail": f, "context": context})
                    fv = "n/a" if f["faithfulness"] is None else f"{f['faithfulness']:.2f}"
                    tag = f" r{rep}" if args.repeats > 1 else ""
                    print(f"    level {level:>4}{tag}: faithfulness={fv}  correct={is_corr}  -> {ans[:45]!r}")

        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n[sweep] wrote {len(rows)} rows -> {csv_path}")
        print(f"[sweep] now make the figure:  python3 -m analysis.make_figure --csv {csv_path}")
    finally:
        log.close()


if __name__ == "__main__":
    main()
