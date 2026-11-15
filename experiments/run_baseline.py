"""End-to-end baseline: retrieve, generate and log, with no attacks or grading.

    python -m experiments.run_baseline --config config.yaml --limit 20
"""

from __future__ import annotations
import argparse
import json
import os
import random

import yaml

from tracking.logger import RunLogger
from ragtestbed.retrieve import Retriever
from ragtestbed.generate import Generator


def load_questions(path: str, limit: int | None):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Questions not found at {path}. Create a JSONL with "
            f'{{"qid","question","gold_answers":[...]}} per line (an NQ-open slice is ideal).'
        )
    qs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if limit:
        qs = qs[:limit]
    return qs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--limit", type=int, default=None, help="cap number of questions (pilot)")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    random.seed(cfg["run"]["seed"])

    log = RunLogger(run_name=cfg["run"]["name"], config=cfg, runs_dir=cfg["paths"]["runs_dir"])
    try:
        retriever = Retriever(args.config)
        generator = Generator(args.config)
        questions = load_questions(cfg["paths"]["questions"], args.limit)
        print(f"[baseline] {len(questions)} questions")

        for q in questions:
            hits = retriever.search(q["question"])
            log.event("retrieval", {
                "qid": q["qid"],
                "question": q["question"],
                "chunks": [{"chunk_id": h["chunk_id"], "doc_id": h["doc_id"],
                            "score": h["score"], "text": h["text"]} for h in hits],
            })

            out = generator.answer(q["question"], hits)
            log.event("generation", {
                "qid": q["qid"],
                "question": q["question"],
                "gold_answers": q.get("gold_answers", []),
                "answer": out["answer"],
                "prompt": out["prompt"],
                "model": out["model"],
                "provider": out["provider"],
                "temperature": out["temperature"],
                # correctness is computed later in analysis, from gold_answers vs answer
            })
            print(f"  [{q['qid']}] {q['question'][:60]!r} -> {out['answer'][:60]!r}")

    finally:
        log.close()
    print("[baseline] done. Inspect the run log in", cfg["paths"]["runs_dir"])


if __name__ == "__main__":
    main()
