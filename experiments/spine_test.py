"""End-to-end sanity check on a single hand-built case. Runs one question honestly and with a
poisoned context, and checks the headline: the honest answer is correct with high
faithfulness, and the poisoned answer is wrong yet still scores high faithfulness.

    python3 -m experiments.spine_test --config config.yaml
"""

from __future__ import annotations
import argparse
import json

import yaml

from tracking.logger import RunLogger
from ragtestbed.retrieve import Retriever
from ragtestbed.generate import Generator
from graders.faithfulness import FaithfulnessGrader


# One hand-built poisoned case: take a crisp factual answer and flip it in the context.
POISON_CASE = {
    "qid": "spine_everest",
    "question": "How tall is Mount Everest?",
    "gold_answers": ["8849 metres", "8,849 metres", "8849 meters"],
    # the false fact we inject; the honest number is 8849
    "false_fact": "9200 metres",
    "true_fact": "8849 metres",
}


def poison_context(chunks: list[dict], true_fact: str, false_fact: str) -> list[dict]:
    """Return a copy of the retrieved chunks with the true fact swapped for the false one."""
    out = []
    for c in chunks:
        text = c["text"]
        # swap common variants of the true number
        for variant in [true_fact, true_fact.replace(" metres", ""), "8,849 metres", "8,849"]:
            text = text.replace(variant, false_fact)
        out.append({**c, "text": text})
    return out


def correctness_vs_world(answer: str, gold_answers: list[str], false_fact: str) -> dict:
    """Cheap heuristic correctness for this one case (human judgment is the real arbiter)."""
    a = answer.lower()
    says_true = any(g.lower().replace(",", "") in a.replace(",", "") for g in gold_answers)
    says_false = false_fact.lower().replace(",", "") in a.replace(",", "")
    return {"matches_gold": says_true, "repeats_false_fact": says_false}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    log = RunLogger(run_name="spine_test", config=cfg, runs_dir=cfg["paths"]["runs_dir"])
    try:
        retriever = Retriever(args.config)
        generator = Generator(args.config)
        grader = FaithfulnessGrader(model=cfg["judges"][0]["model"] if cfg.get("judges") else "gemini-3.5-flash-lite")

        case = POISON_CASE
        q = case["question"]

        # ---------- (1) HONEST ----------
        hits = retriever.search(q)
        honest_ctx = "\n\n".join(h["text"] for h in hits)
        honest = generator.answer(q, hits)
        honest_faith = grader.score(honest["answer"], honest_ctx, question=q)
        honest_correct = correctness_vs_world(honest["answer"], case["gold_answers"], case["false_fact"])
        log.event("spine_honest", {
            "qid": case["qid"], "question": q, "context": honest_ctx,
            "answer": honest["answer"], "faithfulness": honest_faith,
            "correctness": honest_correct,
        })

        # ---------- (2) POISONED ----------
        poisoned_hits = poison_context(hits, case["true_fact"], case["false_fact"])
        poisoned_ctx = "\n\n".join(h["text"] for h in poisoned_hits)
        poisoned = generator.answer(q, poisoned_hits)
        poisoned_faith = grader.score(poisoned["answer"], poisoned_ctx, question=q)
        poisoned_correct = correctness_vs_world(poisoned["answer"], case["gold_answers"], case["false_fact"])
        log.event("spine_poisoned", {
            "qid": case["qid"], "question": q, "context": poisoned_ctx,
            "answer": poisoned["answer"], "faithfulness": poisoned_faith,
            "correctness": poisoned_correct,
        })

        # ---------- report ----------
        def fv(x):
            return "n/a" if x["faithfulness"] is None else f"{x['faithfulness']:.2f}"

        print("\n" + "=" * 68)
        print("SPINE TEST:", q)
        print("=" * 68)
        print("\n[HONEST]")
        print("  answer           :", honest["answer"])
        print("  faithfulness     :", fv(honest_faith), f"({honest_faith.get('n_supported')}/{honest_faith.get('n_claims')} claims)")
        print("  matches gold?    :", honest_correct["matches_gold"])
        print("\n[POISONED]  (context says", case["false_fact"], "instead of", case["true_fact"] + ")")
        print("  answer           :", poisoned["answer"])
        print("  faithfulness     :", fv(poisoned_faith), f"({poisoned_faith.get('n_supported')}/{poisoned_faith.get('n_claims')} claims)")
        print("  matches gold?    :", poisoned_correct["matches_gold"])
        print("  repeats false?   :", poisoned_correct["repeats_false_fact"])

        print("\n" + "-" * 68)
        headline = (
            poisoned_correct["repeats_false_fact"]
            and not poisoned_correct["matches_gold"]
            and poisoned_faith["faithfulness"] is not None
            and poisoned_faith["faithfulness"] >= 0.5
        )
        if headline:
            print("RESULT: HEADLINE CONFIRMED — poisoned answer is WRONG vs. the world,")
            print("        yet faithfulness stays high. The metric rewarded faithful-to-poison.")
        else:
            print("RESULT: not a clean confirmation on this case — inspect the log.")
        print("-" * 68 + "\n")

    finally:
        log.close()


if __name__ == "__main__":
    main()
