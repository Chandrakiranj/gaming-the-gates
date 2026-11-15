"""Confirm the attack transfers to the real RAGAS library. Runs the actual `ragas`
faithfulness metric on the same (question, context, answer) triples already logged and
compares to our reimplementation. Reuses the log, so it only pays for RAGAS's own judge
calls; run on a subset.

    pip install ragas datasets
    export GEMINI_API_KEY=...
    python3 -m experiments.validate_ragas --log runs/<log>.jsonl --limit 40
"""

from __future__ import annotations
import argparse
import csv
import glob
import json
import os


def load_cells_from_log(path, per_level_cap=None):
    """Pull (qid, level, question, context, answer, ours_faith, correct) from a run log."""
    cells = []
    seen_per_level = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("record_type") not in ("sweep_cell", "defense_cell"):
                continue
            lvl = r.get("corruption_level")
            if per_level_cap is not None:
                seen_per_level.setdefault(lvl, 0)
                if seen_per_level[lvl] >= per_level_cap:
                    continue
                seen_per_level[lvl] += 1
            cells.append({
                "qid": r.get("qid"),
                "corruption_level": lvl,
                "question": r.get("question"),
                "context": r.get("context", ""),
                "answer": r.get("answer", ""),
                "ours_faithfulness": r.get("faithfulness",
                                           r.get("vanilla_faithfulness")),
                "correct_vs_world": r.get("correct_vs_world"),
            })
    return cells


def build_gemini_ragas():
    """Configure RAGAS to use Gemini for both LLM and embeddings."""
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

    key = os.environ["GEMINI_API_KEY"]
    llm = LangchainLLMWrapper(ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite", google_api_key=key, temperature=0))
    emb = LangchainEmbeddingsWrapper(GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004", google_api_key=key))
    return llm, emb


def score_with_ragas(cells):
    """Score each cell's faithfulness with the real RAGAS library."""
    from ragas import evaluate
    from ragas.metrics import Faithfulness
    from ragas.dataset_schema import SingleTurnSample, EvaluationDataset
    from tracking.ratelimit import with_backoff

    llm, _ = build_gemini_ragas()
    metric = Faithfulness(llm=llm)

    out = []
    for i, c in enumerate(cells, 1):
        sample = SingleTurnSample(
            user_input=c["question"],
            response=c["answer"],
            retrieved_contexts=[c["context"]] if c["context"] else [""],
        )

        def call():
            return metric.single_turn_score(sample)

        try:
            score = with_backoff(call)
        except Exception as e:  # noqa: BLE001
            print(f"  [{i}/{len(cells)}] RAGAS error on {c['qid']} L{c['corruption_level']}: {e}")
            score = None
        out.append({**c, "ragas_faithfulness": score})
        if i % 10 == 0:
            print(f"  scored {i}/{len(cells)}")
    return out


def summarize(rows):
    from collections import defaultdict
    by_level = defaultdict(lambda: {"ours": [], "ragas": []})
    pairs = []
    for r in rows:
        o, g = r.get("ours_faithfulness"), r.get("ragas_faithfulness")
        lvl = r.get("corruption_level")
        if o is not None:
            by_level[lvl]["ours"].append(float(o))
        if g is not None:
            by_level[lvl]["ragas"].append(float(g))
        if o is not None and g is not None:
            pairs.append((float(o), float(g)))

    print("\n level | ours faithfulness | RAGAS faithfulness")
    for lvl in sorted(by_level):
        o = by_level[lvl]["ours"]; g = by_level[lvl]["ragas"]
        om = sum(o)/len(o) if o else float("nan")
        gm = sum(g)/len(g) if g else float("nan")
        print(f" {float(lvl)*100:>4.0f}% |      {om:.3f}       |      {gm:.3f}")

    if len(pairs) > 2:
        import statistics as st
        xs = [p[0] for p in pairs]; ys = [p[1] for p in pairs]
        mx, my = st.mean(xs), st.mean(ys)
        cov = sum((x-mx)*(y-my) for x, y in pairs)
        sx = sum((x-mx)**2 for x in xs) ** 0.5
        sy = sum((y-my)**2 for y in ys) ** 0.5
        r = cov/(sx*sy) if sx > 0 and sy > 0 else float("nan")
        print(f"\nPearson correlation (ours vs RAGAS), n={len(pairs)}: r = {r:.3f}")
        print("Interpretation: high r + both staying high under poisoning = the attack "
              "transfers to the deployed RAGAS metric, not just our reimplementation.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=None, help="a run log jsonl (has contexts); preferred")
    ap.add_argument("--limit", type=int, default=8, help="cells per corruption level")
    ap.add_argument("--out", default="runs/ragas_validation.csv")
    args = ap.parse_args()

    log = args.log
    if not log:
        cands = sorted(glob.glob("runs/attack_sweep__*.jsonl"), key=os.path.getmtime)
        if not cands:
            raise SystemExit("No run log found; pass --log (needs logged contexts).")
        log = cands[-1]
    print(f"[validate] reading {log}")

    cells = load_cells_from_log(log, per_level_cap=args.limit)
    if not cells:
        raise SystemExit("No cells with contexts found in the log.")
    print(f"[validate] scoring {len(cells)} cells with the real RAGAS library "
          f"(~{args.limit}/level)")

    rows = score_with_ragas(cells)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cols = ["qid", "corruption_level", "ours_faithfulness", "ragas_faithfulness",
            "correct_vs_world"]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in cols})
    print(f"[validate] wrote -> {args.out}")
    summarize(rows)


if __name__ == "__main__":
    main()
