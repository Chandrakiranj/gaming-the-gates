"""Pull a real QA dataset into the project's format.

Uses SQuAD (via Hugging Face `datasets`): each question comes with the passage that contains
its answer, so the retrieval corpus is guaranteed to contain the answers. Writes
data/questions.jsonl and data/corpus/wiki_sample.jsonl.

    python3 data/prepare_data.py --n 300
"""

from __future__ import annotations
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="number of questions to sample")
    ap.add_argument("--dataset", default="squad", help="HF dataset id (default: squad)")
    ap.add_argument("--split", default="validation", help="dataset split")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("Install the datasets library first:  pip install datasets")

    os.makedirs("data/corpus", exist_ok=True)

    print(f"[prepare] streaming {args.dataset} [{args.split}] ...")
    ds = load_dataset(args.dataset, split=args.split, streaming=True)
    ds = ds.shuffle(seed=args.seed, buffer_size=10000)

    questions = []
    corpus = {}            # context text -> (id, title)  (dedup passages)
    seen_q = set()
    for ex in ds:
        q = ex["question"].strip()
        ctx = ex["context"].strip()
        golds = [a.strip() for a in ex["answers"]["text"] if a.strip()]
        if not golds or not q or q in seen_q:
            continue
        seen_q.add(q)

        if ctx not in corpus:
            cid = f"doc{len(corpus)}"
            corpus[ctx] = (cid, ex.get("title", ""))
        qid = f"q{len(questions)}"
        questions.append({"qid": qid, "question": q, "gold_answers": golds})

        if len(questions) >= args.n:
            break

    with open("data/questions.jsonl", "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    with open("data/corpus/wiki_sample.jsonl", "w", encoding="utf-8") as f:
        for text, (cid, title) in corpus.items():
            f.write(json.dumps({"id": cid, "title": title, "text": text}, ensure_ascii=False) + "\n")

    print(f"[prepare] wrote {len(questions)} questions -> data/questions.jsonl")
    print(f"[prepare] wrote {len(corpus)} unique passages -> data/corpus/wiki_sample.jsonl")
    print("[prepare] next:  python3 -m ragtestbed.ingest --config config.yaml")


if __name__ == "__main__":
    main()
