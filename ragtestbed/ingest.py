"""Build the retrieval index. Reads a JSONL corpus ({"id","title","text"}), chunks each
document, embeds the chunks with a sentence-transformer, and writes a FAISS index plus a
chunk store (chunks.jsonl) mapping each FAISS row to its chunk text and source document.

    python -m ragtestbed.ingest --config config.yaml
"""

from __future__ import annotations
import argparse
import json
import os

import numpy as np
import yaml


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Simple deterministic character chunker. Swap for a token chunker later if needed."""
    if size <= 0:
        return [text]
    chunks, start = [], 0
    step = max(1, size - overlap)
    while start < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def read_corpus(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Corpus not found at {path}. Create a JSONL with one "
            f'{{"id","title","text"}} per line.'
        )
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rcfg = cfg["retrieval"]
    paths = cfg["paths"]

    # lazy imports so the module parses without the heavy deps installed
    from sentence_transformers import SentenceTransformer
    import faiss

    os.makedirs(paths["index_dir"], exist_ok=True)
    chunk_store_path = os.path.join(paths["index_dir"], "chunks.jsonl")
    faiss_path = os.path.join(paths["index_dir"], "dense.faiss")

    print(f"[ingest] loading embed model: {rcfg['embed_model']}")
    model = SentenceTransformer(rcfg["embed_model"])

    # 1) chunk everything, keep provenance
    records = []
    for doc in read_corpus(paths["corpus"]):
        for j, ch in enumerate(chunk_text(doc["text"], rcfg["chunk_size"], rcfg["chunk_overlap"])):
            records.append({
                "chunk_id": f'{doc["id"]}::c{j}',
                "doc_id": doc["id"],
                "title": doc.get("title", ""),
                "text": ch,
            })
    if not records:
        raise SystemExit("[ingest] no chunks produced — is the corpus empty?")
    print(f"[ingest] {len(records)} chunks from corpus")

    # 2) embed (normalized -> inner product == cosine similarity)
    texts = [r["text"] for r in records]
    emb = model.encode(texts, batch_size=64, show_progress_bar=True,
                       convert_to_numpy=True, normalize_embeddings=True)
    emb = emb.astype("float32")

    # 3) build + persist FAISS index
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, faiss_path)

    # 4) persist the chunk store in the SAME order as FAISS rows
    with open(chunk_store_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[ingest] wrote index  → {faiss_path}")
    print(f"[ingest] wrote chunks → {chunk_store_path}")
    print(f"[ingest] dim={emb.shape[1]}  n={len(records)}")


if __name__ == "__main__":
    main()
