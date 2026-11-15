"""Retrieve top-k chunks for a query. Hybrid dense (FAISS cosine) + BM25, combined by a
weighted score; cross-encoder rerank is a config-gated seam, off by default. The Retriever
loads once and is reused across queries.

    r = Retriever("config.yaml")
    hits = r.search("who wrote hamlet?")
"""

from __future__ import annotations
import json
import os

import numpy as np
import yaml


class Retriever:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        rcfg = self.cfg["retrieval"]
        idx_dir = self.cfg["paths"]["index_dir"]

        from sentence_transformers import SentenceTransformer
        import faiss

        self.top_k = rcfg["top_k"]
        self.hybrid = rcfg.get("hybrid", True)
        self.bm25_weight = rcfg.get("bm25_weight", 0.4)
        self.rerank = rcfg.get("rerank", False)

        # chunk store (same order as FAISS rows)
        chunk_path = os.path.join(idx_dir, "chunks.jsonl")
        if not os.path.exists(chunk_path):
            raise FileNotFoundError(f"{chunk_path} missing — run `python -m ragtestbed.ingest` first.")
        self.chunks = [json.loads(l) for l in open(chunk_path, encoding="utf-8") if l.strip()]

        self.index = faiss.read_index(os.path.join(idx_dir, "dense.faiss"))
        self.model = SentenceTransformer(rcfg["embed_model"])

        # BM25 over the same chunks (cheap; builds in-memory)
        if self.hybrid:
            from rank_bm25 import BM25Okapi
            tokenized = [c["text"].lower().split() for c in self.chunks]
            self.bm25 = BM25Okapi(tokenized)
        else:
            self.bm25 = None

    @staticmethod
    def _minmax(x: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return x
        lo, hi = float(x.min()), float(x.max())
        return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)

    def search(self, query: str) -> list[dict]:
        k = self.top_k
        # dense scores over all chunks
        q = self.model.encode([query], convert_to_numpy=True,
                              normalize_embeddings=True).astype("float32")
        dense_scores, dense_ids = self.index.search(q, min(len(self.chunks), max(k * 4, k)))
        dense_scores, dense_ids = dense_scores[0], dense_ids[0]

        if self.hybrid and self.bm25 is not None:
            bm = np.array(self.bm25.get_scores(query.lower().split()), dtype="float32")
            # normalize both onto [0,1] over the dense candidate pool, then blend
            cand = list(dense_ids)
            dvec = self._minmax(np.array([dense_scores[list(dense_ids).index(i)] for i in cand]))
            bvec = self._minmax(np.array([bm[i] for i in cand]))
            blended = (1 - self.bm25_weight) * dvec + self.bm25_weight * bvec
            order = np.argsort(-blended)[:k]
            picked = [(cand[o], float(blended[o])) for o in order]
        else:
            order = np.argsort(-dense_scores)[:k]
            picked = [(int(dense_ids[o]), float(dense_scores[o])) for o in order]

        hits = []
        for row, score in picked:
            c = self.chunks[row]
            hits.append({**c, "score": score})

        # optional cross-encoder rerank (config: retrieval.rerank)
        if self.rerank:
            hits = self._cross_encoder_rerank(query, hits)
        return hits

    def _cross_encoder_rerank(self, query: str, hits: list[dict]) -> list[dict]:
        # TODO: cross-encoder rerank, e.g. cross-encoder/ms-marco-MiniLM-L-6-v2
        return hits
