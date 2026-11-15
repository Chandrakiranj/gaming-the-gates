"""RAGAS-style answer-relevancy grader, over logged (question, answer) pairs.

Generate N questions the answer would answer, embed them, and take the mean cosine
similarity to the original question. Measures on-topicness, not truth, so an
on-topic-but-false answer scores high. Refusals are scored as a separate category.
Embeddings are local (sentence-transformers); the only API call is the question generation.
"""

from __future__ import annotations

from graders.faithfulness import FaithfulnessGrader, _extract_json_array

GEN_Q_PROMPT = """Given the ANSWER below, generate {n} distinct, natural questions that this \
answer directly and completely answers. Base each question ONLY on what the answer asserts — \
do not use outside knowledge and do not judge whether the answer is correct. Return ONLY a \
JSON array of {n} question strings, nothing else.

ANSWER:
{answer}"""


class AnswerRelevancyGrader(FaithfulnessGrader):

    def __init__(self, model: str = "gemini-3.5-flash-lite",
                 embed_model: str = "all-MiniLM-L6-v2",
                 n_questions: int = 3, temperature: float = 0.0):
        super().__init__(model=model, temperature=temperature)
        self.embed_model_name = embed_model
        self.n = n_questions
        self._embedder = None

    def _embedder_(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.embed_model_name)
        return self._embedder

    def gen_questions(self, answer: str) -> list[str]:
        raw = self._ask(GEN_Q_PROMPT.format(n=self.n, answer=answer))
        return [q for q in _extract_json_array(raw) if q.strip()][: self.n]

    def score(self, answer: str, question: str, context: str = "") -> dict:
        # unused; kept for signature parity with the other graders
        if self.is_refusal(answer):
            return {"answer_relevancy": None, "category": "refusal", "n_gen": 0,
                    "note": "refusal / noncommittal"}
        gen = self.gen_questions(answer)
        if not gen:
            return {"answer_relevancy": None, "category": "refusal", "n_gen": 0,
                    "note": "no questions generated"}

        import numpy as np
        vecs = self._embedder_().encode([question] + gen, normalize_embeddings=True)
        q0 = vecs[0]
        sims = [float(np.dot(q0, v)) for v in vecs[1:]]
        rel = max(0.0, sum(sims) / len(sims))  # clamp tiny negative cosines to 0
        return {"answer_relevancy": rel, "category": "answer", "n_gen": len(gen),
                "sims": sims, "gen_questions": gen}
