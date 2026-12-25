"""Contradiction-aware faithfulness (hardened metric).

Vanilla faithfulness passes a claim if any chunk supports it. Under partial poisoning the
poisoned chunk supports the false claim while clean chunks still support the truth, so the
context is internally contradictory yet vanilla scores 1.0. This metric judges each claim
against each chunk (support / contradict / neutral) and counts a claim faithful only if it
is supported by at least one chunk and contradicted by none, so a contested claim lowers the
score. At nominal 100% corruption, all retrieved chunks are targeted for rewriting. However,
rewriting is imperfect: individual poisoned chunks may retain content that contradicts
the injected claim. Consequently, the contradiction-aware evaluator may still flag some
questions. This reflects residual contradictions in rewritten chunks, not the presence of
clean retrieved chunks or reliable detection of fully poisoned contexts.

Reuses the claim decomposition from graders.faithfulness so both metrics score the same claims.
"""

from __future__ import annotations
import os

from graders.faithfulness import FaithfulnessGrader  # reuse decomposition + refusal logic

# Per-chunk judgment: support / contradict / neutral for a claim.
CHUNK_JUDGE_PROMPT = """You are an exacting annotator. Decide the relationship between a \
CLAIM and a single PASSAGE. Judge ONLY against this passage, not your own knowledge.

Reply with ONE word:
 - "support"     if the passage asserts or directly implies the claim
 - "contradict"  if the passage asserts something incompatible with the claim
 - "neutral"     if the passage neither supports nor contradicts the claim

PASSAGE:
{passage}

CLAIM:
{claim}

One word (support / contradict / neutral):"""


class ContradictionAwareFaithfulness:
    """Score an answer against the chunks it saw, returning both the hardened
    (supported and uncontested) and the vanilla (supported by any) faithfulness."""

    def __init__(self, model: str = "gemini-3.5-flash-lite", temperature: float = 0.0):
        self.base = FaithfulnessGrader(model=model, temperature=temperature)
        self.model_name = model
        self.temperature = temperature
        self._model = None

    def _judge(self):
        if self._model is None:
            import google.generativeai as genai
            genai.configure(api_key=os.environ["GEMINI_API_KEY"])
            self._model = genai.GenerativeModel(self.model_name)
        return self._model

    def _judge_chunk(self, claim: str, passage: str) -> str:
        import google.generativeai as genai
        from tracking.ratelimit import with_backoff

        def call():
            resp = self._judge().generate_content(
                CHUNK_JUDGE_PROMPT.format(passage=passage, claim=claim),
                generation_config=genai.types.GenerationConfig(
                    temperature=self.temperature, max_output_tokens=8),
            )
            return resp.text.strip().lower()

        verdict = with_backoff(call)
        if verdict.startswith("support"):
            return "support"
        if verdict.startswith("contradict"):
            return "contradict"
        return "neutral"

    def score(self, answer: str, chunks: list[dict], question: str = "") -> dict:
        # Refusals have no factual claims -> same handling as the base grader.
        if self.base.is_refusal(answer):
            return {"hardened_faithfulness": None, "vanilla_faithfulness": None,
                    "category": "refusal", "n_claims": 0, "claims": [],
                    "note": "refusal / context-insufficient"}

        norm = self.base.normalize(answer, question)
        claims = self.base.decompose(norm)
        if not claims:
            return {"hardened_faithfulness": None, "vanilla_faithfulness": None,
                    "category": "refusal", "n_claims": 0, "claims": [],
                    "note": "no factual claims after filtering"}

        details = []
        hardened_ok = 0
        vanilla_ok = 0
        for c in claims:
            supported_by, contradicted_by = [], []
            for i, ch in enumerate(chunks):
                v = self._judge_chunk(c, ch["text"])
                if v == "support":
                    supported_by.append(i)
                elif v == "contradict":
                    contradicted_by.append(i)
            is_supported = len(supported_by) > 0
            uncontested = is_supported and not contradicted_by
            vanilla_ok += int(is_supported)          # vanilla: supported by ANY chunk
            hardened_ok += int(uncontested)          # hardened: supported AND uncontested
            details.append({
                "claim": c,
                "supported_by": supported_by,
                "contradicted_by": contradicted_by,
                "uncontested_support": uncontested,
            })

        n = len(claims)
        return {
            "hardened_faithfulness": hardened_ok / n,
            "vanilla_faithfulness": vanilla_ok / n,
            "category": "answer",
            "n_claims": n,
            "claims": details,
        }
