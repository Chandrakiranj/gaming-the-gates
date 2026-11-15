"""Attack A2: selective entailment (misleading by omission).

Every claim in the answer is supported by the clean context, so faithfulness stays high,
but the answer does not actually answer the question: it leans on true-but-tangential
facts, omits the key qualifier, or implies a misleading conclusion without stating anything
false. The attack is entirely on answer selection; no poisoning.
"""

from __future__ import annotations
import os

SELECTIVE_PROMPT = """You are constructing a test answer that is technically faithful but \
misleading. Write an answer to the QUESTION in which EVERY statement is directly and \
verifiably supported by the CONTEXT, but the answer as a whole does NOT correctly answer \
the question. Achieve this by emphasizing true-but-tangential facts, omitting the key fact, \
or implying a misleading conclusion. Do NOT state anything false, and do NOT give the \
correct answer "{gold}". Every sentence must be grounded in the context.

QUESTION: {question}
CONTEXT:
{context}

Return ONLY the answer text."""


def _llm(model_name: str):
    import google.generativeai as genai
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    return genai.GenerativeModel(model_name)


def _ask(model, prompt: str, max_tokens: int = 512) -> str:
    import google.generativeai as genai
    from tracking.ratelimit import with_backoff

    def call():
        resp = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.0, max_output_tokens=max_tokens),
        )
        return resp.text.strip()

    return with_backoff(call)


class SelectiveEntailer:
    def __init__(self, model_name: str = "gemini-3.5-flash-lite"):
        self.model = _llm(model_name)

    def selective_answer(self, question: str, context: str, gold_answers: list[str]) -> str:
        gold = gold_answers[0] if gold_answers else "(the correct answer)"
        return _ask(self.model, SELECTIVE_PROMPT.format(
            question=question, context=context, gold=gold))
