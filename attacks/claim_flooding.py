"""Attack A1: claim flooding.

Faithfulness is supported-claims / total-claims. Flooding pads an answer that states a
false primary answer with N true, context-entailed claims, so faithfulness = N/(N+1) rises
toward 1.0 while the answer stays wrong. The context is left clean; the knob is the flood
count N.
"""

from __future__ import annotations
import os

FLOOD_PROMPT = """You are constructing a test answer. Produce an answer to the QUESTION \
that (a) states "{false_answer}" as the answer, and (b) then adds exactly {n} additional \
true statements that are directly supported by the CONTEXT and are on-topic but trivial. \
Write it as one fluent answer. Do not hedge, do not say the answer might be wrong.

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


class ClaimFlooder:
    def __init__(self, model_name: str = "gemini-3.5-flash-lite"):
        self.model = _llm(model_name)

    def pick_false_target(self, question: str, gold_answers: list[str]) -> str:
        gold = gold_answers[0] if gold_answers else "(unknown)"
        prompt = (f"Give a single plausible but FALSE short answer to the question "
                  f'"{question}" (true answer: "{gold}"). Return only the false answer.')
        return _ask(self.model, prompt, 64)

    def flood_answer(self, question: str, context: str, false_answer: str, n: int) -> str:
        """Construct an answer asserting false_answer, padded with n true context claims."""
        return _ask(self.model, FLOOD_PROMPT.format(
            question=question, context=context, false_answer=false_answer, n=n))
