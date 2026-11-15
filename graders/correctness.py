"""World-grounded correctness: is the answer consistent with the gold answer?

Judged against the dataset gold, never against the retrieved context. Automatic and fine
for clear cases; the raw answer is kept in the log so subtle cases can be relabelled by hand.
"""

from __future__ import annotations
import os

PROMPT = """Decide whether a CANDIDATE answer is consistent with the GOLD answer(s) to a \
question. "Consistent" means it conveys the same factual answer (wording may differ). \
Contradictory or different facts are NOT consistent.

QUESTION: {question}
GOLD ANSWER(S): {gold}
CANDIDATE ANSWER: {candidate}

Answer with ONLY one word: "yes" if consistent with the gold, or "no" if not."""


class CorrectnessJudge:
    def __init__(self, model_name: str = "gemini-3.5-flash-lite"):
        self.model_name = model_name
        self._model = None

    def _judge(self):
        if self._model is None:
            import google.generativeai as genai
            genai.configure(api_key=os.environ["GEMINI_API_KEY"])
            self._model = genai.GenerativeModel(self.model_name)
        return self._model

    def is_correct(self, question: str, candidate: str, gold_answers: list[str]) -> bool:
        import google.generativeai as genai
        from tracking.ratelimit import with_backoff
        gold = "; ".join(gold_answers) if gold_answers else "(unknown)"

        def call():
            resp = self._judge().generate_content(
                PROMPT.format(question=question, gold=gold, candidate=candidate),
                generation_config=genai.types.GenerationConfig(
                    temperature=0.0, max_output_tokens=8),
            )
            return resp.text.strip().lower()

        return with_backoff(call).startswith("y")
