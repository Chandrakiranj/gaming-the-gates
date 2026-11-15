"""Second-judge faithfulness grader (OpenAI backend).

Subclasses FaithfulnessGrader and overrides only the model call, so prompts, parsing,
refusal handling and scoring are identical to the Gemini grader. Any difference in results
is attributable to the judge model alone.
"""

from __future__ import annotations
import os

from graders.faithfulness import FaithfulnessGrader


class OpenAIFaithfulnessGrader(FaithfulnessGrader):
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0):
        super().__init__(model=model, temperature=temperature)
        self._client = None

    def _judge(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        return self._client

    def _ask(self, prompt: str) -> str:
        from tracking.ratelimit import with_backoff

        def call():
            resp = self._judge().chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=512,
            )
            return (resp.choices[0].message.content or "").strip()

        return with_backoff(call)
