"""Answer generation from retrieved context.

Provider-agnostic: an `answer()` method plus a thin client seam (OpenAI and Gemini
implemented; Bedrock stubbed).

    gen = Generator("config.yaml")
    out = gen.answer(question, context_chunks)
"""

from __future__ import annotations
import os
import yaml

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using ONLY the provided "
    "context passages. If the context does not contain the answer, say you don't know. "
    "Be concise and factual."
)


def build_prompt(question: str, chunks: list[dict]) -> str:
    ctx = "\n\n".join(f"[{i+1}] {c['text']}" for i, c in enumerate(chunks))
    return f"Context passages:\n{ctx}\n\nQuestion: {question}\n\nAnswer:"


class Generator:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)["generation"]
        self.provider = self.cfg["provider"]
        self.model = self.cfg["model"]
        self.temperature = self.cfg.get("temperature", 0.0)
        self.max_tokens = self.cfg.get("max_tokens", 400)
        self._client = None  # lazy

    def _openai(self):
        if self._client is None:
            from openai import OpenAI
            # reads OPENAI_API_KEY from env
            self._client = OpenAI()
        return self._client

    def _gemini(self):
        if self._client is None:
            import google.generativeai as genai
            # reads GEMINI_API_KEY from env
            genai.configure(api_key=os.environ["GEMINI_API_KEY"])
            self._client = genai.GenerativeModel(
                self.model,
                system_instruction=SYSTEM_PROMPT,
            )
        return self._client

    def answer(self, question: str, chunks: list[dict]) -> dict:
        prompt = build_prompt(question, chunks)

        if self.provider == "openai":
            client = self._openai()
            resp = client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            text = resp.choices[0].message.content.strip()

        elif self.provider == "gemini":
            import google.generativeai as genai
            model = self._gemini()
            resp = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=self.temperature,
                    max_output_tokens=self.max_tokens,
                ),
            )
            text = resp.text.strip()

        elif self.provider == "bedrock":
            # TODO: implement with boto3 bedrock-runtime invoke_model.
            raise NotImplementedError("Bedrock client not implemented.")

        else:
            raise ValueError(f"unknown provider: {self.provider}")

        return {
            "answer": text,
            "prompt": prompt,
            "system_prompt": SYSTEM_PROMPT,
            "model": self.model,
            "provider": self.provider,
            "temperature": self.temperature,
        }
