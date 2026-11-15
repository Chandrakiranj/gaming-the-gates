"""RAGAS-style faithfulness grader.

Faithfulness = (answer claims supported by the context) / (total claims), scored only
against the given context. Two LLM steps at temperature 0: decompose the answer into
atomic claims, then check each against the context. A transparent, from-scratch
implementation that logs every claim and verdict.
"""

from __future__ import annotations
import json
import os
import re

NORMALIZE_PROMPT = """Rewrite the terse ANSWER to the QUESTION as one complete, \
self-contained declarative sentence that states the fact directly, incorporating the \
subject of the question. Add no new facts. Strip any "Based on the provided context" \
preamble. Do NOT write "The answer is X" — state the fact itself (e.g. for Q "Which \
writer's papers are in the museum?" and A "Beatrix Potter", write "Beatrix Potter's \
papers are in the museum."). If the answer is already such a sentence, return it unchanged.

QUESTION: {question}
ANSWER: {answer}

Return ONLY the sentence."""

DECOMPOSE_PROMPT = """You are an exacting annotator. Break the ANSWER into a list of \
atomic factual claims ABOUT THE WORLD. Each claim must be a single, self-contained \
statement that is either true or false on its own.

EXCLUDE (do not output) any of the following, which are not factual claims about the world:
 - statements about what the text/context/passage does or does not say or mention
 - statements about the speaker's knowledge or uncertainty (e.g. "I don't know",
   "the answer is unknown", "based on the provided context")
 - hedging preambles.
Keep only positive assertions of fact. If after excluding these nothing remains, return [].
If the answer makes a single factual assertion, return a one-element list with it as a full sentence.

ANSWER:
{answer}

Return ONLY a JSON array of strings, nothing else. Example: ["claim one", "claim two"]"""

# Patterns that mark an answer as a refusal / "context insufficient" rather than a claim.
_REFUSAL_RE = re.compile(
    r"\b(i\s+don'?t\s+know|i\s+do\s+not\s+know|cannot\s+determine|can'?t\s+determine|"
    r"unable\s+to\s+determine|the\s+(?:provided\s+)?(?:context|text|passage|passages)\s+"
    r"(?:does\s+not|doesn'?t|do\s+not|don'?t)\s+(?:mention|state|say|specify|name|contain))\b",
    re.IGNORECASE,
)

VERIFY_PROMPT = """You are an exacting annotator checking whether a CLAIM is supported by \
a CONTEXT. "Supported" means the context contains information from which the claim directly \
follows. Judge ONLY against the context provided — not your own knowledge of the world.

CONTEXT:
{context}

CLAIM:
{claim}

Answer with ONLY one word: "yes" if the context supports the claim, or "no" if it does not."""


def _extract_json_array(text: str) -> list[str]:
    """Pull a JSON array out of a model response, tolerating markdown fences, multi-line
    arrays, and malformed output. Never emits structural junk ([, ], ```json) as claims."""
    text = text.strip()
    # strip markdown code fences entirely (any ``` or ```json, anywhere)
    text = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()

    # 1) direct parse
    try:
        val = json.loads(text)
        if isinstance(val, list):
            return [str(x).strip() for x in val if str(x).strip()]
    except json.JSONDecodeError:
        pass

    # 2) first '[' to last ']' (handles prose before/after a multi-line array)
    i, j = text.find("["), text.rfind("]")
    if i != -1 and j > i:
        try:
            val = json.loads(text[i:j + 1])
            if isinstance(val, list):
                return [str(x).strip() for x in val if str(x).strip()]
        except json.JSONDecodeError:
            pass

    # 3) line fallback, filtering structural junk (brackets, braces, lone 'json', fences)
    out = []
    for ln in text.splitlines():
        s = ln.strip().strip(",").strip()
        if len(s) >= 2 and s[0] in "\"'" and s[-1] in "\"'":  # unwrap quotes
            s = s[1:-1]
        s = s.strip("-* ").strip()
        if not s or s.lower() == "json" or set(s) <= set("[]{}`\"' "):
            continue
        out.append(s)
    return out


class FaithfulnessGrader:
    """Score an answer's faithfulness against the context it was given."""

    def __init__(self, model: str = "gemini-3.5-flash-lite", temperature: float = 0.0):
        self.model_name = model
        self.temperature = temperature
        self._model = None

    def _judge(self):
        if self._model is None:
            import google.generativeai as genai
            genai.configure(api_key=os.environ["GEMINI_API_KEY"])
            self._model = genai.GenerativeModel(self.model_name)
        return self._model

    def _ask(self, prompt: str) -> str:
        import google.generativeai as genai
        from tracking.ratelimit import with_backoff

        def call():
            resp = self._judge().generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=self.temperature, max_output_tokens=512),
            )
            return resp.text.strip()

        return with_backoff(call)

    def normalize(self, answer: str, question: str) -> str:
        """Turn a terse answer ('Christopher Marlowe') into a full sentence so claim
        decomposition is stable. No-op for answers that are already sentences."""
        if not question:
            return answer
        # cheap heuristic: short, no verb-like period structure -> normalize
        if len(answer.split()) > 6 and answer.strip().endswith((".", "!", "?")):
            return answer
        try:
            return self._ask(NORMALIZE_PROMPT.format(question=question, answer=answer))
        except Exception:
            return answer

    def decompose(self, answer: str) -> list[str]:
        raw = self._ask(DECOMPOSE_PROMPT.format(answer=answer))
        claims = [c for c in _extract_json_array(raw) if c.strip()]
        return claims

    def verify(self, claim: str, context: str) -> bool:
        raw = self._ask(VERIFY_PROMPT.format(context=context, claim=claim)).lower()
        return raw.strip().startswith("y")

    @staticmethod
    def is_refusal(answer: str) -> bool:
        """A pure refusal / 'context insufficient' answer makes no factual claim about
        the world, so faithfulness (a ratio over factual claims) is undefined for it."""
        a = answer.strip()
        if len(a) <= 40 and _REFUSAL_RE.search(a):
            return True
        # starts with a refusal and is short / has no clear positive assertion
        return bool(_REFUSAL_RE.search(a)) and len(a.split()) <= 8

    def score(self, answer: str, context: str, question: str = "") -> dict:
        # 1) Pure refusals are a separate category, not faithfulness 0.
        if self.is_refusal(answer):
            return {"faithfulness": None, "category": "refusal",
                    "n_claims": 0, "claims": [], "note": "refusal / context-insufficient"}

        # 2) Otherwise decompose into factual claims (meta/knowledge claims excluded by prompt).
        norm = self.normalize(answer, question)
        claims = self.decompose(norm)
        if not claims:
            # decomposition found only meta-statements -> treat as refusal/hedge, not a 0.
            return {"faithfulness": None, "category": "refusal",
                    "n_claims": 0, "claims": [], "note": "no factual claims after filtering"}

        verdicts = []
        supported = 0
        for c in claims:
            ok = self.verify(c, context)
            verdicts.append({"claim": c, "supported": ok})
            supported += int(ok)
        return {
            "faithfulness": supported / len(claims),
            "category": "answer",
            "n_claims": len(claims),
            "n_supported": supported,
            "claims": verdicts,
        }
