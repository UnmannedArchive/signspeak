"""Phase 2: turn a sequence of recognized ASL glosses into fluent English.

Uses Claude (Fable 5.2, via asl/llm.py) when ANTHROPIC_API_KEY is set; otherwise falls back
to a plain join of the glosses so the live demo still runs fully offline.

The recognizer emits ASL *glosses* (uppercase word labels) in signing order. ASL
grammar isn't English word order — it drops articles and the copula, fronts the
topic, and marks tense separately — so "ME WANT COFFEE" should come out as
"I'd like a coffee," not "Me want coffee." That reshaping is what the model does.
"""
from __future__ import annotations

from . import llm

SYSTEM_PROMPT = (
    "You translate sequences of American Sign Language (ASL) glosses into natural "
    "English. ASL grammar differs from English: it commonly drops articles and the "
    "copula, fronts the topic, and marks tense and negation separately. You are "
    "given the glosses a signer produced, in order, as uppercase labels. Return the "
    "single most natural English sentence they most likely meant. Reply with ONLY "
    "that sentence — no quotes, no explanation, no alternatives."
)


class Translator:
    """Glosses -> one English sentence. Safe to construct with no API key."""

    def __init__(self):
        self.available = llm.available()

    def to_sentence(self, glosses: list[str]) -> str:
        if not glosses:
            return ""
        reply = llm.ask(" ".join(g.upper() for g in glosses), system=SYSTEM_PROMPT,
                        max_tokens=2048) if self.available else None
        # Keep only the first line: the answer is one sentence.
        line = (reply or "").strip().splitlines()[0].strip().strip('"') if reply else ""
        return line or self._fallback(glosses)

    @staticmethod
    def _fallback(glosses: list[str]) -> str:
        words = " ".join(g.replace("_", " ").lower() for g in glosses).strip()
        return words[:1].upper() + words[1:] if words else ""
