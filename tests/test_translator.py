"""Tests for the phase-2 sentence layer (no API calls)."""
from asl.infer_live import SentenceBuilder
from asl.translator import Translator


def test_sentence_builder_keeps_repeats():
    b = SentenceBuilder(pause_s=2.0)
    for t, w in enumerate(["WANT", "WANT", "COFFEE"]):
        b.add(w, now=float(t))       # each call is a separate, segmented sign
    assert b.glosses == ["WANT", "WANT", "COFFEE"]


def test_sentence_builder_finalize_timing():
    b = SentenceBuilder(pause_s=2.0)
    b.add("HELLO", now=10.0)
    assert not b.should_finalize(now=11.0)        # only 1s since last sign
    assert b.should_finalize(now=12.5)            # pause elapsed
    b.finalized = True
    assert not b.should_finalize(now=20.0)        # already finalized
    b.clear()
    assert b.glosses == [] and not b.should_finalize(now=99.0)


def test_translator_offline_fallback_formats_glosses():
    # _fallback is what runs with no API key / on any API error.
    assert Translator._fallback(["want", "coffee"]) == "Want coffee"
    assert Translator._fallback(["I_LOVE_YOU"]) == "I love you"
    assert Translator._fallback([]) == ""


def test_llm_request_uses_fable_with_fallbacks():
    from asl import config as C
    from asl.llm import build_request

    req = build_request("ME WANT COFFEE", system="sys", max_tokens=2048)
    assert req["model"] == "claude-fable-5-2" == C.LLM_MODEL
    assert "thinking" not in req              # Fable thinking is always on
    assert "temperature" not in req           # sampling params 400 on Fable
    assert req["output_config"] == {"effort": "low"}
    assert req["fallbacks"] == "default"
    assert req["betas"] == ["server-side-fallback-2026-07-01"]
    assert req["system"] == "sys"
    assert req["messages"] == [{"role": "user", "content": "ME WANT COFFEE"}]


def test_translator_without_key_uses_fallback(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    t = Translator()
    assert not t.available
    assert t.to_sentence(["drink", "now"]) == "Drink now"
