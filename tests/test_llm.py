import dataclasses

from ska.llm import GeminiLLM, build_llm, gemini_text


def test_gemini_text_joins_answer_parts_and_skips_thoughts():
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"thought": True, "text": "planning"},
                        {"text": "Employees get 24 days [1]."},
                    ]
                }
            }
        ]
    }
    assert gemini_text(payload) == "Employees get 24 days [1]."


def test_gemini_text_empty_when_blocked():
    assert gemini_text({"candidates": []}) is None
    assert gemini_text({}) is None


def test_build_llm_gemini_requires_a_key(settings, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    configured = dataclasses.replace(settings, llm_provider="gemini", llm_model="gemini-3.5-flash")
    assert build_llm(configured) is None


def test_build_llm_gemini_uses_the_configured_model(settings, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-a-secret")
    configured = dataclasses.replace(settings, llm_provider="gemini", llm_model="gemini-3.5-flash")
    llm = build_llm(configured)
    assert isinstance(llm, GeminiLLM)
    assert llm._model == "gemini-3.5-flash"
