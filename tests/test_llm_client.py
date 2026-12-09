"""Core LLM client request compatibility tests."""

from omnisg.llm.client import LLMClient


class _Response:
    status_code = 200
    is_error = False


def test_luna_uses_reasoning_chat_parameters(monkeypatch):
    captured = {}

    def fake_post(url, *, json, headers, timeout):
        captured.update(json)
        return _Response()

    monkeypatch.setattr("omnisg.llm.client.httpx.post", fake_post)
    client = LLMClient({
        "name": "gpt-5.6-luna",
        "provider": "openai",
        "model_id": "gpt-5.6-luna",
        "base_url": "https://example.test/v1",
    })
    client._post_chat({
        "model": "gpt-5.6-luna",
        "messages": [],
        "temperature": 0,
        "max_tokens": 123,
    })

    assert "temperature" not in captured
    assert "max_tokens" not in captured
    assert captured["reasoning_effort"] == "low"
    assert captured["max_completion_tokens"] == 123


def test_regular_model_keeps_standard_parameters(monkeypatch):
    captured = {}

    def fake_post(url, *, json, headers, timeout):
        captured.update(json)
        return _Response()

    monkeypatch.setattr("omnisg.llm.client.httpx.post", fake_post)
    client = LLMClient({
        "name": "vision-model",
        "provider": "openai_compat",
        "model_id": "vision-model",
        "base_url": "https://example.test/v1",
    })
    client._post_chat({"model": "vision-model", "messages": [], "temperature": 0})

    assert captured["temperature"] == 0
    assert "reasoning_effort" not in captured
    assert "max_completion_tokens" not in captured
