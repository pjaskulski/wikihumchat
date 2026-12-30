"""Przełączenie po awarii Ollama w obrębie jednego pytania, bez sieci."""

import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from config import Settings
from errors import ChatError
from model_client import ModelClient
from scripts.check_connections import run


CONFIG = Settings(ollama_api_key="private-cloud", ollama_model="cloud",
                  model_base_url="https://gpu.example/v1", model_api_key="private-gpu",
                  model_name="gpu", model_diagnostics_file="")
QUESTION = [{"role": "user", "content": "private-question"}]


def gpu_answer():
    return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": "gotowy",
    }}]})


@pytest.mark.parametrize("failure", [408, 429, 500, 503, 504, httpx.ConnectError,
                                      httpx.RemoteProtocolError, httpx.ReadTimeout, TimeoutError])
def test_auto_switches_once_for_this_question_only(failure):
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        body = json.loads(request.content)
        assert body["messages"] == QUESTION
        if request.url.host == "ollama.com":
            assert request.headers["authorization"] == "Bearer private-cloud"
            if isinstance(failure, int):
                return httpx.Response(failure)
            raise failure("private-error")
        assert request.headers["authorization"] == "Bearer private-gpu"
        assert body["model"] == "gpu"
        assert not {"think", "options", "tools", "tool_choice"} & body.keys()
        return gpu_answer()

    async def check():
        for _ in range(2):
            async with ModelClient(CONFIG, transport=httpx.MockTransport(handler)) as client:
                for _ in range(2):
                    message = await client.complete(QUESTION, [], allow_tools=False)
                    assert message["content"] == "gotowy"
    asyncio.run(check())
    assert hosts == ["ollama.com", "gpu.example", "gpu.example"] * 2


@pytest.mark.parametrize("config,status,expected_hosts", [
    (CONFIG, 400, ["ollama.com"]), (CONFIG, 401, ["ollama.com"]),
    (CONFIG, 403, ["ollama.com"]), (CONFIG, 404, ["ollama.com"]),
    (CONFIG, 200, ["ollama.com"]),  # niepoprawny dokument JSON
    (replace(CONFIG, model_provider="ollama"), 503, ["ollama.com"]),
    (replace(CONFIG, model_api_key=""), 503, ["ollama.com"]),
    (replace(CONFIG, model_name=""), 503, ["ollama.com"]),
    (replace(CONFIG, model_provider="chat_completions"), 503, ["gpu.example"]),
    (CONFIG, 503, ["ollama.com", "gpu.example"]),
])
def test_failure_never_loops_or_changes_explicit_provider(config, status, expected_hosts):
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        return httpx.Response(status, text="private-error")

    async def check():
        async with ModelClient(config, transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(ChatError) as error:
                await client.complete(QUESTION, [], allow_tools=False)
            assert "private" not in error.value.message
            assert error.value.message.count(client.diagnostic_id) == 1
    asyncio.run(check())
    assert hosts == expected_hosts


def test_scope_limits_and_diagnostics_survive_switch(tmp_path):
    path = tmp_path / "attempts.jsonl"
    config = replace(CONFIG, model_diagnostics_file=str(path), model_send_chat_template_kwargs=False)

    def handler(request):
        body = json.loads(request.content)
        if request.url.host == "ollama.com":
            return httpx.Response(429, text="private-error")
        assert "chat_template_kwargs" not in body
        if "tools" not in body:
            assert body["max_tokens"] == config.model_max_output_tokens
            return gpu_answer()
        assert body["max_tokens"] == 256 and body["tool_choice"] == "required"
        assert "call an available function tool" not in body["messages"][0]["content"]
        return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "tool_calls": [{"function": {
                "name": "classify_wikihum_scope", "arguments": '{"in_scope":true}',
            }}],
        }}]})

    async def check():
        async with ModelClient(config, transport=httpx.MockTransport(handler)) as client:
            assert await client.check_scope("private-question", []) is True
            await client.complete(QUESTION, [], allow_tools=False)
    asyncio.run(check())
    raw = path.read_text()
    assert "private" not in raw
    events = [json.loads(line) for line in raw.splitlines()]
    assert len({e["diagnostic_id"] for e in events}) == 1
    assert [e["call_index"] for e in events] == [1, 2, 3]
    assert [e["request"]["model"] for e in events] == ["cloud", "gpu", "gpu"]
    assert events[0]["fallback_to"] == "chat_completions"
    assert [e["request"]["purpose"] for e in events[:2]] == ["scope_check"] * 2


def test_connection_probe_uses_application_routing():
    def handler(request):
        return httpx.Response(503) if request.url.host == "ollama.com" else gpu_answer()

    client = ModelClient(CONFIG, transport=httpx.MockTransport(handler))
    with patch.object(Settings, "from_env", return_value=CONFIG), patch("model_client.ModelClient", return_value=client):
        report = asyncio.run(run(SimpleNamespace(mode="model"), {}))
    assert report["model"]["status"] == "ok"
    assert report["initial_provider"] == "ollama"
    assert report["provider"] == "chat_completions"
    assert report["model_name"] == "gpu"
