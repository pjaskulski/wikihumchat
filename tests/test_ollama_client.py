"""Natywny protokół Cloud: narzędzia, kontrola zakresu i bezpieczne błędy."""

import asyncio
import json
from dataclasses import replace

import httpx
import pytest
from jsonschema.validators import validator_for

from config import Settings
from errors import ChatError
from model_client import ModelClient
from tool_calls import prepare_tool_calls


TOOL = {"type": "function", "function": {"name": "search_items", "parameters": {
    "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
}}}


def settings(**kwargs):
    return Settings(ollama_api_key="private-cloud-key", ollama_model="cloud-test-model",
                    model_diagnostics_file="", **kwargs)


def document(content="Odpowiedź", calls=None, **extra):
    message = {"role": "assistant", "content": content, "thinking": "private-reasoning"}
    if calls is not None:
        message["tool_calls"] = calls
    return {"done": True, "done_reason": "stop", "message": message, **extra}


def completion(handler, messages=None, *, tools=None, allow_tools=True, require_tools=False):
    async def run():
        async with ModelClient(settings(), transport=httpx.MockTransport(handler)) as client:
            return await client.complete(messages or [{"role": "user", "content": "Pytanie"}],
                                         tools or [], allow_tools=allow_tools, require_tools=require_tools)
    return asyncio.run(run())


def test_native_request_authentication_parameters_and_reasoning_filtering():
    def handler(request):
        assert str(request.url) == "https://ollama.com/api/chat"
        assert request.headers["Authorization"] == "Bearer private-cloud-key"
        body = json.loads(request.content)
        assert body["model"] == "cloud-test-model"
        assert body["stream"] is False and body["think"] is True
        assert body["options"] == {"temperature": 0, "num_predict": 1500}
        assert not {"chat_template_kwargs", "max_tokens", "temperature", "tool_choice", "format", "tools"} & body.keys()
        return httpx.Response(200, json=document())
    assert completion(handler, allow_tools=False) == {"role": "assistant", "content": "Odpowiedź"}


def test_parallel_tool_calls_round_trip_with_generated_ids_and_native_tool_names():
    messages = [{"role": "system", "content": "Instrukcja"}, {"role": "user", "content": "Pytanie"}]
    original = json.dumps(messages)
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            assert body["tools"] == [TOOL]
            assert "tool_choice" not in body
            assert "call an available function tool" in body["messages"][0]["content"]
            return httpx.Response(200, json=document("", calls=[
                {"function": {"name": "search_items", "arguments": {"query": "Kostka"}}},
                {"function": {"name": "search_items", "arguments": {"query": "Bodniak"}}},
            ]))
        assistant = body["messages"][2]
        assert [call["function"]["arguments"] for call in assistant["tool_calls"]] == [
            {"query": "Kostka"}, {"query": "Bodniak"},
        ]
        assert all("id" not in call for call in assistant["tool_calls"])
        assert body["messages"][3:] == [
            {"role": "tool", "tool_name": "search_items", "content": "Q1: Kostka"},
            {"role": "tool", "tool_name": "search_items", "content": "Q2: Bodniak"},
        ]
        assert "private-reasoning" not in json.dumps(body)
        return httpx.Response(200, json=document("Potwierdzono Q1 i Q2"))

    async def run():
        async with ModelClient(settings(), transport=httpx.MockTransport(handler)) as client:
            reply = await client.complete(messages, [TOOL], require_tools=True)
            ids = [call["id"] for call in reply["tool_calls"]]
            assert len(set(ids)) == 2
            validator = validator_for(TOOL["function"]["parameters"])(TOOL["function"]["parameters"])
            parsed, normalized, _ = prepare_tool_calls(reply, {"search_items": validator}, set(), 1)
            assert len(parsed) == 2
            followup = messages + [normalized] + [
                {"role": "tool", "tool_call_id": identifier, "content": value}
                for identifier, value in zip(ids, ["Q1: Kostka", "Q2: Bodniak"])
            ]
            final = await client.complete(followup, [TOOL])
            assert final["content"] == "Potwierdzono Q1 i Q2"
    asyncio.run(run())
    assert json.dumps(messages) == original


@pytest.mark.parametrize("decision", [False, True])
def test_scope_uses_cloud_before_mcp_with_short_request_and_strict_boolean(decision):
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if len(bodies) == 1:
            assert body["think"] is False
            assert body["options"] == {"num_predict": 256, "temperature": 0}
            assert body["tools"][0]["function"]["name"] == "classify_wikihum_scope"
            assert "format" not in body  # Cloud nie obsługuje structured outputs.
            return httpx.Response(200, json=document(None, calls=[{"function": {
                "name": "classify_wikihum_scope", "arguments": {"in_scope": decision},
            }}]))
        assert body["think"] is True
        assert body["options"]["num_predict"] == 15000
        return httpx.Response(200, json=document())

    async def run():
        config = settings(model_max_output_tokens=15000, model_temperature=1,
                          model_reasoning_effort="low", model_send_chat_template_kwargs=False)
        async with ModelClient(config, transport=httpx.MockTransport(handler)) as client:
            assert await client.check_scope("Pytanie", []) is decision
            await client.complete([{"role": "user", "content": "Pytanie"}], [], allow_tools=False)
        assert config.model_enable_thinking is True
    asyncio.run(run())


@pytest.mark.parametrize("arguments", [{"in_scope": "false"}, {"in_scope": 0}, {}, {"in_scope": True, "x": 1}])
def test_cloud_scope_does_not_accept_invalid_or_truthy_decisions(arguments):
    async def run():
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=document(None, calls=[{
            "function": {"name": "classify_wikihum_scope", "arguments": arguments},
        }])))
        async with ModelClient(settings(), transport=transport) as client:
            with pytest.raises(ChatError) as error:
                await client.check_scope("Pytanie", [])
            assert error.value.code == "scope_invalid_response"
    asyncio.run(run())


@pytest.mark.parametrize("reply,code", [
    (httpx.Response(401, text="private-response"), "model_auth_error"),
    (httpx.Response(429, text="private-response"), "model_request_rejected"),
    (httpx.Response(500, text="private-response"), "model_server_error"),
    (httpx.Response(200, text="private-broken-json"), "model_invalid_response"),
    (httpx.Response(200, json=[]), "model_invalid_response"),
    (httpx.Response(200, json={"done": True}), "model_invalid_response"),
    (httpx.Response(200, json=document(error="private-server-error")), "model_server_error"),
    (httpx.Response(200, json=document(done=False)), "model_incomplete"),
    (httpx.Response(200, json=document(done_reason="length")), "model_incomplete"),
    (httpx.Response(200, json=document("")), "model_empty_response"),
    (httpx.Response(200, json=document(calls="private-invalid-type")), "model_invalid_response"),
])
def test_cloud_errors_are_safe_and_preserve_limits(reply, code):
    with pytest.raises(ChatError) as error:
        completion(lambda _: reply)
    assert error.value.code == code
    assert "private" not in error.value.message


def test_cloud_timeout_and_size_limit_are_still_enforced():
    def timeout(request):
        raise httpx.ReadTimeout("private-timeout", request=request)
    with pytest.raises(ChatError) as error:
        completion(timeout)
    assert error.value.code == "model_timeout"
    assert "private" not in error.value.message
    with pytest.raises(ChatError) as error:
        completion(lambda _: httpx.Response(200, content=b"x" * 240001))
    assert error.value.code == "model_response_too_large"


def test_cloud_diagnostics_record_provider_usage_and_only_lengths(tmp_path):
    path = tmp_path / "model.jsonl"

    async def run():
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=document(
            "private-answer", prompt_eval_count=40, eval_count=12,
        )))
        async with ModelClient(replace(settings(), model_diagnostics_file=str(path)), transport=transport) as client:
            await client.complete([{"role": "user", "content": "private-question"}], [], allow_tools=False)
    asyncio.run(run())
    raw = path.read_text()
    record = json.loads(raw)
    assert "private" not in raw
    assert record["request"]["provider"] == "ollama"
    assert record["request"]["model"] == "cloud-test-model"
    assert record["request"]["thinking_enabled"] is True
    assert record["request"]["reasoning_effort"] is None
    assert record["request"]["chat_template_kwargs_sent"] is False
    assert record["response"]["usage"] == {"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52}
    assert record["response"]["thinking_length"] == len("private-reasoning")


@pytest.mark.parametrize("in_scope,failover", [(True, False), (False, False), (True, True)])
def test_cloud_works_through_chat_service_and_checks_scope_before_mcp(in_scope, failover):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from chat_service import ChatService
    from scope_policy import SCOPE_REFUSAL

    requests = []
    connections = []
    mcp = SimpleNamespace(
        list_tools=AsyncMock(return_value=[SimpleNamespace(
            name="search_items", description="Search", inputSchema=TOOL["function"]["parameters"],
        )]),
        call_tool=AsyncMock(return_value={"content": [{"type": "text", "text": "Q1146: Stanisław Bodniak — historyk"}]}),
    )

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            assert not connections
            return httpx.Response(200, json=document(None, calls=[{"function": {
                "name": "classify_wikihum_scope", "arguments": {"in_scope": in_scope},
            }}]))
        if len(requests) == 2:
            return httpx.Response(200, json=document(None, calls=[{"function": {
                "name": "search_items", "arguments": {"query": "Stanisław Bodniak"},
            }}]))
        assert "Q1146" in body["messages"][-1]["content"]
        if failover and len(requests) == 4:
            assert request.url.path == "/v1/chat/completions"
            call = body["messages"][-2]["tool_calls"][0]
            assert call["id"] == body["messages"][-1]["tool_call_id"]
            assert json.loads(call["function"]["arguments"]) == {"query": "Stanisław Bodniak"}
            assert "tool_name" not in body["messages"][-1]
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
                "role": "assistant", "content": "Stanisław Bodniak Q1146 — historyk.",
            }}]})
        assert body["messages"][-1]["tool_name"] == "search_items"
        if failover:
            return httpx.Response(503)
        return httpx.Response(200, json=document("Stanisław Bodniak Q1146 — historyk."))

    @asynccontextmanager
    async def mcp_factory(_):
        connections.append("mcp")
        yield mcp

    config = settings(model_api_key="gpu-key" if failover else "")
    service = ChatService(config, mcp_factory=mcp_factory,
                          model_factory=lambda s: ModelClient(s, transport=httpx.MockTransport(handler)))
    reply = asyncio.run(service.reply({"message": "Kim był Stanisław Bodniak?"}))
    if in_scope:
        assert reply["sources"][0]["id"] == "Q1146"
        assert connections == ["mcp"]
        assert len(requests) == (4 if failover else 3)
        mcp.call_tool.assert_awaited_once_with("search_items", {"query": "Stanisław Bodniak"})
    else:
        assert reply["answer"] == SCOPE_REFUSAL
        assert not connections
        assert len(requests) == 1
    assert len(reply["history"]) == 2


@pytest.mark.parametrize("value,expected", [
    ("true", True), ("false", False), ("minimal", "minimal"),
    ("low", "low"), ("medium", "medium"), ("high", "high"), ("xhigh", "xhigh"),
])
@pytest.mark.parametrize("allow_tools", [True, False])
def test_named_thinking_level_is_sent_in_query_and_text_synthesis(value, expected, allow_tools):
    def handler(request):
        payload = json.loads(request.content)
        assert payload["think"] == expected
        assert type(payload["think"]) is type(expected)
        assert "chat_template_kwargs" not in payload
        assert "reasoning_effort" not in payload
        assert ("tools" in payload) is allow_tools
        return httpx.Response(200, json=document())

    async def run():
        config = settings(ollama_think=value)
        async with ModelClient(config, transport=httpx.MockTransport(handler)) as client:
            await client.complete([{"role": "user", "content": "Pytanie"}], [TOOL], allow_tools=allow_tools)
    asyncio.run(run())


def test_scope_cannot_inherit_named_level_and_main_level_survives_recovery(tmp_path):
    path = tmp_path / "model.jsonl"
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            assert payload["think"] is False
            return httpx.Response(200, json=document(None, calls=[{"function": {
                "name": "classify_wikihum_scope", "arguments": {"in_scope": True},
            }}]))
        assert payload["think"] == "low"
        if len(requests) == 2:
            return httpx.Response(200, json=document(""))
        return httpx.Response(200, json=document("Potwierdzono dane"))

    async def run():
        config = settings(ollama_think="low", model_enable_thinking=False)
        config = replace(config, model_diagnostics_file=str(path))
        async with ModelClient(config, transport=httpx.MockTransport(handler)) as client:
            assert await client.check_scope("Pytanie", []) is True
            with pytest.raises(ChatError) as error:
                await client.complete([{"role": "user", "content": "Pytanie"}], [], allow_tools=False)
            assert error.value.code == "model_empty_response"
            await client.complete([{"role": "user", "content": "Pytanie"}], [], allow_tools=False)
        assert config.ollama_think == "low"
        assert config.model_enable_thinking is False
    asyncio.run(run())
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert records[0]["request"]["ollama_think"] is False
    assert records[0]["request"]["reasoning_effort"] is None
    assert records[0]["request"]["thinking_enabled"] is False
    for record in records[1:]:
        assert record["request"]["ollama_think"] == "low"
        assert record["request"]["reasoning_effort"] == "low"
        assert record["request"]["thinking_enabled"] is True
    assert "private" not in path.read_text()
