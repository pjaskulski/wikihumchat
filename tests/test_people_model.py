import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from config import Settings
from errors import ChatError
from model_client import ModelClient


PLAN = {"use_fast_search": True, "family": "artists", "place_terms": ["Kraków", "krakowsk"]}


def test_specialized_planner_accepts_only_schema_valid_json_or_the_expected_tool():
    async def run():
        bodies = []
        def handler(request):
            body = json.loads(request.content)
            bodies.append(body)
            assert body["think"] is False
            assert body["options"]["temperature"] == 0
            assert "private-history" not in body["messages"][0]["content"]
            if len(bodies) == 1:
                message = {"role": "assistant", "content": json.dumps(PLAN)}
            else:
                message = {"role": "assistant", "content": None, "tool_calls": [{"function": {
                    "name": "plan_people_listing", "arguments": PLAN,
                }}]}
            return httpx.Response(200, json={"done": True, "done_reason": "stop", "message": message})
        config = Settings(ollama_api_key="private-key", ollama_model="test-model", ollama_think="high",
                          model_max_output_tokens=15000, model_diagnostics_file="")
        async with ModelClient(config, transport=httpx.MockTransport(handler)) as client:
            for _ in range(2):
                assert await client.plan_people_search("Artyści Krakowa XVI-XVIII wieku", [], (1501, 1800)) == PLAN
        assert config.ollama_think == "high"
    asyncio.run(run())


@pytest.mark.parametrize("content", [
    "Nie wiem", '{"use_fast_search":"true","family":"artists","place_terms":["Kraków"]}',
    '{"use_fast_search":true,"family":"invented","place_terms":["Kraków"]}',
    '{"use_fast_search":true,"family":"artists","place_terms":["Kraków"],"sparql":"private"}',
])
def test_invalid_specialized_decision_cannot_be_used_as_search_parameters(content):
    async def run():
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"done": True,
            "message": {"role": "assistant", "content": content}}))
        config = Settings(ollama_api_key="test-key", ollama_model="test-model", model_diagnostics_file="")
        async with ModelClient(config, transport=transport) as client:
            with pytest.raises(ChatError) as error:
                await client.plan_people_search("Pytanie", [], (1501, 1800))
            assert error.value.code == "people_step_invalid"
            assert "private" not in error.value.message
    asyncio.run(run())


def test_compact_selection_is_normalized_and_checked_against_source_quotes():
    from people_search import validate_selection
    candidates = [{"id": "Q1", "label": "Jan", "descriptions": ["(XVI w.) malarz krakowski"],
                   "birth": [], "death": [], "floruit": []}]

    async def run():
        def handler(request):
            body = json.loads(request.content)
            assert body["tools"][0]["function"]["name"] == "select_people"
            return httpx.Response(200, json={"done": True, "message": {
                "role": "assistant", "content": '{"decisions":[["Q1","malarz","krakowski"]]}',
            }})
        config = Settings(ollama_api_key="key", ollama_model="model", model_diagnostics_file="")
        async with ModelClient(config, transport=httpx.MockTransport(handler)) as client:
            decisions = await client.select_people("Artyści Krakowa XVI w.", PLAN, (1501, 1600), candidates)
        assert validate_selection(decisions, candidates, PLAN) == {"Q1"}
    asyncio.run(run())
