import asyncio
from contextlib import asynccontextmanager
import csv
import io
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from chat_service import ChatService
from config import Settings
from model_client import ModelClient
from people_search import PROFILE


def csv_result(headers, rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";")
    writer.writerow(headers)
    writer.writerows(rows)
    return {"isError": False, "content": [{"type": "text", "text": buffer.getvalue()}]}


def test_full_service_uses_only_three_small_model_calls_and_a_source_built_table():
    requests = []
    def transport(request):
        body = json.loads(request.content)
        requests.append(body)
        name = body["tools"][0]["function"]["name"]
        if name == "classify_wikihum_scope":
            message = {"role": "assistant", "content": None, "tool_calls": [{"function": {
                "name": name, "arguments": {"in_scope": True},
            }}]}
        else:
            value = ({"use_fast_search": True, "family": "artists", "place_terms": ["Kraków", "krakowsk"]}
                     if name == "plan_people_listing" else {"decisions": [["Q1", "malarz", "krakowski"]]})
            message = {"role": "assistant", "content": json.dumps(value)}
        return httpx.Response(200, json={"done": True, "message": message})

    async def call(name, arguments):
        if name == "get_wikibase_info":
            return {"content": [{"type": "text", "text": "WikiHum"}]}
        if arguments["sparql"].startswith("SELECT ?entity"):
            return csv_result(["entity", "label"], list(PROFILE.items()))
        assert arguments["K"] == 250
        return csv_result(["item", "itemLabel", "description", "birthFacts", "deathFacts", "floruitFacts"], [
            ["Q1", "Jan Testowy", "(XVI w.) malarz krakowski", "", "", "1501-01-01T00:00:00Z@7"],
        ])
    tools = [SimpleNamespace(name=name, inputSchema={"type": "object", "properties": {"sparql": {}, "K": {}}})
             for name in ("execute_sparql", "get_wikibase_info")]
    mcp = SimpleNamespace(list_tools=AsyncMock(return_value=tools), call_tool=AsyncMock(side_effect=call))
    @asynccontextmanager
    async def mcp_factory(_):
        yield mcp
    config = Settings(ollama_api_key="private-key", ollama_model="model", model_diagnostics_file="")
    service = ChatService(config, mcp_factory=mcp_factory,
        model_factory=lambda s: ModelClient(s, transport=httpx.MockTransport(transport)))
    result = asyncio.run(service.reply({"message": "Jakich artystów Krakowa żyjących w XVI-XVIII wieku znasz?"}))
    assert len(requests) == 3
    assert all(len(body["messages"]) == 2 for body in requests)
    assert "| Jan Testowy |" in result["answer"]
    assert "malarz krakowski" in result["answer"]
    assert result["sources"][0]["id"] == "Q1"
    assert len(result["history"]) == 2
    assert mcp.call_tool.await_count == 3


def test_general_place_listing_preserves_all_63_reference_ids_and_sends_k():
    from pathlib import Path
    reference = json.loads((Path(__file__).parent / "royal_places_reference.json").read_text())
    ids = reference["expected_ids"]
    requests = []

    def reply(content=None, name=None, arguments=None):
        message = {"role": "assistant", "content": content}
        if name:
            message["tool_calls"] = [{"function": {"name": name, "arguments": arguments}}]
        return httpx.Response(200, json={"done": True, "message": message})

    def transport(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            return reply(name="classify_wikihum_scope", arguments={"in_scope": True})
        if len(requests) == 2:
            assert all(tool["function"]["name"] not in {"plan_people_listing", "select_people"}
                       for tool in body["tools"])
            return reply(name="execute_sparql", arguments={"sparql": "SELECT ?item ?itemLabel WHERE {} LIMIT 200"})
        if len(requests) == 3:
            source = json.loads(body["messages"][-1]["content"])["call_id"]
            return reply(name="prepare_record_list", arguments={"name_heading": "Miejscowość", "sources": [{
                "call_id": source, "item_column": "item", "label_column": "itemLabel",
            }]})
        assert "tools" not in body
        return reply("[[WIKIHUM_RECORD_LIST]]")

    tools = [SimpleNamespace(name="execute_sparql", description="Query", inputSchema={
        "type": "object", "properties": {"sparql": {"type": "string"}, "K": {"type": "integer"}},
        "required": ["sparql"],
    })]
    # Nazwy są testowymi etykietami; sprawdzamy zachowanie zestawu QID i brak obcięcia do 10.
    mcp = SimpleNamespace(list_tools=AsyncMock(return_value=tools), call_tool=AsyncMock(
        return_value=csv_result(["item", "itemLabel"], [[identifier, "Rekord " + identifier] for identifier in ids])))
    @asynccontextmanager
    async def mcp_factory(_):
        yield mcp
    config = Settings(ollama_api_key="private-key", ollama_model="model", model_diagnostics_file="")
    service = ChatService(config, mcp_factory=mcp_factory,
        model_factory=lambda s: ModelClient(s, transport=httpx.MockTransport(transport)))
    result = asyncio.run(service.reply({"message": reference["question"]}))
    assert {source["id"] for source in result["sources"]} == set(ids)
    assert len(result["sources"]) == 63
    assert mcp.call_tool.await_args.args[1]["K"] == 200
    assert mcp.call_tool.await_count == 1
    assert len(requests) == 4


@pytest.mark.parametrize('question', [
    'Znajdź osoby o imieniu i nazwisku Jan Kostka.',
    'Znajdź w WikiHum osoby o imieniu i nazwisku Jan Kostka. Podaj odnośniki do rekordów.',
])
def test_exact_person_name_uses_model_only_for_scope_and_builds_table_directly(question):
    requests = []
    def transport(request):
        body = json.loads(request.content)
        requests.append(body)
        assert len(requests) == 1
        assert body['tools'][0]['function']['name'] == 'classify_wikihum_scope'
        return httpx.Response(200, json={'done': True, 'message': {'role': 'assistant', 'tool_calls': [
            {'function': {'name': 'classify_wikihum_scope', 'arguments': {'in_scope': True}}},
        ]}})

    async def call(name, arguments):
        if name == 'get_wikibase_info':
            return {'content': [{'type': 'text', 'text': 'WikiHum'}]}
        if arguments['sparql'].startswith('SELECT ?entity'):
            return csv_result(['entity', 'label'], [('P27', 'jest to'), ('Q5', 'człowiek')])
        assert arguments['K'] == 250
        assert 'wdt:P27 wd:Q5 ; rdfs:label' in arguments['sparql']
        return csv_result(['item', 'itemLabel', 'descriptionPlFirst', 'descriptionEnFirst'], [
            ['Q1', 'Kostka Jan', 'opis źródłowy pierwszy', 'first source description'],
            ['Q2', 'Jan Kostka', 'opis źródłowy drugi', 'second source description'],
        ])
    tools = [SimpleNamespace(name=name, inputSchema={'properties': {'K': {}}})
             for name in ('execute_sparql', 'get_wikibase_info')]
    mcp = SimpleNamespace(list_tools=AsyncMock(return_value=tools), call_tool=AsyncMock(side_effect=call))
    @asynccontextmanager
    async def mcp_factory(_):
        yield mcp
    config = Settings(ollama_api_key='test-key', ollama_model='model', model_diagnostics_file='')
    service = ChatService(config, mcp_factory=mcp_factory,
        model_factory=lambda s: ModelClient(s, transport=httpx.MockTransport(transport)))
    result = asyncio.run(service.reply({'message': question}))
    assert len(requests) == 1
    assert mcp.call_tool.await_count == 3
    assert len(result['sources']) == 2
    assert 'opis źródłowy pierwszy' in result['answer']
    assert 'opis źródłowy drugi' in result['answer']
    assert len(result['history']) == 2
