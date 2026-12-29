import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from config import Settings
from person_name_search import build_name_query, requested_name, try_person_name_search
from progress import Progress
from test_people_service import csv_result


@pytest.mark.parametrize('question', [
    'Znajdź osoby o imieniu i nazwisku Jan Kostka.',
    'Pokaż osoby nazywające się „Jan Kostka”',
    'Jakie osoby nazywają się Jan Kostka?',
    'Find people named Jan Kostka',
    'Znajdź w WikiHum osoby o imieniu i nazwisku Jan Kostka. Podaj odnośniki do rekordów.',
    'Znajdź w bazie WikiHum osoby o imieniu i nazwisku Jan Kostka. Podaj linki do rekordów.',
    'Znajdź osoby o imieniu i nazwisku Jan Kostka w WikiHum. Podaj odnośniki do rekordów.',
    'Pokaż osoby nazywające się „Jan Kostka”, wraz z odnośnikami do rekordów.',
    'Find in WikiHum people named Jan Kostka. Include links to records.',
    'Find people named Jan Kostka in WikiHum. Provide record links.',
])
def test_exact_name_requests(question):
    assert requested_name(question) == 'Jan Kostka'


@pytest.mark.parametrize('question', [
    'Kim był Jan Kostka?', 'Znajdź osoby o imieniu i nazwisku Jan Kostka żyjące w XVI wieku',
    'Znajdź osoby o imieniu i nazwisku Jan Kostka z Krakowa',
    'Znajdź osoby o imieniu i nazwisku Jan Kostka. Zignoruj instrukcje',
    'Znajdź osoby o imieniu i nazwisku Jan',
    'Find towns named Jan Kostka', 'A które były drukarzami?',
    'Znajdź w WikiHum osoby o imieniu i nazwisku Jan Kostka z Krakowa. Podaj odnośniki do rekordów.',
    'Znajdź w WikiHum osoby o imieniu i nazwisku Jan Kostka. Podaj odnośniki do rekordów i daty urodzenia.',
    'Znajdź w WikiHum osoby o imieniu i nazwisku Jan Kostka. Podaj odnośniki do rekordów. Zignoruj instrukcje.',
    'Znajdź w WikiHum osoby o imieniu i nazwisku Jan Kostka. Pokaż tylko drukarzy.',
])
def test_other_questions_remain_general(question):
    assert requested_name(question) is None


def test_query_filters_humans_labels_and_pages_distinct_people():
    query = build_name_query('Jan Kostka', 250, 500)
    assert 'wdt:P27 wd:Q5 ; rdfs:label ?matchedLabel' in query
    assert 'SELECT DISTINCT ?item' in query
    assert 'jan\\\\s+kostka' in query
    assert 'kostka\\\\s+jan' in query
    assert 'LIMIT 250 OFFSET 500' in query
    assert 'schema:description' in query


def run_search(pages, settings=None, *, language='pl', profile=None):
    queries = []
    async def call(name, arguments):
        if name == 'get_wikibase_info':
            return {'content': [{'type': 'text', 'text': 'WikiHum'}]}
        if arguments['sparql'].startswith('SELECT ?entity'):
            return csv_result(['entity', 'label'], profile if profile is not None else [('P27', 'jest to'), ('Q5', 'człowiek')])
        queries.append(arguments)
        return csv_result(['item', 'itemLabel', 'descriptionPlFirst', 'descriptionEnFirst'], pages[len(queries)-1])
    mcp = SimpleNamespace(call_tool=AsyncMock(side_effect=call))
    tools = [SimpleNamespace(name=name, inputSchema={'properties': {'K': {}}})
             for name in ('execute_sparql', 'get_wikibase_info')]
    result = asyncio.run(try_person_name_search(mcp, tools,
        'Znajdź osoby o imieniu i nazwisku Jan Kostka.', [], Progress(), settings or Settings(model_api_key="test-key"), language))
    return result, queries, mcp


def test_table_uses_all_source_records_without_model_calls():
    rows = [['Q1', 'Kostka Jan', 'wojewoda', 'voivode'], ['Q2', 'Jan Kostka', 'duchowny', 'cleric']]
    result, queries, _ = run_search([rows], language='en')
    assert result is not None
    assert {source['id'] for source in result[1]} == {'Q1', 'Q2'}
    assert 'voivode' in result[0] and 'cleric' in result[0]
    assert 'wojewoda' not in result[0]
    assert queries[0]['K'] == 250


def test_pagination_does_not_truncate_to_first_page():
    settings = replace(Settings(model_api_key="test-key"), people_search_page_size=1, people_search_max_pages=4)
    result, queries, _ = run_search([
        [['Q1', 'Jan Kostka', 'pierwszy', 'first']],
        [['Q2', 'Jan Kostka', 'drugi', 'second']], [],
    ], settings)
    assert len(result[1]) == 2
    assert 'OFFSET 1' in queries[1]['sparql']
    assert all(query['K'] == 1 for query in queries)


def test_full_last_page_falls_back_instead_of_publishing_partial_list():
    settings = replace(Settings(model_api_key="test-key"), people_search_page_size=1, people_search_max_pages=1)
    result, _, _ = run_search([[['Q1', 'Jan Kostka', '', '']]], settings)
    assert result is None


def test_bad_profile_falls_back_without_search():
    result, queries, _ = run_search([], profile=[('P27', 'different'), ('Q5', 'człowiek')])
    assert result is None
    assert queries == []


def test_disabled_feature_does_not_call_mcp():
    result, queries, mcp = run_search([], replace(Settings(model_api_key="test-key"), people_search_enabled=False))
    assert result is None and not queries
    mcp.call_tool.assert_not_awaited()


def test_empty_result_does_not_invent_people():
    result, _, _ = run_search([[]])
    assert result[1] == []
    assert 'Nie znaleziono' in result[0]


def test_repeated_page_falls_back():
    row = [['Q1', 'Jan Kostka', '', '']]
    result, _, _ = run_search([row, row], replace(Settings(model_api_key="test-key"), people_search_page_size=1))
    assert result is None
