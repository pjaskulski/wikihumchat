import asyncio
import csv
import io
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from config import Settings
from people_search import (
    PROFILE, FastSearchUnavailable, candidates_from_rows, eligible_question,
    question_period, source_range, try_people_search, validate_selection,
)
from progress import Progress


QUESTION = "Jakich znasz artystów związanych z Krakowem, żyjących w XVI-XVIII wieku?"
PLAN = {"use_fast_search": True, "family": "artists", "place_terms": ["Kraków", "krakowsk", "Krakow"]}
HEADERS = ["item", "itemLabel", "description", "birthFacts", "deathFacts", "floruitFacts"]
ROW = ["Q1", "Jan Testowy", "(XVI w.) malarz krakowski", "1500-01-01T00:00:00Z@9", "1550-01-01T00:00:00Z@9", ""]
LATE = ["Q2", "Późniejszy malarz", "(1901-1980) malarz krakowski, badacz sztuki XVI w.", "1901-01-01T00:00:00Z@9", "1980-01-01T00:00:00Z@9", ""]


def csv_result(headers, rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";")
    writer.writerow(headers)
    writer.writerows(rows)
    return {"isError": False, "content": [{"type": "text", "text": buffer.getvalue()}]}


def decision(identifier="Q1", include=True, **extra):
    return {"id": identifier, "include": include,
            "profession_quote": "malarz" if include else "", "place_quote": "krakowski" if include else "", **extra}


def setup(rows=None, **options):
    config = Settings(model_api_key="test-key", **options)
    tools = [SimpleNamespace(name=name, inputSchema={"properties": {"sparql": {}, "K": {}}})
             for name in ("execute_sparql", "get_wikibase_info")]
    dataset = rows if rows is not None else [ROW, LATE]

    async def call(name, arguments):
        if name == "get_wikibase_info":
            return {"content": [{"type": "text", "text": "WikiHum"}]}
        if arguments["sparql"].startswith("SELECT ?entity"):
            return csv_result(["entity", "label"], list(PROFILE.items()))
        query = arguments["sparql"]
        limit, offset = int(re.search(r"LIMIT (\d+)", query)[1]), int(re.search(r"OFFSET (\d+)", query)[1])
        assert arguments["K"] == limit
        return csv_result(HEADERS, dataset[offset:offset + limit])
    model = SimpleNamespace(plan_people_search=AsyncMock(return_value=PLAN),
                            select_people=AsyncMock(return_value=[decision()]))
    mcp = SimpleNamespace(call_tool=AsyncMock(side_effect=call))
    return model, mcp, tools, config


def run(state, question=QUESTION, history=None, language="pl"):
    model, mcp, tools, config = state
    return asyncio.run(try_people_search(model, mcp, tools, question, history or [], Progress(), config, language))


@pytest.mark.parametrize("question,expected", [
    (QUESTION, (1501, 1800)),
    ("artyści od XVI do XVIII wieku", (1501, 1800)),
    ("artyści w XVII w.", (1601, 1700)),
    ("artists in the 16th–18th centuries", (1501, 1800)),
    ("people 1500-1800", (1500, 1800)),
])
def test_period_is_derived_from_question_not_invented_by_model(question, expected):
    assert question_period(question) == expected


@pytest.mark.parametrize("question", [
    "Jakie miejscowości będące własnością monarszą znajdowały się w powiecie proszowickim?",
    "Jakie miejscowości były związane z artystami w XVI-XVIII wieku?",
    "Jakie źródła opisują malarzy XVI-XVIII wieku?",
    "Kim był malarz Jan Matejko?",
    "Którzy z nich byli malarzami?",
    "Ilu artystów działało w Krakowie w XVIII wieku?",
    "Wymień wszystkich artystów Krakowa w XVI-XVIII wieku.",
    "Jakich malarzy urodzonych w XVI wieku znasz?",
])
def test_other_question_types_keep_general_path_without_extra_model_calls(question):
    assert not eligible_question(question)
    state = setup()
    assert run(state, question) is None
    state[0].plan_people_search.assert_not_awaited()
    state[1].call_tool.assert_not_awaited()


def test_fast_path_builds_grounded_table_and_filters_later_people_before_model():
    state = setup()
    result = run(state)
    assert result is not None
    answer, sources, limited, _, _ = result
    assert "Jan Testowy" in answer and "Późniejszy malarz" not in answer
    assert "(XVI w.) malarz krakowski" in answer
    assert sources == [{"id": "Q1", "url": "https://wikihum.lab.dariah.pl/wiki/Item:Q1"}]
    assert not limited
    assert len(state[0].select_people.await_args.args[3]) == 1
    assert state[1].call_tool.await_count == 3  # Kontekst, profil, jedna kwerenda.


def test_pagination_fetches_every_page_and_deduplicates_before_selection():
    row2 = [*ROW]
    row2[0:2] = ["Q3", "Druga osoba"]
    state = setup([ROW, ROW, row2], people_search_page_size=2)
    state[0].select_people.return_value = [decision("Q1"), decision("Q3")]
    result = run(state)
    assert {source["id"] for source in result[1]} == {"Q1", "Q3"}
    assert result[0].count("| Jan Testowy |") == 1
    assert state[1].call_tool.await_count == 4


def test_page_limit_never_publishes_truncated_sample_as_a_complete_result():
    state = setup([ROW, ROW], people_search_page_size=1, people_search_max_pages=1)
    assert run(state) is None
    state[0].select_people.assert_not_awaited()


def test_schema_mismatch_and_model_declined_plan_return_to_general_handler():
    state = setup()
    state[0].plan_people_search.return_value = {"use_fast_search": False, "family": "general", "place_terms": []}
    assert run(state) is None
    state[1].call_tool.assert_not_awaited()
    state = setup()
    state[1].call_tool.side_effect = None
    state[1].call_tool.return_value = {"content": [{"type": "text", "text": "Inna baza"}]}
    assert run(state) is None
    state[0].select_people.assert_not_awaited()


def test_planned_professions_cannot_add_people_or_fabricate_source_quotes():
    candidates = candidates_from_rows([ROW], HEADERS, (1501, 1800))
    for decisions in ([decision("Q999")], [decision(), decision()], [],
                      [decision(place_quote="Warszawa")], [decision(profession_quote="rzeźbiarz")]):
        with pytest.raises(FastSearchUnavailable):
            validate_selection(decisions, candidates, PLAN)
    assert validate_selection([decision()], candidates, PLAN) == {"Q1"}


def test_uncertain_century_and_cross_century_lifetime_are_not_replaced_with_boundaries():
    assert source_range("1701-01-01T00:00:00Z@7") == (1701, 1800)
    assert source_range("1560-01-01T00:00:00Z@9") == (1560, 1560)
    old = ["Q4", "Rzeźbiarz", "(2. poł. XVIII w.) rzeźbiarz krakowski", "", "", "1701-01-01T00:00:00Z@7"]
    unknown = ["Q5", "Nieznany", "malarz krakowski", "", "", ""]
    assert [person["id"] for person in candidates_from_rows([old, unknown], HEADERS, (1501, 1800))] == ["Q4"]
    assert old[3] == "" and old[4] == ""


def test_english_uses_same_source_rows_and_localized_introduction():
    state = setup()
    result = run(state, language="en")
    assert "| Person | QID | WikiHum description |" in result[0]
    assert "Jan Testowy" in result[0]
    assert "malarz krakowski" in result[0]


def test_malicious_place_value_is_a_literal_and_does_not_change_query_structure():
    from people_search import build_query
    query = build_query({**PLAN, "place_terms": ['Kraków\") } UNION { ?x ?y ?z } #']}, 250, 0)
    assert '\\"' in query
    assert query.endswith("LIMIT 250 OFFSET 0")


def test_one_unsupported_quote_is_repaired_without_repeating_queries_or_losing_valid_people():
    row2 = [*ROW]
    row2[0:2] = ["Q3", "Druga osoba"]
    state = setup([ROW, row2])
    state[0].select_people.side_effect = [
        [decision("Q1"), decision("Q3", place_quote="Akademia Jagiellońska")],
        [decision("Q3")],
    ]
    result = run(state)
    assert {source["id"] for source in result[1]} == {"Q1", "Q3"}
    assert state[1].call_tool.await_count == 3
    assert len(state[0].select_people.await_args.args[3]) == 1


def test_unconfirmed_candidate_after_one_repair_is_not_added_as_a_speculative_note():
    row2 = [*ROW]
    row2[0:2] = ["Q3", "Niepotwierdzona osoba"]
    state = setup([ROW, row2])
    bad = decision("Q3", place_quote="Akademia Jagiellońska")
    state[0].select_people.side_effect = [[decision("Q1"), bad], [bad]]
    result = run(state)
    assert {source["id"] for source in result[1]} == {"Q1"}
    assert "Niepotwierdzona osoba" not in result[0]
    assert state[0].select_people.await_count == 2


def test_union_of_separate_centuries_is_not_reinterpreted_as_only_the_last_century():
    assert question_period("Jakich artystów znasz w XVI i XVIII wieku?") is None


def test_disabling_feature_or_another_database_never_invokes_specialized_model():
    for options in ({"people_search_enabled": False}, {"wikihum_base_url": "https://example.org"}):
        state = setup(**options)
        assert run(state) is None
        state[0].plan_people_search.assert_not_awaited()
        state[1].call_tool.assert_not_awaited()


def test_original_description_is_selected_in_the_interface_language_when_available():
    from people_search import render_people
    headers = [*HEADERS, "descriptionLanguage"]
    english = [*ROW]
    english[2] = "(16th century) Krakow painter"
    people = candidates_from_rows([[*english, "en"], [*ROW, "pl"]], headers, (1501, 1800))
    config = Settings(model_api_key="key")
    assert "Krakow painter" in render_people(people, {"Q1"}, config, "en")[0]
    assert "malarz krakowski" in render_people(people, {"Q1"}, config, "pl")[0]


@pytest.mark.parametrize("question", [
    "Jakie drukarnie działały w Krakowie w XVI wieku?",
    "Jakie obrazy artystów Krakowa pochodzą z XVI wieku?",
    "Jakich artystów Rzymu z I wieku p.n.e. znasz?",
])
def test_works_workshops_and_bce_queries_do_not_enter_people_listing(question):
    assert not eligible_question(question)
