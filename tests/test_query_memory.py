import json

from query_memory import QueryMemory, encoded_size
from result_sets import verify_result_set


def result(text, error=False):
    return {"isError": error, "content": [{"type": "text", "text": text}]}


def test_compaction_keeps_protocol_and_original_results_available():
    memory = QueryMemory()
    original = result("Q1: Źródło " + "dane " * 6000)
    memory.remember("call1", "search_items", {"query": "Kraków"}, original)
    messages = [{"role": "system", "content": "Instrukcja"}, {"role": "user", "content": "Pytanie"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "call1"}]},
                {"role": "tool", "tool_call_id": "call1", "content": json.dumps(original, ensure_ascii=False)}]
    before = json.dumps(messages)
    packed, count = memory.pack(messages, [], 5000)
    assert count == 1 and encoded_size(packed, []) <= 5000
    assert [m["role"] for m in packed] == [m["role"] for m in messages]
    assert packed[-1]["tool_call_id"] == "call1"
    assert json.loads(packed[-1]["content"])["preview_is_complete"] is False
    assert json.dumps(messages) == before
    fragments, offset = [], 0
    while True:
        part = json.loads(memory.read({"call_id": "call1", "offset": offset, "limit": 1000})["content"][0]["text"])
        fragments.append(part["result_json_fragment"])
        if part["next_offset"] is None:
            break
        offset = part["next_offset"]
    assert json.loads("".join(fragments)) == original


def test_cache_is_local_and_does_not_cache_errors():
    memory = QueryMemory()
    memory.remember("1", "search", {"x": 1, "y": 2}, result("OK"))
    assert memory.cached("search", {"y": 2, "x": 1}) is not None
    assert QueryMemory().cached("search", {"x": 1, "y": 2}) is None
    memory.remember("2", "error", {}, result("Błąd", True))
    assert memory.cached("error", {}) is None
    assert json.loads(memory.read({"call_id": "2"})["content"][0]["text"])["original_is_error"]
    assert memory.read({"call_id": "invented"})["isError"]


def test_compaction_prefers_listing_over_newer_discovery_results():
    memory = QueryMemory()
    listing = {**result(";item;name;description\n0;Q1;Jan;" + "opis " * 400
                       + "\n1;Q2;Piotr;" + "opis " * 400 + "\n"),
               "table_statistics": {"unique_entity_counts": {"item": 2}}}
    discovery = result("Wynik pomocniczy " * 2000)
    memory.remember("list", "execute_sparql", {}, listing)
    memory.remember("discovery", "search_properties", {}, discovery)
    messages = [
        {"role": "tool", "tool_call_id": key, "content": json.dumps(value)}
        for key, value in [("list", listing), ("discovery", discovery)]
    ]
    packed, changed = memory.pack(messages, [], 10000)
    assert changed == 1
    assert json.loads(packed[0]["content"]) == listing
    assert json.loads(packed[1]["content"])["archived"]
    assert encoded_size(packed, []) <= 10000


def test_count_verification_uses_full_table_after_compaction():
    memory = QueryMemory()
    listing = result(";item;description\n" + "\n".join(f"{i};Q{i};" + "opis " * 100 for i in range(1, 40)))
    count = result(";n\n0;39\n")
    memory.remember("list", "execute_sparql", {}, listing)
    memory.remember("count", "execute_sparql", {"count": True}, count)
    packed, changed = memory.pack([
        {"role": "tool", "tool_call_id": "list", "content": json.dumps(listing)},
        {"role": "tool", "tool_call_id": "count", "content": json.dumps(count)},
    ], [], 4000)
    assert changed == 1
    receipt, ids = verify_result_set(dict(list_call_id="list", count_call_id="count",
                                         item_column="item", count_column="n"), {
        key: record[2] for key, record in memory.results.items()
    })
    assert not receipt["isError"]
    assert len(ids) == 39
    assert json.loads(packed[0]["content"])["archived"]


def test_repeated_cached_results_are_referenced_even_below_context_limit_and_remain_readable():
    memory = QueryMemory()
    original = result("Q1: Opis " * 1000)
    for identifier in ("first", "second"):
        memory.remember(identifier, "execute_sparql", {"sparql": "SELECT ?x WHERE {} LIMIT 100"}, original)
    messages = [{"role": "tool", "tool_call_id": identifier, "content": json.dumps(original)}
                for identifier in ("first", "second")]
    packed, changed = memory.pack(messages, [], 100000)
    assert changed == 1
    assert json.loads(packed[0]["content"]) == original
    duplicate = json.loads(packed[1]["content"])
    assert duplicate["same_as_call_id"] == "first"
    assert duplicate["cached_result"] is True
    assert encoded_size(packed, []) < encoded_size(messages, [])
    read = json.loads(memory.read({"call_id": "second", "limit": 12000})["content"][0]["text"])
    assert read["result_json_fragment"].startswith('{"isError": false')
    assert original == memory.results["second"][2]


def test_identical_contents_of_different_queries_are_not_deduplicated():
    memory = QueryMemory()
    original = result("Q1: Opis " * 1000)
    memory.remember("one", "search", {"query": "one"}, original)
    memory.remember("two", "search", {"query": "two"}, original)
    messages = [{"role": "tool", "tool_call_id": identifier, "content": json.dumps(original)}
                for identifier in ("one", "two")]
    packed, changed = memory.pack(messages, [], 100000)
    assert changed == 0
    assert packed == messages


def test_table_reads_return_complete_rows_with_unambiguous_offsets():
    memory = QueryMemory()
    original = result('item;itemLabel;description\nQ1;Pierwszy;Opis pierwszy\nQ2;Drugi;Opis drugi\nQ3;Trzeci;Opis trzeci\n')
    memory.remember('list', 'execute_sparql', {'sparql': 'SELECT'}, original)
    first = json.loads(memory.read({'call_id': 'list', 'row_limit': 2})['content'][0]['text'])
    assert first['format'] == 'rows'
    assert first['columns'] == ['item', 'itemLabel', 'description']
    assert len(first['rows']) == 2 and first['next_offset'] == 2
    second = json.loads(memory.read({'call_id': 'list', 'offset': 2})['content'][0]['text'])
    assert second['rows'] == [['Q3', 'Trzeci', 'Opis trzeci']]
    assert second['next_offset'] is None
    assert second['total_rows'] == 3
    assert memory.results['list'][2] == original


def test_explicit_json_reads_remain_lossless_for_tables():
    memory = QueryMemory()
    original = result('item;itemLabel\nQ1;Jan\n')
    memory.remember('list', 'execute_sparql', {}, original)
    part = json.loads(memory.read({'call_id': 'list', 'format': 'json'})['content'][0]['text'])
    assert part['format'] == 'json' and json.loads(part['result_json_fragment']) == original


def test_same_read_range_through_duplicate_source_does_not_count_as_progress():
    memory = QueryMemory()
    original = result('item;itemLabel\nQ1;Jan\nQ2;Piotr\n')
    for identifier in ('a', 'b'):
        memory.remember(identifier, 'execute_sparql', {'sparql': 'same'}, original)
    initial = memory.progress_version
    memory.read({'call_id': 'a', 'row_limit': 1})
    assert memory.progress_version == initial + 1
    memory.read({'call_id': 'b', 'row_limit': 1})
    assert memory.progress_version == initial + 1
    memory.read({'call_id': 'b', 'offset': 1, 'row_limit': 1})
    assert memory.progress_version == initial + 2
    memory.read({'call_id': 'a', 'row_limit': 2})
    assert memory.progress_version == initial + 2


def test_nested_reads_are_rejected_without_new_progress():
    memory = QueryMemory()
    memory.remember('source', 'search_items', {}, result('Source'))
    read = memory.read({'call_id': 'source'})
    memory.remember('read', 'read_tool_result', {'call_id': 'source'}, read)
    before = memory.progress_version
    assert memory.read({'call_id': 'read'})['isError']
    assert memory.progress_version == before


def test_archived_table_has_columns_and_instruction_to_prepare_from_original():
    memory = QueryMemory()
    original = result('item;itemLabel;description\n' + '\n'.join(
        f'Q{i};Osoba {i};' + 'opis ' * 80 for i in range(1, 50)))
    memory.remember('list', 'execute_sparql', {}, original)
    packed, _ = memory.pack([{'role': 'tool', 'tool_call_id': 'list', 'content': json.dumps(original)}], [], 4000)
    stub = json.loads(packed[0]['content'])
    assert stub['table_preview']['columns'] == ['item', 'itemLabel', 'description']
    assert stub['table_preview']['total_rows'] == 49
    assert 'prepare_record_list' in stub['prepare']
    assert memory.results['list'][2] == original


def test_latest_successful_read_is_not_archived_again():
    memory = QueryMemory()
    original = result('item;itemLabel;description\n' + '\n'.join(
        f'Q{i};Osoba {i};' + 'opis ' * 80 for i in range(1, 50)))
    memory.remember('list', 'execute_sparql', {}, original)
    read = memory.read({'call_id': 'list', 'limit': 2000})
    memory.remember('read', 'read_tool_result', {'call_id': 'list', 'limit': 2000}, read)
    messages = [{'role': 'tool', 'tool_call_id': identifier, 'content': json.dumps(value)}
                for identifier, value in [('list', original), ('read', read)]]
    packed, _ = memory.pack(messages, [], 7000)
    assert json.loads(packed[0]['content'])['archived']
    assert json.loads(packed[1]['content']) == read
    assert encoded_size(packed, []) < 7000


def test_oversized_row_is_not_silently_truncated():
    memory = QueryMemory()
    memory.remember('list', 'execute_sparql', {}, result('item;itemLabel\nQ1;' + 'x' * 1000))
    assert memory.read({'call_id': 'list', 'limit': 100})['isError']
    assert memory.read({'call_id': 'list', 'format': 'json', 'limit': 100})['isError'] is False
