"""Pamięć wyników jednej kwerendy i odwracalne ograniczanie kontekstu modelu."""

import csv
import json
import re
from types import SimpleNamespace

from result_sets import table


READ_TOOL = SimpleNamespace(
    name="read_tool_result",
    description=(
        "Odczytaj zachowany wynik wcześniejszego narzędzia z bieżącego pytania. "
        "Wyniki oznaczone archived mają tylko podgląd, nie pełne dane. Podaj call_id "
        "oraz offset (początkowo 0); next_offset wskazuje dalszy fragment. Domyślne "
        "format=auto zwraca SPARQL jako columns i rows: offset/next_offset liczą wiersze. "
        "format=json zwraca result_json_fragment: offset/next_offset liczą znaki JSON. "
        "Nie mieszaj offsetów różnych formatów. limit to budżet znaków fragmentu; "
        "row_limit ogranicza liczbę wierszy. Czytaj tylko potrzebne nowe fragmenty. "
        "Do prepare_record_list podaj call_id oryginalnej tabeli; nie musisz jej "
        "przepisywać ani odczytywać w całości, jeśli warunki kwerendy wystarczają. "
        "Nie odczytuj wyników read_tool_result ani nie powtarzaj zewnętrznej kwerendy."
    ),
    inputSchema={"type": "object", "additionalProperties": False, "properties": {
        "call_id": {"type": "string", "minLength": 1},
        "offset": {"type": "integer", "minimum": 0},
        "limit": {"type": "integer", "minimum": 100, "maximum": 12000},
        "format": {"type": "string", "enum": ["auto", "rows", "json"]},
        "row_limit": {"type": "integer", "minimum": 1, "maximum": 100},
    }, "required": ["call_id"]},
)


def encoded_size(messages, tools):
    return len(json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False))


def memory_table(result):
    headers, rows = table(result)
    if (not any(headers) or any(header and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", header)
                                for header in headers)):
        raise ValueError
    return headers, rows


class QueryMemory:
    def __init__(self):
        self.results = {}
        self.cache = {}
        self.progress_version = 0
        self.read_ranges = {}

    @staticmethod
    def cache_key(name, arguments):
        return name, json.dumps(arguments, sort_keys=True, ensure_ascii=False)

    def remember(self, identifier, name, arguments, result):
        # Pamięć jest lokalna dla reply, nie współdzielona między użytkownikami.
        self.results[identifier] = (name, arguments, result)
        if not result.get("isError"):
            key = self.cache_key(name, arguments)
            if name != READ_TOOL.name and key not in self.cache:
                self.progress_version += 1
            self.cache[key] = result

    def cached(self, name, arguments):
        return self.cache.get(self.cache_key(name, arguments))

    def read(self, arguments):
        identifier = arguments["call_id"]
        if identifier not in self.results:
            return {"isError": True, "content": [{"type": "text", "text": "Nieznane call_id bieżącej kwerendy."}]}
        name, original_arguments, result = self.results[identifier]
        if name == READ_TOOL.name:
            return {"isError": True, "content": [{"type": "text", "text": (
                "Nie odczytuj wyniku odczytu. Użyj call_id oryginalnego narzędzia "
                "i next_offset poprzedniego fragmentu."
            )}]}
        if name == "execute_sparql" and not result.get("isError") and arguments.get("format") != "json":
            try:
                headers, rows = memory_table(result)
            except (ValueError, KeyError, TypeError, csv.Error):
                if arguments.get("format") == "rows":
                    return {"isError": True, "content": [{"type": "text", "text": "Wynik nie jest tabelą; użyj format=json."}]}
            else:
                return self._read_rows(identifier, name, original_arguments, headers, rows, arguments)
        raw = json.dumps(result, ensure_ascii=False)
        offset = arguments.get("offset", 0)
        limit = arguments.get("limit", 8000)
        end = min(offset + limit, len(raw))
        self._mark_read(name, original_arguments, "json", offset, end)
        return {"isError": False, "content": [{"type": "text", "text": json.dumps({
            "call_id": identifier, "tool": name, "arguments": original_arguments,
            "format": "json",
            "original_is_error": bool(result.get("isError")),
            "result_json_fragment": raw[offset:end], "offset": offset,
            "next_offset": end if end < len(raw) else None, "total_chars": len(raw),
        }, ensure_ascii=False)}]}

    def _mark_read(self, name, arguments, format_name, start, end):
        key = (self.cache_key(name, arguments), format_name)
        ranges = self.read_ranges.setdefault(key, [])
        if end <= start:
            return
        if not any(left <= start and end <= right for left, right in ranges):
            self.progress_version += 1
        ranges.append((start, end))
        merged = []
        for left, right in sorted(ranges):
            if merged and left <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], right))
            else:
                merged.append((left, right))
        self.read_ranges[key] = merged

    def _read_rows(self, identifier, name, original_arguments, headers, rows, arguments):
        start = arguments.get("offset", 0)
        budget = arguments.get("limit", 8000)
        selected, used = [], 0
        for row in rows[start:start + arguments.get("row_limit", 50)]:
            size = len(json.dumps(row, ensure_ascii=False)) + 2
            if used + size > budget:
                if not selected:
                    return {"isError": True, "content": [{"type": "text", "text": (
                        "Wiersz przekracza budżet. Zwiększ limit albo użyj format=json, offset=0."
                    )}]}
                break
            selected.append(row)
            used += size
        end = start + len(selected)
        self._mark_read(name, original_arguments, "rows", start, end)
        return {"isError": False, "content": [{"type": "text", "text": json.dumps({
            "call_id": identifier, "tool": name, "arguments": original_arguments,
            "format": "rows", "columns": headers, "rows": selected, "offset": start,
            "next_offset": end if end < len(rows) else None, "total_rows": len(rows),
            "original_is_error": False,
        }, ensure_ascii=False)}]}

    def pack(self, messages, tools, maximum):
        """Zastępuj duże wyniki podglądem, zachowując pełne pary protokołu."""
        packed = [dict(message) for message in messages]
        # Najnowszy świadomie pobrany fragment musi pozostać dostępny. W przeciwnym
        # razie model może odczytywać dane, które zaraz ponownie archiwizujemy.
        latest_read = next((message.get("tool_call_id") for message in reversed(messages)
                            if message["role"] == "tool"
                            and self.results.get(message.get("tool_call_id"), (None,))[0] == READ_TOOL.name
                            and not self.results[message["tool_call_id"]][2].get("isError")), None)
        changed, duplicates, first_calls = set(), set(), {}
        for index, message in enumerate(messages):
            identifier = message.get("tool_call_id")
            if message["role"] != "tool" or identifier not in self.results:
                continue
            name, arguments, result = self.results[identifier]
            if result.get("isError") or name in {"read_tool_result", "prepare_record_list", "verify_result_set"}:
                continue
            key = self.cache_key(name, arguments)
            first = first_calls.setdefault(key, identifier)
            if first == identifier:
                continue
            stub = {"cached_result": True, "same_as_call_id": first, "call_id": identifier,
                    "archived": True, "isError": False, "preview_is_complete": False,
                    "read": "read_tool_result(call_id='" + identifier + "', offset=0)",
                    "scope": "Identyczny udany wynik jest już dostępny; nie jest nowym dowodem."}
            if "table_statistics" in result:
                stub["table_statistics"] = result["table_statistics"]
            content = json.dumps(stub, ensure_ascii=False)
            if len(content) < len(message["content"]):
                packed[index] = {**message, "content": content}
                changed.add(identifier)
                duplicates.add(identifier)
        current_size = encoded_size(packed, tools)
        if current_size <= maximum * 0.85:
            return packed, len(changed)
        candidates = []
        for index, message in enumerate(messages):
            if (message["role"] != "tool" or message["tool_call_id"] not in self.results
                    or message["tool_call_id"] in duplicates or message["tool_call_id"] == latest_read):
                continue
            name, _, result = self.results[message["tool_call_id"]]
            counts = result.get("table_statistics", {}).get("unique_entity_counts", {})
            listing = name == "execute_sparql" and any(count > 1 for count in counts.values())
            # Zachowuj przede wszystkim tabele rekordów i fragmenty świadomie
            # odczytane przez model. Wcześniej usuwaliśmy je wyłącznie z racji wieku.
            priority = (0 if result.get("isError") else
                        3 if name in {READ_TOOL.name, "prepare_record_list"} else 2 if listing else 1)
            candidates.append((priority, index))
        candidates.sort()
        # Twardy limit nadal obowiązuje: zbyt duża tabela także może wymagać
        # archiwizacji. Nie skracaj pytania, instrukcji ani argumentów narzędzi.
        for priority in sorted({priority for priority, _ in candidates}):
            for preview_limit in (1000, 100):
                for candidate_priority, index in candidates:
                    if candidate_priority != priority:
                        continue
                    message = messages[index]
                    identifier = message["tool_call_id"]
                    name, arguments, result = self.results[identifier]
                    raw = message["content"]
                    if len(raw) < preview_limit + 600:
                        continue
                    stub = {
                        "archived": True, "call_id": identifier, "tool": name,
                        "isError": bool(result.get("isError")), "original_chars": len(raw),
                        "preview": raw[:preview_limit], "preview_is_complete": False,
                        "read": "read_tool_result(call_id, offset=0); kolejne fragmenty przez next_offset",
                    }
                    if "table_statistics" in result:
                        stub["table_statistics"] = result["table_statistics"]
                    if name == "execute_sparql" and not result.get("isError"):
                        try:
                            headers, rows = memory_table(result)
                        except (ValueError, KeyError, TypeError, csv.Error):
                            pass
                        else:
                            # Bez uciętych komórek: krótki podgląd ma pełne wiersze
                            # i jawny schemat, a oryginał nadal obsługuje tabelę PDF/UI.
                            preview = []
                            for row in rows[:3]:
                                if len(json.dumps(preview + [row], ensure_ascii=False)) > preview_limit:
                                    break
                                preview.append(row)
                            stub.pop("preview")
                            stub["table_preview"] = {"columns": headers, "rows": preview, "total_rows": len(rows)}
                            stub["read"] = "read_tool_result(call_id, format='rows', offset=0); next_offset liczy wiersze"
                            stub["prepare"] = ("prepare_record_list korzysta z całej oryginalnej tabeli przez call_id. "
                                               "Nie wymaga odczytu wszystkich stron ani przepisywania QID. "
                                               "Wybierz ją tylko wtedy, gdy warunki kwerendy odpowiadają pytaniu.")
                    replacement = {**message, "content": json.dumps(stub, ensure_ascii=False)}
                    difference = len(json.dumps(replacement, ensure_ascii=False)) - len(
                        json.dumps(packed[index], ensure_ascii=False))
                    if difference >= 0:
                        continue
                    current_size += difference
                    packed[index] = replacement
                    changed.add(identifier)
                    if current_size <= maximum * 0.75:
                        return packed, len(changed)
            # Nie archiwizuj ważniejszych danych tylko po to, by osiągnąć
            # miękki cel 75%, jeśli już pozostaje bezpieczny zapas kontekstu.
            if current_size <= maximum * 0.85:
                return packed, len(changed)
        return packed, len(changed)
