"""Deterministyczne wyszukiwanie osób po jawnie podanym imieniu i nazwisku."""

import asyncio
import csv
import json
import logging
import re
from urllib.parse import urlsplit

from errors import ChatError
from people_search import FastSearchUnavailable, folded, render_people
from result_sets import table


def requested_name(question):
    """Rozpoznaj wyłącznie samodzielne polecenie wyszukania osób po nazwie."""
    text = " ".join(question.split())
    # Prośba o linki dotyczy prezentacji wyniku, nie warunków wyszukiwania.
    # Usuwamy tylko pełną, zamkniętą klauzulę na końcu; nie dowolne zdania.
    text = re.sub(
        r"(?:[.!?,;]\s*|\s+)(?:"
        r"(?:podaj|dołącz|dodaj|pokaż)\s+(?:odnośniki|linki)\s+do\s+rekordów"
        r"|(?:z|wraz z)\s+(?:odnośnikami|linkami)\s+do\s+rekordów"
        r"|(?:provide|include|show|add)\s+(?:the\s+)?(?:record links|links to (?:the )?records)"
        r")\s*[.!?]*$", "", text, flags=re.I,
    )
    polish_source = r"(?:w\s+(?:bazie\s+)?WikiHum\s+)?"
    english_source = r"(?:in\s+WikiHum\s+)?"
    patterns = (
        r"(?:znajdź|wyszukaj|pokaż|wymień|podaj)\s+" + polish_source + r"(?:wszystkie\s+)?osoby\s+"
        r"(?:o imieniu i nazwisku|nazywające się|noszące imię i nazwisko)",
        r"(?:jakie osoby|jakich ludzi)\s+(?:nazywają się|znasz o imieniu i nazwisku)",
        r"(?:find|search for|show|list)\s+" + english_source + r"(?:all\s+)?(?:people|persons)\s+"
        r"(?:named|called|with the name)",
    )
    prefix = re.match(r"(?:" + "|".join(patterns) + r")\s+", text, re.I)
    if not prefix:
        return None
    name = text[prefix.end():].rstrip(".?!").strip()
    name = re.sub(r"\s+(?:w\s+(?:bazie\s+)?|in\s+)WikiHum$", "", name, flags=re.I)
    if len(name) >= 2 and (name[0], name[-1]) in {('"', '"'), ('„', '”'), ("'", "'")}:
        name = name[1:-1].strip()
    parts = name.split()
    # Wielka litera i pełne dopasowanie chronią przed zignorowaniem dalszych
    # warunków pytania (np. zawodu, okresu lub miejsca). Pozostałe pytania
    # obsługuje dotychczasowa ścieżka modelu.
    if not 2 <= len(parts) <= 4 or len(name) > 100:
        return None
    for part in parts:
        fragments = re.split("[-’']", part)
        if any(not fragment.isalpha() for fragment in fragments):
            return None
        if not part[0].isupper() or not any(char.islower() for char in part):
            return None
    return " ".join(parts)


def name_pattern(name):
    parts = name.casefold().split()
    sequences = [parts]
    # Etykiety biograficzne bywają zapisane jako „Kostka Jan”.
    if len(parts) == 2:
        sequences.append(parts[::-1])
    expressions = [r"\s+".join(re.escape(part) for part in sequence) for sequence in sequences]
    return r"(^|[^\p{L}\p{N}_])(?:" + "|".join(expressions) + r")($|[^\p{L}\p{N}_])"


def build_name_query(name, size, offset):
    pattern = json.dumps(name_pattern(name), ensure_ascii=False)
    # Podzapytanie stronicuje osoby, a nie warianty językowe ich etykiet.
    return f'''SELECT ?item (COALESCE(?labelPl, ?labelEn, ?labelMul) AS ?itemLabel)
      (COALESCE(?descriptionPl, ?descriptionEn, "") AS ?descriptionPlFirst)
      (COALESCE(?descriptionEn, ?descriptionPl, "") AS ?descriptionEnFirst) WHERE {{
      {{ SELECT DISTINCT ?item WHERE {{
          ?item wdt:P27 wd:Q5 ; rdfs:label ?matchedLabel .
          FILTER(LANG(?matchedLabel) IN ("pl", "en", "mul"))
          FILTER(REGEX(LCASE(STR(?matchedLabel)), {pattern}))
        }} ORDER BY STR(?item) LIMIT {size} OFFSET {offset}
      }}
      OPTIONAL {{ ?item rdfs:label ?labelPl . FILTER(LANG(?labelPl) = "pl") }}
      OPTIONAL {{ ?item rdfs:label ?labelEn . FILTER(LANG(?labelEn) = "en") }}
      OPTIONAL {{ ?item rdfs:label ?labelMul . FILTER(LANG(?labelMul) = "mul") }}
      OPTIONAL {{ ?item schema:description ?descriptionPl . FILTER(LANG(?descriptionPl) = "pl") }}
      OPTIONAL {{ ?item schema:description ?descriptionEn . FILTER(LANG(?descriptionEn) = "en") }}
    }} ORDER BY STR(?item) LIMIT {size}'''


async def try_person_name_search(mcp, tools, question, history, progress, settings, language):
    name = requested_name(question)
    if (not settings.people_search_enabled or name is None
            or urlsplit(settings.wikihum_base_url).hostname != "wikihum.lab.dariah.pl"):
        return None
    inventory = {tool.name: tool for tool in tools}
    if not {"execute_sparql", "get_wikibase_info"} <= inventory.keys():
        return None
    if "K" not in inventory["execute_sparql"].inputSchema.get("properties", {}):
        return None

    async def call(tool, arguments):
        result = await mcp.call_tool(tool, arguments)
        if result.get("isError"):
            raise FastSearchUnavailable("mcp_result_error")
        if len(json.dumps(result, ensure_ascii=False).encode()) > settings.tool_max_result_bytes:
            raise FastSearchUnavailable("result_size")
        return result

    try:
        async with asyncio.timeout(settings.people_search_timeout_seconds):
            with progress.step("Sprawdzanie profilu danych o osobach"):
                context = await call("get_wikibase_info", {})
                if "wikihum" not in json.dumps(context, ensure_ascii=False).casefold():
                    raise FastSearchUnavailable("other_wikibase")
                query = ('SELECT ?entity ?label WHERE { VALUES ?entity { wd:P27 wd:Q5 } '
                         '?entity rdfs:label ?label . FILTER(LANG(?label) = "pl") }')
                headers, rows = table(await call("execute_sparql", {"sparql": query, "K": 10}))
                labels = {row[headers.index("entity")].rsplit("/", 1)[-1]: row[headers.index("label")]
                          for row in rows}
                if any(folded(labels.get(key, "")) != folded(value)
                       for key, value in {"P27": "jest to", "Q5": "człowiek"}.items()):
                    raise FastSearchUnavailable("schema_mismatch")
            people, previous_ids = {}, set()
            size = settings.people_search_page_size
            for page in range(settings.people_search_max_pages):
                with progress.step("Wyszukiwanie osób po imieniu i nazwisku"):
                    result = await call("execute_sparql", {
                        "sparql": build_name_query(name, size, page * size), "K": size,
                    })
                    headers, rows = table(result)
                required = ("item", "itemLabel", "descriptionPlFirst", "descriptionEnFirst")
                columns = [headers.index(column) for column in required]
                page_ids = set()
                for row in rows:
                    identifier, label, pl, en = (row[column] for column in columns)
                    identifier = identifier.rsplit("/", 1)[-1]
                    if not re.fullmatch(r"Q[1-9][0-9]*", identifier) or not label.strip():
                        raise FastSearchUnavailable("invalid_person")
                    if identifier in page_ids or identifier in previous_ids:
                        raise FastSearchUnavailable("repeated_person")
                    page_ids.add(identifier)
                    people[identifier] = {"id": identifier, "label": label,
                        "descriptions": [pl or "—", en or "—"], "description_languages": ["pl", "en"]}
                previous_ids.update(page_ids)
                if len(rows) < size:
                    break
            else:
                raise FastSearchUnavailable("page_limit")
            with progress.step("Przygotowywanie tabeli osób"):
                if people:
                    answer, sources = render_people(list(people.values()), set(people), settings, language)
                else:
                    answer = ("Nie znaleziono osób o podanym imieniu i nazwisku w etykietach WikiHum."
                              if language == "pl" else "No people with this name were found in WikiHum labels.")
                    sources = []
            if sum(len(item["content"]) for item in history) + len(question) + len(answer) > settings.chat_max_context_chars:
                raise FastSearchUnavailable("answer_size")
            logging.getLogger(__name__).info("person_name_search result=ok selected=%d pages=%d", len(people), page + 1)
            return answer, sources, False, None, False
    except (FastSearchUnavailable, ChatError, TimeoutError, ValueError, KeyError, TypeError, csv.Error) as error:
        reason = str(error) if isinstance(error, FastSearchUnavailable) else type(error).__name__
        logging.getLogger(__name__).info("person_name_search result=fallback reason=%s", reason)
        return None
