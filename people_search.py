"""Ograniczona ścieżka wykazów osób: opisy, daty i tabela z danych źródłowych."""

import asyncio
import csv
import io
import json
import logging
import re
from types import SimpleNamespace
import unicodedata
from urllib.parse import urlsplit

from errors import ChatError
from listing_control import render_record_table
from result_sets import table


# Profil WikiHum potwierdzony narzędziami MCP 29.12.2026. Przy każdym użyciu
# sprawdzamy etykiety identyfikatorów; inny schemat kieruje do ogólnej obsługi.
PROFILE = {"P27": "jest to", "P11": "data urodzenia", "P12": "data śmierci",
           "P87": "floruit", "Q5": "człowiek"}
FAMILIES = {
    "artists": "malar paint rzeźb sculpt architekt architect złot goldsmith snycer woodcarv rytown engrav grafik graphic kompozy composer muzyk musici artyst artist sztukator stucco fresk fresco murator",
    "painters": "malar paint",
    "sculptors": "rzeźb sculpt snycer woodcarv sztukator stucco",
    "printers": "drukar print typograf typograph",
    "architects": "architekt architect murator",
    "musicians": "muzyk musici kompozy composer organist",
    "goldsmiths": "złot goldsmith",
}
PLAN_TOOL = SimpleNamespace(
    name="plan_people_listing", description="Wybierz wyszukiwanie opisowe osób albo ogólną obsługę.",
    inputSchema={"type": "object", "additionalProperties": False, "properties": {
        "use_fast_search": {"type": "boolean"},
        "family": {"type": "string", "enum": [*FAMILIES, "general"]},
        "place_terms": {"type": "array", "maxItems": 6, "items": {
            "type": "string", "minLength": 2, "maxLength": 60,
        }},
    }, "required": ["use_fast_search", "family", "place_terms"]},
)
SELECT_TOOL = SimpleNamespace(
    name="select_people", description="Oceń każdą osobę; potwierdź zawód i miejsce dosłownymi fragmentami opisu.",
    inputSchema={"type": "object", "additionalProperties": False, "properties": {
        "decisions": {"type": "array", "maxItems": 30, "items": {
            "type": "array", "minItems": 3, "maxItems": 3,
            "items": {"type": "string", "maxLength": 80},
            "description": "[QID, dosłowny cytat profesji, dosłowny cytat miejsca]; dwa puste cytaty oznaczają wykluczenie.",
        }},
    }, "required": ["decisions"]},
)


class FastSearchUnavailable(Exception):
    """Bezpieczny kod przyczyny przejścia do ogólnej obsługi."""


def folded(value):
    return "".join(char for char in unicodedata.normalize("NFD", value.casefold().replace("ł", "l"))
                   if not unicodedata.combining(char))


def roman(value):
    total, previous = 0, 0
    for char in reversed(value.upper()):
        current = {"I": 1, "V": 5, "X": 10}.get(char, 0)
        total += -current if current < previous else current
        previous = max(current, previous)
    return total


def question_period(question):
    text = question.replace("–", "-").replace("—", "-")
    if re.search(r"\b[IVX]{1,6}\s+(?:i|oraz|lub|and|or)\s+[IVX]{1,6}\b", text):
        return None  # Złożenie okresów wymaga ogólnej interpretacji.
    century = re.search(r"\b([IVX]{1,6})\s*(?:(?:-|do|to|through)\s*([IVX]{1,6}))?\s*(?:wieku|wiek|w\.)", text, re.I)
    if century:
        first, last = roman(century[1]), roman(century[2] or century[1])
        if 1 <= first <= last <= 21:
            return (first - 1) * 100 + 1, last * 100
    english = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s*(?:(?:-|to|through)\s*(\d{1,2})(?:st|nd|rd|th)?)?\s*centur", text, re.I)
    if english:
        first, last = int(english[1]), int(english[2] or english[1])
        if 1 <= first <= last <= 21:
            return (first - 1) * 100 + 1, last * 100
    years = re.search(r"\b(1\d{3}|20\d\d)\s*-\s*(1\d{3}|20\d\d)\b", text)
    if years and int(years[1]) <= int(years[2]):
        return int(years[1]), int(years[2])
    return None


def eligible_question(question):
    text = folded(question)
    if re.search(r"p\.?\s*n\.?\s*e\.?|\b(?:bc|bce)\b", text):
        return False
    if not question_period(question) or re.search(r"\b(?:wszyst|peln|kompletn|all\b|complete\b|entire\b|full\b)", text):
        return False
    if not re.search(r"\b(?:jakich|jacy|jakie|wymien|pokaz|podaj|which|list|show)\b", text):
        return False
    if re.search(r"\b(?:kim byl|who was|ile\b|ilu\b|how many|urodzon|zmarl)", text):
        return False
    profession = re.search(r"artyst|malar|rzezb|drukar|architekt|muzyk|kompozy|zlotnik|artist|painter|sculptor|printer|architect|musician|composer|goldsmith", text)
    if not profession:
        return False
    other_subject = re.search(
        r"miejscow|miast|wsi\b|wsie\b|powiat|parafi|instytuc|zrodl|publikac|drukarn|warsztat|bibliotek|obraz|dziel|utwor|budowl|settlement|town|village|institution|source|publication|artwork|painting|sculpture|printing house", text
    )
    if other_subject and other_subject.start() <= profession.start():
        return False
    return True


def literal_pattern(terms):
    escaped = [re.sub(r"([\\.^$|?*+(){}\[\]])", r"\\\1", term.casefold()) for term in terms]
    return json.dumps("|".join(escaped), ensure_ascii=False)


def build_query(plan, size, offset):
    date_parts, aggregates = [], []
    for name, prop in (("birth", "P11"), ("death", "P12"), ("floruit", "P87")):
        date_parts.append(f'''OPTIONAL {{
          ?item p:{prop} ?{name}Statement . ?{name}Statement a wikibase:BestRank ; psv:{prop} ?{name}Node .
          ?{name}Node wikibase:timeValue ?{name} ; wikibase:timePrecision ?{name}Precision .
          BIND(CONCAT(STR(?{name}), "@", STR(?{name}Precision)) AS ?{name}Fact)
        }}''')
        aggregates.append(f'(GROUP_CONCAT(DISTINCT ?{name}Fact; separator="|") AS ?{name}Facts)')
    return f'''SELECT ?item (COALESCE(?labelPl, ?labelEn, STR(?item)) AS ?itemLabel) ?description
      (LANG(?description) AS ?descriptionLanguage)
      {" ".join(aggregates)} WHERE {{
      ?item wdt:P27 wd:Q5 ; schema:description ?description .
      FILTER(LANG(?description) IN ("pl", "en"))
      FILTER(REGEX(LCASE(STR(?description)), {literal_pattern(plan["place_terms"])}))
      FILTER(REGEX(LCASE(STR(?description)), {literal_pattern(FAMILIES[plan["family"]].split())}))
      OPTIONAL {{ ?item rdfs:label ?labelPl . FILTER(LANG(?labelPl) = "pl") }}
      OPTIONAL {{ ?item rdfs:label ?labelEn . FILTER(LANG(?labelEn) = "en") }}
      {" ".join(date_parts)}
    }} GROUP BY ?item ?labelPl ?labelEn ?description
    ORDER BY STR(?item) LANG(?description) STR(?description) LIMIT {size} OFFSET {offset}'''


def source_range(value):
    match = re.fullmatch(r"([+-]?\d{4,})-\d\d-\d\dT[^@]+@(\d+)", value)
    if not match:
        return None
    year, precision = int(match[1]), int(match[2])
    if year < 1:
        return None
    if precision >= 9:
        return year, year
    if precision == 8:
        return year // 10 * 10, year // 10 * 10 + 9
    if precision == 7:
        first = (year - 1) // 100 * 100 + 1
        return first, first + 99
    return None


def prefix_ranges(description):
    prefix = re.match(r"^\s*\(([^)]{1,100})\)", description)
    if not prefix:
        return []
    text = prefix[1]
    years = [int(value) for value in re.findall(r"\b([12]\d{3})\b", text)]
    if years:
        return [(min(years), max(years))]
    centuries = [roman(value) for value in re.findall(r"\b([IVX]{1,6})\b", text)]
    centuries = [value for value in centuries if 1 <= value <= 21]
    if centuries:
        return [((min(centuries) - 1) * 100 + 1, max(centuries) * 100)]
    english = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s*century", text)
    if english and 1 <= int(english[1]) <= 21:
        return [((int(english[1]) - 1) * 100 + 1, int(english[1]) * 100)]
    return []


def within_period(person, period):
    start, end = period
    dates = {key: [interval for value in person[key] if (interval := source_range(value))]
             for key in ("birth", "death", "floruit")}
    # Wzmianka o XVI w. w opisie pracy XX-wiecznej osoby nie datuje jej życia.
    if dates["birth"] and min(interval[0] for interval in dates["birth"]) > end:
        return False
    if dates["death"] and max(interval[1] for interval in dates["death"]) < start:
        return False
    if dates["birth"] and dates["death"]:
        return min(interval[0] for interval in dates["birth"]) <= end and max(interval[1] for interval in dates["death"]) >= start
    ranges = [*dates["birth"], *dates["death"], *dates["floruit"]]
    ranges += [interval for desc in person["descriptions"] for interval in prefix_ranges(desc)]
    return any(first <= end and last >= start for first, last in ranges)


def candidates_from_rows(rows, headers, period):
    indexes = {name: headers.index(name) for name in (
        "item", "itemLabel", "description", "birthFacts", "deathFacts", "floruitFacts",
    )}
    people = {}
    for row in rows:
        match = re.fullmatch(r"(?:https?://[^\s]+/)?(Q[1-9][0-9]*)", row[indexes["item"]])
        if not match:
            raise FastSearchUnavailable("invalid_entity")
        identifier, label = match[1], row[indexes["itemLabel"]]
        if not label or re.fullmatch(r"Q[1-9][0-9]*", label) or label.startswith("http"):
            raise FastSearchUnavailable("missing_label")
        person = people.setdefault(identifier, {"id": identifier, "label": label,
            "descriptions": [], "description_languages": [], "birth": [], "death": [], "floruit": []})
        for key in ("birth", "death", "floruit"):
            for value in row[indexes[key + "Facts"]].split("|"):
                if value and value not in person[key]:
                    person[key].append(value)
        description = row[indexes["description"]]
        if description and description not in person["descriptions"]:
            person["descriptions"].append(description)
            person["description_languages"].append(
                row[headers.index("descriptionLanguage")] if "descriptionLanguage" in headers else None
            )
    return [person for person in people.values() if within_period(person, period)]


def validate_selection(decisions, candidates, plan):
    by_id = {person["id"]: person for person in candidates}
    identifiers = [decision["id"] for decision in decisions]
    if len(identifiers) != len(set(identifiers)) or set(identifiers) != by_id.keys():
        raise FastSearchUnavailable("selection_ids")
    seen, included = set(), set()
    for decision in decisions:
        identifier = decision["id"]
        if identifier in seen or identifier not in by_id:
            raise FastSearchUnavailable("selection_ids")
        seen.add(identifier)
        if decision["include"]:
            person = by_id[identifier]
            for name, terms in (("profession_quote", FAMILIES[plan["family"]].split()),
                                ("place_quote", plan["place_terms"])):
                quote = decision[name]
                if (not quote or not any(quote in desc for desc in person["descriptions"])
                        or not any(term.casefold() in quote.casefold() for term in terms)):
                    raise FastSearchUnavailable("unsupported_quote")
            included.add(identifier)
    if seen != by_id.keys():
        raise FastSearchUnavailable("missing_decisions")
    return included


async def checked_selection(model, question, plan, period, candidates, progress):
    decisions = await model.select_people(question, plan, period, candidates)
    by_id = {person["id"]: person for person in candidates}
    ids = [decision["id"] for decision in decisions]
    if len(ids) != len(set(ids)) or set(ids) != by_id.keys():
        raise FastSearchUnavailable("selection_ids")
    included, retry = set(), []
    for decision in decisions:
        person = by_id[decision["id"]]
        try:
            included.update(validate_selection([decision], [person], plan))
        except FastSearchUnavailable:
            retry.append(person)
    if retry:
        with progress.step("Sprawdzanie potwierdzeń z opisów osób"):
            corrected = await model.select_people(question, plan, period, retry)
        retry_ids = [decision["id"] for decision in corrected]
        if len(retry_ids) != len(set(retry_ids)) or set(retry_ids) != {person["id"] for person in retry}:
            raise FastSearchUnavailable("selection_ids")
        rejected = 0
        for decision in corrected:
            person = by_id[decision["id"]]
            try:
                included.update(validate_selection([decision], [person], plan))
            except FastSearchUnavailable:
                # Brak potwierdzenia nie może unieważniać pozostałych, sprawdzonych
                # osób. Nie publikujemy tego kandydata ani spekulacji o nim.
                rejected += 1
        if rejected:
            logging.getLogger(__name__).info("people_source_quotes rejected=%d", rejected)
    return included


def render_people(candidates, included, settings, language):
    selected = sorted((person for person in candidates if person["id"] in included),
                      key=lambda person: folded(person["label"]))
    if not selected:
        return ("W pobranych opisach i danych o czasie życia lub działalności nie znaleziono osób spełniających te warunki."
                if language == "pl" else "No people matching these conditions were found in the retrieved descriptions and lifetime or activity data."), []
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";")
    writer.writerow(["item", "itemLabel", "description"])
    for person in selected:
        descriptions = person["descriptions"]
        # Wybieramy dostępny oryginał w języku interfejsu, bez tłumaczenia.
        languages = person.get("description_languages", [])
        description = next((desc for desc, lang in zip(descriptions, languages) if lang == language), None)
        if description is None:
            description = (next((desc for desc in descriptions if re.search(
                r"[ąćęłńóśźż]|\bw\.|\bzm\.|\b(?:malarz|rzeźbiarz|drukarz)\b", desc
            )), descriptions[0]) if language == "pl" else descriptions[0])
        writer.writerow([person["id"], person["label"], description])
    result = {"content": [{"type": "text", "text": buffer.getvalue()}]}
    args = {"name_heading": "Osoba", "sources": [{"call_id": "people", "item_column": "item",
        "label_column": "itemLabel", "columns": [{"column": "description", "heading":
            "Opis w WikiHum" if language == "pl" else "WikiHum description"}]}]}
    rendered = render_record_table(args, {"people": result}, settings.wikihum_base_url, language=language)
    count = len(selected)
    noun = ("osobę" if count == 1 else "osoby"
            if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14) else "osób")
    introduction = (f"W WikiHum znaleziono **{count} {noun}**."
                    if language == "pl" else f"WikiHum records **{count} {'person' if count == 1 else 'people'}** matching the question's conditions.")
    sources = [{"id": person["id"], "url": settings.wikihum_base_url.rstrip("/") + "/wiki/Item:" + person["id"]}
               for person in selected]
    return introduction + "\n\n" + rendered, sources


async def try_people_search(model, mcp, tools, question, history, progress, settings, language):
    if (not settings.people_search_enabled or not eligible_question(question)
            or not hasattr(model, "plan_people_search") or not hasattr(model, "select_people")
            or urlsplit(settings.wikihum_base_url).hostname != "wikihum.lab.dariah.pl"):
        return None
    inventory = {tool.name: tool for tool in tools}
    if not {"execute_sparql", "get_wikibase_info"} <= inventory.keys():
        return None
    if "K" not in inventory["execute_sparql"].inputSchema.get("properties", {}):
        return None
    period = question_period(question)

    async def call(name, arguments):
        result = await mcp.call_tool(name, arguments)
        if result.get("isError"):
            raise FastSearchUnavailable("mcp_result_error")
        if len(json.dumps(result, ensure_ascii=False).encode()) > settings.tool_max_result_bytes:
            raise FastSearchUnavailable("result_size")
        return result

    try:
        async with asyncio.timeout(settings.people_search_timeout_seconds):
            with progress.step("Rozpoznawanie kryteriów wykazu osób"):
                plan = await model.plan_people_search(question, history, period)
            if not plan["use_fast_search"] or plan["family"] not in FAMILIES or not plan["place_terms"]:
                return None
            if any(not re.fullmatch(r"[^\x00-\x1f]{2,60}", term) for term in plan["place_terms"]):
                raise FastSearchUnavailable("invalid_place_terms")
            with progress.step("Sprawdzanie profilu danych o osobach"):
                context = await call("get_wikibase_info", {})
                if "wikihum" not in json.dumps(context, ensure_ascii=False).casefold():
                    raise FastSearchUnavailable("other_wikibase")
                query = ('SELECT ?entity ?label WHERE { VALUES ?entity { '
                         + " ".join("wd:" + identifier for identifier in PROFILE)
                         + ' } ?entity rdfs:label ?label . FILTER(LANG(?label) = "pl") }')
                headers, rows = table(await call("execute_sparql", {"sparql": query, "K": 10}))
                labels = {row[headers.index("entity")].rsplit("/", 1)[-1]: row[headers.index("label")] for row in rows}
                if any(folded(labels.get(identifier, "")) != folded(label) for identifier, label in PROFILE.items()):
                    raise FastSearchUnavailable("schema_mismatch")
            all_rows, headers, previous = [], [], None
            for page in range(settings.people_search_max_pages):
                with progress.step("Wyszukiwanie osób według opisów"):
                    query = build_query(plan, settings.people_search_page_size, page * settings.people_search_page_size)
                    result = await call("execute_sparql", {"sparql": query, "K": settings.people_search_page_size})
                    page_headers, rows = table(result)
                if headers and headers != page_headers:
                    raise FastSearchUnavailable("page_schema")
                headers = page_headers
                signature = json.dumps(rows)
                if rows and signature == previous:
                    raise FastSearchUnavailable("repeated_page")
                previous = signature
                all_rows.extend(rows)
                if len(rows) < settings.people_search_page_size:
                    break
            else:
                raise FastSearchUnavailable("page_limit")
            with progress.step("Sprawdzanie dat i łączenie rekordów"):
                candidates = candidates_from_rows(all_rows, headers, period)
            if not candidates or len(candidates) > settings.people_search_max_candidates:
                raise FastSearchUnavailable("candidate_count")
            included = set()
            for offset in range(0, len(candidates), 20):
                batch = candidates[offset:offset + 20]
                with progress.step("Ocena zgodności osób z pytaniem"):
                    included.update(await checked_selection(model, question, plan, period, batch, progress))
            with progress.step("Przygotowywanie tabeli osób"):
                answer, sources = render_people(candidates, included, settings, language)
            if sum(len(item["content"]) for item in history) + len(question) + len(answer) > settings.chat_max_context_chars:
                raise FastSearchUnavailable("answer_size")
            logging.getLogger(__name__).info("people_fast_search result=ok candidates=%d selected=%d pages=%d",
                                           len(candidates), len(included), page + 1)
            return answer, sources, False, None, False
    except (FastSearchUnavailable, ChatError, TimeoutError, ValueError, KeyError, TypeError, csv.Error) as error:
        reason = str(error) if isinstance(error, FastSearchUnavailable) else type(error).__name__
        logging.getLogger(__name__).info("people_fast_search result=fallback reason=%s", reason)
        return None
