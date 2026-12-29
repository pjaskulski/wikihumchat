"""Uzgadnianie LIMIT kwerendy z niezależnym limitem K serwera MCP."""

import re


def with_sparql_limit(arguments, schema=None):
    if "K" in arguments or schema is not None and "K" not in schema.get("properties", {}):
        return arguments
    query = arguments.get("sparql")
    if not isinstance(query, str):
        return arguments
    # Maskujemy komentarze, literały i IRI; LIMIT w ich treści nie jest klauzulą.
    token = r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|<[^<>\n]*>|\#[^\n]*'
    masked = re.sub(token, lambda match: " " * len(match[0]), query)
    depth, top = 0, []
    for char in masked:
        if char == "{":
            depth += 1
            top.append(" ")
        elif char == "}":
            depth = max(0, depth - 1)
            top.append(" ")
        else:
            top.append(char if depth == 0 else " ")
    match = re.search(r"\bLIMIT\s+([0-9]+)\b", "".join(top), re.I)
    return {**arguments, "K": int(match[1])} if match else arguments
