from sparql_limits import with_sparql_limit


SCHEMA = {"properties": {"sparql": {}, "K": {}}}


def test_outer_limit_is_sent_as_k_and_explicit_k_keeps_precedence():
    original = {"sparql": "SELECT ?x WHERE { ?x ?p ?o } LIMIT 250 OFFSET 500"}
    assert with_sparql_limit(original, SCHEMA) == {**original, "K": 250}
    assert "K" not in original
    assert with_sparql_limit({**original, "K": 20}, SCHEMA)["K"] == 20


def test_nested_limits_comments_iris_and_literals_do_not_override_outer_limit():
    query = '''PREFIX x: <https://example.org/LIMIT/1>
    SELECT ?x WHERE { {SELECT ?x WHERE {?x ?p ?o} LIMIT 2}
      BIND("LIMIT 3" AS ?s) # LIMIT 4
    } LIMIT 50 # LIMIT 6
    '''
    assert with_sparql_limit({"sparql": query}, SCHEMA)["K"] == 50
    assert "K" not in with_sparql_limit({"sparql": 'SELECT ?x WHERE { BIND("LIMIT 10" AS ?x) }'}, SCHEMA)


def test_server_without_k_and_query_without_outer_limit_are_unchanged():
    query = {"sparql": "SELECT ?x WHERE {{SELECT ?x WHERE {?x ?p ?o} LIMIT 3}}"}
    assert with_sparql_limit(query, SCHEMA) is query
    query = {"sparql": "SELECT ?x WHERE {?x ?p ?o} LIMIT 5"}
    assert with_sparql_limit(query, {"properties": {"sparql": {}}}) is query
