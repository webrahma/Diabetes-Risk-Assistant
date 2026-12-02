"""Neo4j knowledge-graph tool: safe, parameterized traversal queries.

Return format: {"status": "success", "data": {...}} or {"status": "error", "error": "..."}.
"""
import logging

from agent import config

logger = logging.getLogger(__name__)

# Cypher cannot parameterize labels/rel types, so every query is a fixed string
# chosen from this whitelist; user input only ever travels as $name.
_MATCH = "MATCH (e) WHERE toLower(e.name) = $name "
_QUERIES = {
    "risk_factors": _MATCH + "MATCH (n)-[r:INCREASES_RISK_OF]->(e) "
        "RETURN n.name AS name, labels(n)[0] AS label, r.strength AS strength",
    "complications": _MATCH + "MATCH (e)-[:CAUSES|INCREASES_RISK_OF]->(n:Complication) "
        "RETURN n.name AS name, labels(n)[0] AS label, n.description AS description",
    "symptoms": _MATCH + "MATCH (n:Symptom)-[:INDICATES]->(e) "
        "RETURN n.name AS name, labels(n)[0] AS label, n.description AS description",
    "medications": _MATCH + "MATCH (n:Medication)-[r:MANAGES|MITIGATES]->(e) "
        "RETURN n.name AS name, labels(n)[0] AS label, n.drug_class AS drug_class, r.line AS line",
    "lifestyle": _MATCH + "MATCH (n:LifestyleIntervention)-[:MITIGATES]->(e) "
        "RETURN n.name AS name, labels(n)[0] AS label, n.description AS description",
    "biomarkers": _MATCH + "MATCH (n:Biomarker)-[r:DIAGNOSES|INDICATES|DETECTS]->(e) "
        "RETURN n.name AS name, labels(n)[0] AS label, n.unit AS unit, r.threshold AS threshold",
    "screening_tests": _MATCH + "MATCH (n:ScreeningTest)-[:SCREENS_FOR|MEASURES]->(e) "
        "RETURN DISTINCT n.name AS name, labels(n)[0] AS label, n.normal_range AS normal_range, "
        "n.prediabetes_range AS prediabetes_range, n.diabetes_threshold AS diabetes_threshold, "
        "n.fasting_required AS fasting_required",
    "related": _MATCH + "MATCH (e)-[r]-(n) "
        "RETURN n.name AS name, labels(n)[0] AS label, type(r) AS relationship, "
        "startNode(r) = e AS outgoing",
    # Two-hop paths, e.g. Physical Inactivity -> Obesity -> Type 2 Diabetes.
    "multi_hop": _MATCH + "MATCH p = (e)-[*1..2]-(n) WHERE n <> e "
        "RETURN n.name AS name, labels(n)[0] AS label, "
        "[x IN nodes(p) | x.name] AS path, [r IN relationships(p) | type(r)] AS relationships "
        "LIMIT 25",
}
_EXISTS = "MATCH (e) WHERE toLower(e.name) = $name RETURN e.name AS name, labels(e)[0] AS label LIMIT 1"
MAX_ENTITY_LEN = 100

_driver = None


def _get_driver():
    global _driver
    if _driver is None:
        from neo4j import GraphDatabase  # lazy: keeps module importable without the driver

        _driver = GraphDatabase.driver(
            config.NEO4J_URI,
            auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
            connection_timeout=5,
        )
    return _driver


def _error(msg: str) -> dict:
    return {"status": "error", "error": msg}


def query_graph(entity: str, query_type: str = "related") -> dict:
    """Look up `entity` (e.g. "Type 2 Diabetes", "Obesity") in the graph.

    query_type: one of risk_factors, complications, symptoms, medications,
    lifestyle, biomarkers, screening_tests, related, multi_hop.
    """
    if not isinstance(entity, str) or not entity.strip():
        return _error("entity must be a non-empty string")
    entity = " ".join(entity.split())
    if len(entity) > MAX_ENTITY_LEN:
        return _error(f"entity must be at most {MAX_ENTITY_LEN} characters")
    query_type = query_type.strip().lower() if isinstance(query_type, str) else ""
    if query_type not in _QUERIES:
        return _error(f"query_type must be one of: {', '.join(_QUERIES)}")

    params = {"name": entity.lower()}
    try:
        with _get_driver().session() as session:
            found = session.run(_EXISTS, params).data()
            if not found:
                return _error(f"Entity '{entity}' not found in the knowledge graph")
            rows = session.run(_QUERIES[query_type], params).data()
    except Exception as exc:  # driver/network/auth errors all surface the same way
        logger.error("Neo4j query failed: %s", exc)
        return _error(f"Knowledge graph unavailable: {exc}")

    return {
        "status": "success",
        "data": {
            "entity": found[0]["name"],
            "entity_type": found[0]["label"],
            "query_type": query_type,
            "results": rows,
            "count": len(rows),
        },
    }


def query_diabetes_graph(entity: str) -> dict:
    """Entry point used by agent/workflow.py: all direct relations of `entity`."""
    res = query_graph(entity, "related")
    if res["status"] != "success":
        return res
    d = res["data"]
    relations = [
        {"type": r["relationship"], "target": r["name"], "target_type": r["label"],
         "direction": "outgoing" if r["outgoing"] else "incoming"}
        for r in d["results"]
    ]
    return {"status": "ok", "source": "neo4j", "entity": d["entity"],
            "entity_type": d["entity_type"], "relations": relations}
