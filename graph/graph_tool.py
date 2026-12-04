"""Neo4j knowledge-graph tool: safe, parameterized traversal queries.

Return format: {"status": "success", "data": {...}} or {"status": "error", "error": "..."}.
"""
import logging

from agent import config

logger = logging.getLogger(__name__)

# Cypher cannot parameterize labels/rel types, so every query is a fixed string
# chosen from this whitelist; user input only ever travels as $name.
_MATCH = "MATCH (e) WHERE toLower(e.name) = $name "
# Source attribution of the relationship, appended to every result row.
_SRC = ", r.source_name AS source_name, r.source_url AS source_url, r.source_title AS source_title"
_QUERIES = {
    "risk_factors": _MATCH + "MATCH (n)-[r:INCREASES_RISK_OF]->(e) "
        "RETURN n.name AS name, labels(n)[0] AS label, r.strength AS strength, r.qualification AS qualification" + _SRC,
    "complications": _MATCH + "MATCH (e)-[r:CAUSES|INCREASES_RISK_OF]->(n:Complication) "
        "RETURN n.name AS name, labels(n)[0] AS label, n.description AS description" + _SRC,
    "symptoms": _MATCH + "MATCH (n:Symptom)-[r:INDICATES]->(e) "
        "RETURN n.name AS name, labels(n)[0] AS label, n.description AS description, r.qualification AS qualification" + _SRC,
    "medications": _MATCH + "MATCH (n:Medication)-[r:MANAGES|MITIGATES]->(e) "
        "RETURN n.name AS name, labels(n)[0] AS label, n.drug_class AS drug_class, r.line AS line" + _SRC,
    "lifestyle": _MATCH + "MATCH (n:LifestyleIntervention)-[r:MITIGATES]->(e) "
        "RETURN n.name AS name, labels(n)[0] AS label, n.description AS description, r.qualification AS qualification" + _SRC,
    "biomarkers": _MATCH + "MATCH (n:Biomarker)-[r:DIAGNOSES|INDICATES|DETECTS]->(e) "
        "RETURN n.name AS name, labels(n)[0] AS label, n.unit AS unit, r.threshold AS threshold, "
        "r.confirmation AS confirmation" + _SRC,
    "screening_tests": _MATCH + "MATCH (n:ScreeningTest)-[r:SCREENS_FOR|MEASURES]->(e) "
        "RETURN n.name AS name, labels(n)[0] AS label, n.normal_range AS normal_range, "
        "n.prediabetes_range AS prediabetes_range, n.diabetes_threshold AS diabetes_threshold, "
        "n.fasting_required AS fasting_required, r.role AS role" + _SRC,
    "related": _MATCH + "MATCH (e)-[r]-(n) "
        "RETURN n.name AS name, labels(n)[0] AS label, type(r) AS relationship, "
        "startNode(r) = e AS outgoing, r.qualification AS qualification" + _SRC,
    # Two-hop paths, e.g. Overweight or Obesity -> Prediabetes -> Type 2 Diabetes.
    "multi_hop": _MATCH + "MATCH p = (e)-[*1..2]-(n) WHERE n <> e "
        "RETURN n.name AS name, labels(n)[0] AS label, "
        "[x IN nodes(p) | x.name] AS path, [r IN relationships(p) | type(r)] AS relationships, "
        "[r IN relationships(p) | r.source_url] AS source_urls "
        "LIMIT 25",
}
_EXISTS = (
    "MATCH (e) WHERE toLower(e.name) = $name OR toLower(e.name) CONTAINS $name "
    "RETURN e.name AS name, labels(e)[0] AS label "
    "ORDER BY (toLower(e.name) = $name) DESC, size(e.name) ASC LIMIT 1"
)
MAX_ENTITY_LEN = 100

_ENTITY_ALIASES = {
    "diabetes": "Type 2 Diabetes",
    "excessive thirst": "Increased Thirst",
    "thirst": "Increased Thirst",
    "frequent urination": "Increased Urination",
    "urination": "Increased Urination",
    "weight loss": "Unexplained Weight Loss",
    "obesity": "Overweight or Obesity",
    "overweight": "Overweight or Obesity",
    "hba1c": "HbA1c Test",
    "a1c": "HbA1c Test",
    "fasting glucose": "Fasting Plasma Glucose Test",
    "fasting blood sugar": "Fasting Plasma Glucose Test",
    "ogtt": "Oral Glucose Tolerance Test (OGTT)",
    "diet": "Healthy Diet",
    "exercise": "Regular Physical Activity",
    "physical activity": "Regular Physical Activity",
}

_driver = None


def _get_driver():
    global _driver
    if _driver is None:
        from neo4j import GraphDatabase  # lazy: keeps module importable without the driver

        _driver = GraphDatabase.driver(
            config.NEO4J_URI,
            auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
            connection_timeout=5,
            # AuraDB drops idle connections: retire them early and ping idle ones before reuse.
            max_connection_lifetime=200,
            liveness_check_timeout=30,
        )
    return _driver


def _reset_driver() -> None:
    global _driver
    old, _driver = _driver, None
    if old is not None:
        try:
            old.close()
        except Exception as exc:  # a dead driver may fail to close; it is discarded anyway
            logger.warning("Closing stale Neo4j driver failed: %s", exc)


def _fetch(query_type: str, name: str):
    """Return (matched entity rows, result rows); both queries are read-only."""
    with _get_driver().session() as session:
        found = session.run(_EXISTS, {"name": name}).data()
        if not found:
            return found, []
        return found, session.run(_QUERIES[query_type], {"name": found[0]["name"].lower()}).data()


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

    try:
        from neo4j.exceptions import DriverError, Neo4jError

        try:
            found, rows = _fetch(query_type, entity.lower())
        except (Neo4jError, DriverError) as exc:  # DriverError covers ServiceUnavailable and SessionExpired
            logger.warning("Neo4j query failed, reconnecting once: %s", exc)
            _reset_driver()
            found, rows = _fetch(query_type, entity.lower())
        if not found:
            return _error(f"Entity '{entity}' not found in the knowledge graph")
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


def query_diabetes_graph(entity: str, query_type: str = "related") -> dict:
    """Entry point used by agent/workflow.py: query relations of `entity`."""
    normalized = entity.strip().lower() if isinstance(entity, str) else ""
    lookup_entity = _ENTITY_ALIASES.get(normalized, entity)
    res = query_graph(lookup_entity, query_type)
    if res["status"] != "success":
        return res
    d = res["data"]
    if d["query_type"] != "related":
        return {
            "status": "ok",
            "source": "neo4j",
            "entity": d["entity"],
            "entity_type": d["entity_type"],
            "query_type": d["query_type"],
            "results": d["results"],
        }
    relations = [
        {"type": r["relationship"], "target": r["name"], "target_type": r["label"],
         "direction": "outgoing" if r["outgoing"] else "incoming",
          "source_name": r.get("source_name"), "source_url": r.get("source_url"),
          "source_title": r.get("source_title"), "qualification": r.get("qualification")}
        for r in d["results"]
    ]
    return {"status": "ok", "source": "neo4j", "entity": d["entity"],
            "entity_type": d["entity_type"], "relations": relations}
