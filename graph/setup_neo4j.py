"""Create constraints and load data/graph_seed.json into Neo4j (idempotent)."""
import json
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("setup_neo4j")

SEED = ROOT / "data" / "graph_seed.json"
# Labels/types are interpolated into Cypher, so they must be plain identifiers.
IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def prune_unsourced(session) -> None:
    """Remove records without source_url (the old unsourced seed data)."""
    session.run("MATCH ()-[r]->() WHERE r.source_url IS NULL DELETE r")
    session.run("MATCH (n) WHERE n.source_url IS NULL DETACH DELETE n")
    log.info("Pruned relationships and nodes without source_url")


def load_graph(session, data: dict) -> None:
    labels = sorted({n["label"] for n in data["nodes"]})
    for label in labels:
        assert IDENT.match(label), f"bad label {label!r}"
        session.run(
            f"CREATE CONSTRAINT {label.lower()}_name IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.name IS UNIQUE"
        )
    for n in data["nodes"]:
        session.run(
            f"MERGE (n:{n['label']} {{name: $name}}) SET n = $props, n.name = $name",
            name=n["name"], props=n.get("props", {}),
        )
    # Names are unique across labels in the seed, so matching on name alone is safe.
    for r in data["relationships"]:
        assert IDENT.match(r["type"]), f"bad relationship type {r['type']!r}"
        session.run(
            f"MATCH (a {{name: $a}}), (b {{name: $b}}) "
            f"MERGE (a)-[r:{r['type']}]->(b) SET r = $props",
            a=r["from"], b=r["to"], props=r.get("props", {}),
        )
    log.info("Loaded %d nodes, %d relationships", len(data["nodes"]), len(data["relationships"]))


def main() -> int:
    from neo4j import GraphDatabase
    from neo4j.exceptions import AuthError, ServiceUnavailable

    data = json.loads(SEED.read_text(encoding="utf-8"))
    log.info("Connecting to %s", config.NEO4J_URI)
    try:
        # neo4j+s:// (AuraDB) and bolt:// (Docker) are both handled by the URI scheme.
        with GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)) as driver:
            driver.verify_connectivity()
            with driver.session() as session:
                load_graph(session, data)
                if "--prune" in sys.argv:
                    prune_unsourced(session)
    except AuthError:
        log.error("Authentication failed: check NEO4J_USER / NEO4J_PASSWORD")
        return 1
    except ServiceUnavailable as exc:
        log.error("Cannot reach Neo4j at %s (is it running?): %s", config.NEO4J_URI, exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
