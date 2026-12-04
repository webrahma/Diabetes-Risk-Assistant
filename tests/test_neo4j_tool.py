from unittest.mock import MagicMock

import pytest

from graph import graph_tool


def fake_driver(exists=None, rows=None, exc=None):
    """Driver whose session.run().data() returns `exists` first, then `rows`."""
    session = MagicMock()
    if exc:
        session.run.side_effect = exc
    else:
        session.run.side_effect = [
            MagicMock(data=lambda: exists if exists is not None else [{"name": "Obesity", "label": "RiskFactor"}]),
            MagicMock(data=lambda: rows or []),
        ]
    driver = MagicMock()
    driver.session.return_value.__enter__.return_value = session
    return driver, session


@pytest.fixture
def patch_driver(monkeypatch):
    def _patch(**kw):
        driver, session = fake_driver(**kw)
        monkeypatch.setattr(graph_tool, "_get_driver", lambda: driver)
        return session
    return _patch


def test_success(patch_driver):
    session = patch_driver(rows=[{"name": "Type 2 Diabetes", "label": "Condition"}])
    res = graph_tool.query_graph("  OBESITY ", "complications")
    assert res["status"] == "success"
    assert res["data"]["count"] == 1 and res["data"]["entity"] == "Obesity"
    # input is passed as a parameter, normalised, never interpolated
    assert session.run.call_args_list[1].args[1] == {"name": "obesity"}


def test_injection_is_only_a_parameter(patch_driver):
    session = patch_driver()
    evil = "x' }) DETACH DELETE n //"
    graph_tool.query_graph(evil)
    for call in session.run.call_args_list:
        assert "DELETE" not in call.args[0]
    assert session.run.call_args_list[0].args[1]["name"] == evil.lower()


def test_entity_not_found(patch_driver):
    patch_driver(exists=[])
    res = graph_tool.query_graph("Nonexistent")
    assert res["status"] == "error" and "not found" in res["error"]


def test_empty_results_is_success(patch_driver):
    patch_driver(rows=[])
    res = graph_tool.query_graph("Obesity", "symptoms")
    assert res["status"] == "success" and res["data"]["results"] == []


@pytest.mark.parametrize("entity", ["", "   ", None, 5, "a" * 101])
def test_invalid_entity(entity):
    assert graph_tool.query_graph(entity)["status"] == "error"


@pytest.mark.parametrize("qt", ["DROP", "", None, "risk_factors; MATCH (n) DELETE n"])
def test_invalid_query_type(qt):
    assert graph_tool.query_graph("Obesity", qt)["status"] == "error"


def test_connection_failure(patch_driver):
    patch_driver(exc=RuntimeError("connection refused"))
    res = graph_tool.query_graph("Obesity")
    assert res["status"] == "error" and "unavailable" in res["error"]


def test_driver_creation_failure(monkeypatch):
    def boom():
        raise ConnectionError("no route")
    monkeypatch.setattr(graph_tool, "_get_driver", boom)
    assert graph_tool.query_graph("Obesity")["status"] == "error"


def test_seed_is_consistent():
    import json
    from pathlib import Path
    d = json.loads((Path(__file__).parent.parent / "data" / "graph_seed.json").read_text(encoding="utf-8"))
    names = [n["name"] for n in d["nodes"]]
    assert len(names) == len(set(names))
    assert all(r["from"] in names and r["to"] in names for r in d["relationships"])


def test_screening_tests_query(patch_driver):
    session = patch_driver(rows=[{"name": "HbA1c Test", "label": "ScreeningTest", "diabetes_threshold": ">=6.5%"}])
    res = graph_tool.query_graph("Prediabetes", "screening_tests")
    assert res["status"] == "success" and res["data"]["results"][0]["name"] == "HbA1c Test"
    assert "ScreeningTest" in session.run.call_args_list[1].args[0]


def test_nine_query_types():
    assert len(graph_tool._QUERIES) == 9 and "screening_tests" in graph_tool._QUERIES


def test_agent_wrapper_shape(patch_driver):
    patch_driver(rows=[{"name": "Type 2 Diabetes", "label": "Condition", "relationship": "SCREENS_FOR", "outgoing": True}])
    res = graph_tool.query_diabetes_graph(entity="HbA1c Test")
    assert res["status"] == "ok" and res["relations"][0]["type"] == "SCREENS_FOR"


def test_agent_wrapper_error(patch_driver):
    patch_driver(exists=[])
    assert graph_tool.query_diabetes_graph("nope")["status"] == "error"


def _seed():
    import json
    from pathlib import Path
    return json.loads((Path(__file__).parent.parent / "data" / "graph_seed.json").read_text(encoding="utf-8"))


def test_every_record_has_source():
    d = _seed()
    for rec in d["nodes"]:
        assert rec["props"].get("source_url", "").startswith("https://"), rec["name"]
    for r in d["relationships"]:
        assert {"source_name", "source_url", "source_title"} <= set(r["props"]), r
    assert not {"Medication", "Complication"} & {n["label"] for n in d["nodes"]}


def test_every_query_returns_source_fields():
    for q in graph_tool._QUERIES.values():
        assert "source_url" in q


def test_agent_wrapper_includes_source(patch_driver):
    patch_driver(rows=[{"name": "X", "label": "Condition", "relationship": "SCREENS_FOR", "outgoing": True,
                        "source_url": "https://example.org"}])
    assert graph_tool.query_diabetes_graph("HbA1c Test")["relations"][0]["source_url"] == "https://example.org"


def test_symptom_and_prevention_wording():
    d = _seed()
    for r in d["relationships"]:
        q = r["props"].get("qualification", "")
        if r["type"] == "INDICATES" and r["to"] == "Type 2 Diabetes":
            assert "hyperglycemia" in q and "not specific" in q and "not diagnostic" in q
        if r["type"] == "MITIGATES":
            assert "prevented or delayed" in q and "not treating existing diabetes" in q


def test_agent_wrapper_includes_qualification(patch_driver):
    patch_driver(rows=[{"name": "Increased Thirst", "label": "Symptom", "relationship": "INDICATES",
                        "outgoing": False, "qualification": "not diagnostic"}])
    assert graph_tool.query_diabetes_graph("Type 2 Diabetes")["relations"][0]["qualification"] == "not diagnostic"


@pytest.mark.parametrize("failures,status", [(1, "success"), (2, "error")])
def test_dropped_connection_is_retried_once(monkeypatch, failures, status):
    from neo4j.exceptions import ServiceUnavailable

    made = []

    def get_driver():
        broken = len(made) < failures
        driver, _ = fake_driver(exc=ServiceUnavailable("defunct connection") if broken else None)
        made.append(driver)
        graph_tool._driver = driver
        return driver

    monkeypatch.setattr(graph_tool, "_driver", None)
    monkeypatch.setattr(graph_tool, "_get_driver", get_driver)
    assert graph_tool.query_graph("Obesity")["status"] == status
    assert len(made) == 2
    made[0].close.assert_called_once()
