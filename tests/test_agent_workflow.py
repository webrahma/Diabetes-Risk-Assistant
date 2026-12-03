import json
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage

from agent import config
from agent import workflow
from graph import graph_tool


def test_config_has_neo4j_settings():
    assert hasattr(config, "NEO4J_URI") and config.NEO4J_URI
    assert hasattr(config, "NEO4J_USER") and config.NEO4J_USER
    assert hasattr(config, "NEO4J_PASSWORD") and config.NEO4J_PASSWORD


def test_ml_tool_integration_real_model():
    raw = workflow.predict_diabetes_risk_tool.invoke(
        {
            "gender": "Female",
            "age": 54,
            "bmi": 31.2,
            "blood_glucose_level": 190,
            "HbA1c_level": 7.1,
            "hypertension": 1,
            "heart_disease": 0,
            "smoking_history": "former",
        }
    )
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["source"] != "mock_ml"
    assert data["prediction"] in ("Diabetes", "No Diabetes")
    assert data["risk_category"] in ("Low", "Moderate", "High")
    assert 0 < data["diabetes_probability_pct"] < 100


def test_ml_tool_invalid_input_returns_error():
    raw = workflow.predict_diabetes_risk_tool.invoke(
        {
            "gender": "Invalid",
            "age": 48,
            "bmi": 31,
            "blood_glucose_level": 145,
            "HbA1c_level": 6.8,
        }
    )
    data = json.loads(raw)
    assert data["status"] == "error"


def test_rag_tool_integration_real_chromadb():
    raw = workflow.search_diabetes_docs_tool.invoke(
        {"query": "How can I prevent type 2 diabetes?", "top_k": 2}
    )
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data.get("source") != "mock_rag"
    assert len(data["results"]) >= 1
    assert "citation" in data["results"][0]


def test_graph_tool_alias_and_query_type(monkeypatch):
    session = MagicMock()
    session.run.side_effect = [
        MagicMock(data=lambda: [{"name": "Increased Thirst", "label": "Symptom"}]),
        MagicMock(
            data=lambda: [
                {
                    "name": "Type 2 Diabetes",
                    "label": "Condition",
                    "relationship": "INDICATES",
                    "outgoing": True,
                    "source_name": "CDC",
                    "source_url": "https://www.cdc.gov/diabetes/about/about-type-2-diabetes.html",
                    "source_title": "Type 2 Diabetes | Diabetes | CDC",
                    "qualification": "hyperglycemia; not specific; not diagnostic",
                }
            ]
        ),
    ]
    driver = MagicMock()
    driver.session.return_value.__enter__.return_value = session
    monkeypatch.setattr(graph_tool, "_get_driver", lambda: driver)

    raw = workflow.query_diabetes_graph_tool.invoke(
        {"entity": "excessive thirst", "query_type": "related"}
    )
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["entity"] == "Increased Thirst"
    assert session.run.call_args_list[0].args[1] == {"name": "increased thirst"}


def test_graph_tool_invalid_query_type():
    raw = workflow.query_diabetes_graph_tool.invoke(
        {"entity": "Type 2 Diabetes", "query_type": "invalid_type"}
    )
    data = json.loads(raw)
    assert data["status"] == "error"


def test_route_after_llm_respects_max_iterations():
    msg_with_tool = AIMessage(
        content="",
        tool_calls=[{"name": "search_diabetes_docs", "args": {"query": "diabetes"}, "id": "1"}],
    )
    assert workflow.route_after_llm({"messages": [msg_with_tool], "iteration_count": 5}) == "finalize_max_iter"
    assert workflow.route_after_llm({"messages": [msg_with_tool], "iteration_count": 2}) == "tools"
    assert workflow.route_after_llm({"messages": [AIMessage(content="Done")], "iteration_count": 2}) == workflow.END
