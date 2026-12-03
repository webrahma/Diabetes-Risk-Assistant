# DiabetesCare AI — Architecture Diagram

## LangGraph Workflow & Tool Connections

```mermaid
flowchart TD
    U["User Query (Web UI / FastAPI /chat)"] --> API["FastAPI Server (agent/main.py)"]
    API -->|"thread_id (session_id) + HumanMessage"| START((START))
    START --> LLM["llm_node (ChatOllama + bind_tools)"]

    LLM -->|"route_after_llm"| DEC{"Tool calls requested?"}
    DEC -->|"No tool calls"| END((END))
    DEC -->|"Yes & iter < MAX_ITERATIONS (5)"| TOOLS["tool_node (Execute tool & log iteration)"]
    DEC -->|"Yes & iter >= MAX_ITERATIONS (5)"| MAX["finalize_max_iter_node (No-tools summary)"]

    TOOLS --> ML["predict_diabetes_risk (ml/ml_tool.py - scikit-learn)"]
    TOOLS --> RAG["search_diabetes_docs (rag/rag_tool.py - ChromaDB)"]
    TOOLS --> GRAPH["query_diabetes_graph (graph/graph_tool.py - Neo4j)"]

    ML -->|"JSON result"| TOOLS
    RAG -->|"JSON passages & citations"| TOOLS
    GRAPH -->|"JSON relations & sources"| TOOLS

    TOOLS -->|"route_after_tools"| LIM{"iter >= MAX_ITERATIONS (5)?"}
    LIM -->|"No"| LLM
    LIM -->|"Yes"| MAX

    MAX --> END
    END -->|"Final grounded reply + iteration_logs"| API
    API -->|"Append log"| LOGS["logs/agent_test_logs.json"]
```

## Component Overview

| Layer | File | Responsibility |
| --- | --- | --- |
| **Frontend UI** | `frontend/templates/index.html`, `frontend/static/app.js` | Bilingual (EN/AR) chat interface, session tracking, suggestion chips, and collapsible Agent Trace viewer |
| **API Backend** | `agent/main.py` | FastAPI server (`/`, `/health`, `/chat`) and persistent JSON test logging |
| **Agent Orchestrator** | `agent/workflow.py` | LangGraph `StateGraph` with `MemorySaver` checkpointer, 5-iteration guard, structured JSON tool wrappers |
| **ML Classification Tool** | `ml/train.py`, `ml/ml_tool.py` | Calibrated `HistGradientBoostingClassifier` predicting diabetes probability & risk category (`Low`/`Moderate`/`High`) |
| **Vector RAG Tool** | `rag/ingest.py`, `rag/rag_tool.py` | ChromaDB semantic search (`all-MiniLM-L6-v2` via ONNX) over WHO & CDC diabetes PDFs |
| **Graph Knowledge Tool** | `graph/setup_neo4j.py`, `graph/graph_tool.py` | Parameterized Neo4j Cypher queries over CDC/NIDDK conditions, symptoms, risk factors, biomarkers, and screening tests |
