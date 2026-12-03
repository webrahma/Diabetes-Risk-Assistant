# DiabetesCare AI — Diabetes Risk Assessment Assistant

An Agentic AI application built with **LangGraph**, **Ollama (`qwen2.5:3b`)**, **FastAPI**, **scikit-learn**, **ChromaDB**, and **Neo4j** for educational diabetes risk estimation, symptom/screening exploration, and prevention guidance.

> **Disclaimer:** This assistant provides educational risk assessment and general guidance only. It is not a medical diagnosis or treatment tool.

---

## Project Architecture

See the full workflow and tool integration diagram in [docs/architecture.md](docs/architecture.md).

1. **ML Classification Tool (`ml/`)** — Trained with `ml/train.py` on `ml/diabetes.csv` (calibrated `HistGradientBoostingClassifier`, ROC-AUC `0.9776`). Predicts diabetes probability and risk category (`Low`, `Moderate`, `High`) from `gender`, `age`, `bmi`, `blood_glucose_level`, `HbA1c_level`, `hypertension`, `heart_disease`, and `smoking_history`.
2. **Vector Database Tool (`rag/`)** — ChromaDB (`diabetes_docs` collection) indexed from WHO and CDC PDFs in `rag/docs/` using `all-MiniLM-L6-v2` embeddings.
3. **Graph Database Tool (`graph/`)** — Neo4j knowledge graph seeded from `data/graph_seed.json` storing sourced relationships between conditions, symptoms, risk factors, biomarkers, lifestyle interventions, and screening tests.
4. **LangGraph Agent (`agent/workflow.py`)** — Controls tool selection and reasoning in a bounded loop (`MAX_ITERATIONS = 5`), preserves multi-turn state with `MemorySaver`, handles invalid inputs/tool errors gracefully, and logs every tool iteration.

---

## Setup & Installation

### 1. Create / Activate Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and adjust values if needed:
```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:3b
MAX_ITERATIONS=5
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password123
```

### 3. Start Local Services
- **Ollama** (make sure the model is pulled and running):
  ```powershell
  ollama pull qwen2.5:3b
  ollama serve
  ```
- **Neo4j** (via Docker Compose or AuraDB):
  ```powershell
  docker compose up -d
  python -m graph.setup_neo4j
  ```

### 4. Build Artifacts (Optional — pre-built artifacts are included)
- Retrain ML model:
  ```powershell
  python -m ml.train
  ```
- Rebuild ChromaDB vector index:
  ```powershell
  python -m rag.ingest
  ```

---

## Running the Application

Start the FastAPI web server and open `http://127.0.0.1:8000`:
```powershell
.\.venv\Scripts\uvicorn.exe agent.main:app --reload --port 8000
```

Or run the agent directly from the CLI:
```powershell
.\.venv\Scripts\python.exe -m agent.workflow
```

---

## Testing

- Run unit tests:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -q
  ```
- Test individual tools:
  ```powershell
  .\.venv\Scripts\python.exe -m ml.ml_tool
  .\.venv\Scripts\python.exe -m rag.rag_tool
  ```
- Agent execution logs are saved automatically to `logs/agent_test_logs.json`.
