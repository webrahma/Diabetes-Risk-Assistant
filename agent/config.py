import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "5"))

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_FILE = BASE_DIR / "logs" / "agent_test_logs.json"

# Local Docker: bolt://localhost:7687 | AuraDB: neo4j+s://<id>.databases.neo4j.io
NEO4J_URI = os.getenv("NEO4J_URI") or "bolt://localhost:7687"
NEO4J_USER = os.getenv("NEO4J_USER") or "neo4j"
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
