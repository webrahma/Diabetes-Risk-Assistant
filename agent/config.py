import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL") or "qwen2.5:3b"
MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS") or "5")

NEO4J_URI = os.getenv("NEO4J_URI") or "bolt://localhost:7687"
NEO4J_USER = os.getenv("NEO4J_USER") or "neo4j"
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD") or "password123"

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_FILE = BASE_DIR / "logs" / "agent_test_logs.json"
