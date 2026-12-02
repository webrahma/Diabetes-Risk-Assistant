import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "5"))

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_FILE = BASE_DIR / "logs" / "agent_test_logs.json"
