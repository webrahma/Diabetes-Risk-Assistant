import json
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from agent.config import BASE_DIR, LOGS_FILE, OLLAMA_BASE_URL, OLLAMA_MODEL
from agent.workflow import agent_app

app = FastAPI(title="DiabetesCare AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = BASE_DIR / "frontend"
app.mount("/static", StaticFiles(directory=FRONTEND_DIR / "static"), name="static")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User message")


def save_test_log(user_message: str, reply: str, iterations: int, logs: list[dict]) -> None:
    """Append each agent run to the JSON test logs file."""
    LOGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if LOGS_FILE.exists():
        try:
            existing = json.loads(LOGS_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = []

    existing.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_message": user_message,
            "iterations_used": iterations,
            "iteration_logs": logs,
            "final_answer": reply,
        }
    )
    LOGS_FILE.write_text(
        json.dumps(existing, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


@app.get("/")
def serve_home():
    """Serve the DiabetesCare AI frontend page."""
    return FileResponse(FRONTEND_DIR / "templates" / "index.html")


@app.get("/health")
def health_check():
    """Verify the API is running and show active Ollama settings."""
    return {
        "status": "ok",
        "ollama_model": OLLAMA_MODEL,
        "ollama_url": OLLAMA_BASE_URL,
    }


@app.post("/chat")
def chat(request: ChatRequest):
    """Run the LangGraph agent and return the reply with iteration logs."""
    try:
        result = agent_app.invoke(
            {
                "messages": [HumanMessage(content=request.message)],
                "iteration_count": 0,
                "iteration_logs": [],
            }
        )

        final_reply = result["messages"][-1].content
        iterations_used = result.get("iteration_count", 0)
        iteration_logs = result.get("iteration_logs", [])

        save_test_log(request.message, final_reply, iterations_used, iteration_logs)

        return {
            "reply": final_reply,
            "iterations_used": iterations_used,
            "iteration_logs": iteration_logs,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(exc)}")