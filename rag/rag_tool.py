"""Tool 2: semantic search over the diabetes education documents (ChromaDB).

Contract agreed with the team:

    search_diabetes_docs(query: str, top_k: int = 3) -> dict

Success:
    {"status": "ok", "query": "...", "message": "",
     "results": [{"text": "...", "source": "9789241565257_eng.pdf",
                  "title": "WHO Global report on diabetes (2016)",
                  "source_urls": ["https://www.who.int/..."], "page": 12,
                  "citation": "WHO Global report on diabetes (2016), page 12 (https://...)",
                  "score": 0.41, "chunk_id": "9789241565257_eng_p012_00"}]}
    ("page" is the page number for PDF documents and None for .txt documents.
     "citation" is a ready-made source line the agent should quote.)

Error (the function NEVER raises, it always returns a dict). "error" is a copy of
"message", because agent/workflow.py reports its own errors with the key "error":
    {"status": "error", "message": "what went wrong", "error": "what went wrong"}

`score` is the cosine DISTANCE: smaller means closer in meaning (0 = identical).
`source_urls` are the real WHO / CDC / NIDDK pages the passage was summarised from.
The agent should cite them and must not invent other sources.
"""

import os
from pathlib import Path

import chromadb

from rag.embeddings import get_embedding_function

COLLECTION_NAME = "diabetes_docs"
DEFAULT_CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
URL_SEPARATOR = " | "

MAX_QUERY_LENGTH = 500
MAX_TOP_K = 10
# Results farther away than this are treated as "not relevant" and dropped.
# 0.53 was measured with calibrate_rag.py on the real MiniLM model and the three PDFs:
# on-topic questions scored up to 0.410 and off-topic questions from 0.648, so 0.53 is the
# midpoint of that gap. Re-run calibrate_rag.py if you add or change documents.
MAX_DISTANCE = float(os.getenv("CHROMA_MAX_DISTANCE", "0.53"))

_collection_cache: dict = {}


def _chroma_dir() -> Path:
    return Path(os.getenv("CHROMA_DB_PATH", str(DEFAULT_CHROMA_DIR)))


def _get_collection():
    """Open the collection once and reuse it (loading is slow)."""
    path = str(_chroma_dir())
    if path not in _collection_cache:
        client = chromadb.PersistentClient(path=path)
        _collection_cache[path] = client.get_collection(
            name=COLLECTION_NAME, embedding_function=get_embedding_function()
        )
    return _collection_cache[path]


def _error(message: str) -> dict:
    # The team contract names this key "message", but the agent wrappers in
    # agent/workflow.py report errors with the key "error". Both carry the same
    # text, so the agent reads the same error format from every tool.
    return {"status": "error", "message": message, "error": message}


def _citation(title: str, page, urls: list) -> str:
    """A ready-to-quote source line, e.g.
    'WHO Global report on diabetes (2016), page 12 (https://www.who.int/...)'.
    The agent should copy this instead of citing the raw file name."""
    text = title
    if page:
        text += f", page {page}"
    if urls:
        text += f" ({urls[0]})"
    return text


def search_diabetes_docs(query: str, top_k: int = 3) -> dict:
    # ---- 1. check the inputs ----
    if not isinstance(query, str):
        return _error("query must be text.")
    query = query.strip()
    if not query:
        return _error("Query cannot be empty.")
    if len(query) > MAX_QUERY_LENGTH:
        return _error(f"query is too long (maximum {MAX_QUERY_LENGTH} characters).")
    # bool is a subclass of int in Python, so True would otherwise pass as 1
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        return _error("top_k must be a whole number.")
    if not 1 <= top_k <= MAX_TOP_K:
        return _error(f"top_k must be between 1 and {MAX_TOP_K}.")

    if not _chroma_dir().exists():
        return _error("The vector database was not found. Run: python -m rag.ingest")

    # ---- 2. search ----
    try:
        collection = _get_collection()
        if collection.count() == 0:
            return _error("The vector database is empty. Run: python -m rag.ingest")
        raw = collection.query(query_texts=[query], n_results=top_k)
    except Exception as exc:  # database problems must not crash the agent
        _collection_cache.clear()
        return _error(f"Vector search failed: {type(exc).__name__}: {exc}")

    # ---- 3. format the results ----
    results = []
    for chunk_id, text, meta, distance in zip(
        raw["ids"][0], raw["documents"][0], raw["metadatas"][0], raw["distances"][0]
    ):
        if distance > MAX_DISTANCE:
            continue  # too far in meaning, ignore it
        urls = [u for u in meta.get("source_urls", "").split(URL_SEPARATOR) if u]
        title = meta.get("title", "")
        page = meta.get("page") or None  # PDF page number, None for .txt documents
        results.append(
            {
                "text": text,
                "source": meta["source"],
                "title": title,
                "source_urls": urls,
                "page": page,
                "citation": _citation(title, page, urls),
                "score": round(float(distance), 3),
                "chunk_id": chunk_id,
            }
        )

    message = "" if results else "No relevant passages were found in the documents."
    return {"status": "ok", "query": query, "results": results, "message": message}


if __name__ == "__main__":
    # Quick manual test. Run from the project root:
    #   python -m rag.rag_tool
    import json

    for q in ["How can I prevent type 2 diabetes?", "What are the symptoms?", "football world cup"]:
        print(f"\n>>> {q}")
        print(json.dumps(search_diabetes_docs(q, top_k=2), indent=2, ensure_ascii=False))