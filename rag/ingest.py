"""Build the ChromaDB vector database from the documents in rag/docs/.

Run it from the project root:
    python -m rag.ingest

Steps:
  1. Read every .txt file and every .pdf file in rag/docs/.
  2. Split each one into overlapping chunks (PDFs are split page by page).
  3. Turn each chunk into an embedding (a list of numbers that captures its meaning).
  4. Store chunk text + embedding + metadata (file name, title, source links, page)
     in ChromaDB.

Running it again rebuilds the collection from scratch, so you never get duplicates.

.txt documents carry their own header (see any .txt file in rag/docs/):
    TITLE: ...
    SOURCE: https://...        (one line per real source page)
    CHECKED: ...
    ---                        (everything above this line is the header)
    body text...

.pdf documents have no header, so each PDF must be listed in
rag/docs/pdf_sources.json:
    {"my_report.pdf": {"title": "My Report", "urls": ["https://..."]}}
"""

import json
import os
import re
import sys
from pathlib import Path

import chromadb

# allow running as "python rag/ingest.py" as well as "python -m rag.ingest"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from rag.embeddings import get_embedding_function  # noqa: E402

RAG_DIR = Path(__file__).resolve().parent
DOCS_DIR = RAG_DIR / "docs"
CHROMA_DIR = RAG_DIR / "chroma_db"
COLLECTION_NAME = "diabetes_docs"
PDF_SOURCES_FILE = "pdf_sources.json"

CHUNK_SIZE = 600  # maximum characters per chunk
CHUNK_OVERLAP = 100  # characters repeated between neighbouring chunks
URL_SEPARATOR = " | "  # Chroma metadata must be simple values, so URLs are joined
MIN_PAGE_CHARS = 50  # pages with less text than this (blank pages, figures) are skipped


def read_document(path: Path) -> tuple[str, list[str], str]:
    """Read a .txt document. Return (title, source_urls, body).
    The header above '---' is metadata, so it is NOT part of the searched text."""
    raw = path.read_text(encoding="utf-8")
    header, separator, body = raw.partition("\n---\n")
    if not separator:  # no header found: treat the whole file as the body
        header, body = "", raw

    title = path.stem.replace("_", " ").title()
    urls = []
    for line in header.splitlines():
        if line.startswith("TITLE:"):
            title = line.removeprefix("TITLE:").strip()
        elif line.startswith("SOURCE:"):
            urls.append(line.removeprefix("SOURCE:").strip())
    return title, urls, body.strip()


def clean_pdf_text(text: str) -> str:
    """PDF text comes out with line breaks in the middle of sentences and words
    split with hyphens at line ends. Tidy that so chunks read normally."""
    text = text.replace("­", "")  # invisible soft hyphen
    text = re.sub(r"-\n(?=[a-z])", "", text)  # "diabe-\ntes" -> "diabetes"
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n(?!\n)", " ", text)  # a single line break inside a paragraph -> space
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()


def read_pdf(path: Path, sources: dict) -> tuple[str, list[str], list[tuple[int, str]]]:
    """Read a .pdf document. Return (title, source_urls, [(page_number, page_text), ...])."""
    from pypdf import PdfReader  # imported here so .txt-only use does not need pypdf

    info = sources.get(path.name)
    if not info or not info.get("urls"):
        raise ValueError(
            f"{path.name} is not listed in {PDF_SOURCES_FILE} with at least one URL. "
            "Every document needs real source links so the agent can cite them."
        )
    pages = []
    for number, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = clean_pdf_text(page.extract_text() or "")
        if len(text) >= MIN_PAGE_CHARS:
            pages.append((number, text))
    if not pages:
        raise ValueError(
            f"No text could be read from {path.name}. It may be a scanned PDF (pictures of "
            "pages), which needs OCR and is not supported here."
        )
    return info.get("title", path.stem.replace("_", " ").title()), info["urls"], pages


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Cut text into chunks of at most `size` characters.

    - We try to cut at a line break or the end of a sentence, so chunks read naturally.
    - The next chunk starts `overlap` characters before the previous one ended, so a
      sentence that falls on a boundary still appears whole in at least one chunk.
    """
    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind("\n"), window.rfind(". "))
            if cut > size * 0.5:  # only use the nice cut point if it is not too early
                end = start + cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        # move forward to the beginning of a word so a chunk never starts mid-word
        while start < len(text) and not text[start - 1].isspace():
            start += 1
    return chunks


def load_pdf_sources(docs_dir: Path) -> dict:
    path = docs_dir / PDF_SOURCES_FILE
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def collect_chunks(docs_dir: Path):
    """Read all documents and return (ids, texts, metadatas) ready for ChromaDB."""
    ids, texts, metadatas = [], [], []

    def add(chunk_id, title, chunk, filename, urls, index, page):
        ids.append(chunk_id)
        # the title is added so a chunk still makes sense on its own
        texts.append(f"{title}: {chunk}")
        metadatas.append(
            {
                "source": filename,
                "title": title,
                "source_urls": URL_SEPARATOR.join(urls),
                "chunk_index": index,
                "page": page,  # 0 means "not a PDF page" (Chroma cannot store None)
            }
        )

    for path in sorted(docs_dir.glob("*.txt")):
        title, urls, body = read_document(path)
        for i, chunk in enumerate(split_text(body)):
            add(f"{path.stem}_{i:03d}", title, chunk, path.name, urls, i, 0)

    pdf_files = sorted(docs_dir.glob("*.pdf"))
    if pdf_files:
        sources = load_pdf_sources(docs_dir)
        for path in pdf_files:
            title, urls, pages = read_pdf(path, sources)
            for page_number, page_text in pages:
                for i, chunk in enumerate(split_text(page_text)):
                    chunk_id = f"{path.stem}_p{page_number:03d}_{i:02d}"
                    add(chunk_id, title, chunk, path.name, urls, i, page_number)

    return ids, texts, metadatas


def build_index(docs_dir: Path = DOCS_DIR, chroma_dir: Path = CHROMA_DIR) -> int:
    """Create the vector database. Returns the number of chunks stored."""
    ids, texts, metadatas = collect_chunks(docs_dir)
    if not ids:
        raise FileNotFoundError(f"No .txt or .pdf documents found in {docs_dir}")

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))

    # rebuild from scratch so re-running never creates duplicates
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # collection did not exist yet

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
        configuration={"hnsw": {"space": "cosine"}},  # compare by meaning, not length
    )
    # add in batches: a long PDF can produce thousands of chunks
    batch = 200
    for i in range(0, len(ids), batch):
        collection.add(
            ids=ids[i : i + batch],
            documents=texts[i : i + batch],
            metadatas=metadatas[i : i + batch],
        )
    return len(ids)


if __name__ == "__main__":
    print(f"Embedding backend: {os.getenv('EMBEDDING_BACKEND', 'minilm')}")
    print(f"Reading documents from: {DOCS_DIR}")
    count = build_index()
    print(f"Done. Stored {count} chunks in {CHROMA_DIR}")