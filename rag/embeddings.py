"""Embedding function shared by the ingest script and the search tool.

Both MUST use the same embedding model. If the documents were stored with one
model and the query is embedded with another, the search results are meaningless.
That is why this lives in one file.

Backends (set with the EMBEDDING_BACKEND environment variable):
  minilm        (default) all-MiniLM-L6-v2. This is the real model. It is free,
                runs on your own computer, and is downloaded automatically
                the first time (about 80 MB).
  offline_test  A tiny word-hashing substitute with NO download. It only matches
                shared words, so it is much weaker than a real model. Use it only
                for automatic tests on a machine with no internet.
"""

import hashlib
import math
import os
import re
import sys

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    # Ensure MSVC runtime DLLs installed by msvc-runtime inside .venv are discoverable by onnxruntime.
    for _dll_dir in (sys.prefix, os.path.join(sys.prefix, "Scripts")):
        if os.path.isdir(_dll_dir):
            os.add_dll_directory(_dll_dir)

from chromadb import Documents, EmbeddingFunction, Embeddings

DIMENSIONS = 384  # same size as all-MiniLM-L6-v2

# Words that appear everywhere and say nothing about the topic. Ignored by the
# offline test embedding only ("diabetes" is in every chunk of this project).
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "can", "how",
    "what", "who", "when", "does", "not", "you", "your", "have", "has", "any", "all",
    "diabetes", "diabetic",
}


def _stem(word: str) -> str:
    """Very rough stemming so 'prevention' and 'prevent' share a form."""
    for suffix in ("ation", "ion", "ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


class OfflineTestEmbedding(EmbeddingFunction[Documents]):
    """Turns each word into a position in a 384-number vector (bag of words)."""

    def __init__(self):
        pass

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            vec = [0.0] * DIMENSIONS
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                if len(word) < 3 or word in STOPWORDS:
                    continue
                word = _stem(word)
                index = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS
                vec[index] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    @staticmethod
    def name() -> str:
        return "offline_test_embedding"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return OfflineTestEmbedding()


def get_embedding_function():
    backend = os.getenv("EMBEDDING_BACKEND", "minilm").lower()
    if backend == "offline_test":
        return OfflineTestEmbedding()
    if backend == "minilm":
        # Chroma's built-in all-MiniLM-L6-v2 (runs locally through ONNX)
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        return DefaultEmbeddingFunction()
    raise ValueError(f"Unknown EMBEDDING_BACKEND: {backend!r}")