"""Ingestion + embedding pipeline.

Loads the 8 Zepto policy documents, chunks them, embeds each chunk with
all-MiniLM-L6-v2 (local, via sentence-transformers -- no API key, no
network call), and stores the embeddings in a persistent ChromaDB
collection using cosine similarity.

Run directly to (re)build the index:
    python ingest.py
"""

import glob
import os

import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "zepto_policies"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

MAX_CHUNK_CHARS = 600

_embedding_model = None  # lazy singleton so importing this module doesn't force a model load


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def chunk_document(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """One chunk per document if it fits in max_chars; otherwise simple
    fixed-size slicing. Both are chunking schemes the assignment allows.
    """
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def load_documents() -> list[tuple[str, str]]:
    """Returns [(doc_id, text), ...] for every docs/doc_*.txt file, sorted by id."""
    paths = sorted(glob.glob(os.path.join(DOCS_DIR, "doc_*.txt")))
    if not paths:
        raise FileNotFoundError(f"No doc_*.txt files found in {DOCS_DIR}")
    docs = []
    for path in paths:
        doc_id = os.path.splitext(os.path.basename(path))[0]  # e.g. "doc_01"
        with open(path, "r", encoding="utf-8") as f:
            docs.append((doc_id, f.read()))
    return docs


def build_index():
    """(Re)builds the ChromaDB collection from scratch from docs/."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # collection didn't exist yet -- fine

    collection = client.create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # explicit cosine similarity
    )

    model = get_embedding_model()
    documents = load_documents()

    ids, texts, metadatas = [], [], []
    for doc_id, content in documents:
        for i, chunk in enumerate(chunk_document(content)):
            ids.append(f"{doc_id}_chunk{i}")
            texts.append(chunk)
            metadatas.append({"doc_id": doc_id, "chunk_index": i})

    embeddings = model.encode(texts, convert_to_numpy=True).tolist()
    collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    return collection


def get_collection():
    """Returns the existing collection, building it on first access."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        collection = client.get_collection(COLLECTION_NAME)
        if collection.count() == 0:
            return build_index()
        return collection
    except Exception:
        return build_index()


if __name__ == "__main__":
    col = build_index()
    print(
        f"Indexed {col.count()} chunk(s) from {len(load_documents())} document(s) "
        f"into ChromaDB collection '{COLLECTION_NAME}' at {CHROMA_PATH}"
    )
