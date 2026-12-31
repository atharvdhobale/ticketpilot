import hashlib
import json
import math
from pathlib import Path

from fastembed import TextEmbedding

BASE = Path(__file__).parent
POLICY_DIR = BASE / "policies"
CACHE_FILE = BASE / "embeddings_cache.json"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

_model = None
_index = None


def chunk_text(text, size=300, overlap=50):
    """Split text into chunks of up to `size` words, with overlap."""
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def _embed(texts):
    global _model
    if _model is None:
        _model = TextEmbedding(MODEL_NAME)
    return [vector.tolist() for vector in _model.embed(texts)]


def _build_index():
    cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}
    chunks = []
    for path in sorted(POLICY_DIR.glob("*.txt")):
        for i, text in enumerate(chunk_text(path.read_text(encoding="utf-8"))):
            key = hashlib.sha256((MODEL_NAME + text).encode()).hexdigest()
            chunks.append({"id": f"{path.name}#{i}", "text": text, "key": key})

    missing = [c for c in chunks if c["key"] not in cache]
    if missing:
        for c, vector in zip(missing, _embed([c["text"] for c in missing])):
            cache[c["key"]] = vector
        CACHE_FILE.write_text(json.dumps(cache))
    print(f"[rag] {len(missing)} chunks embedded, {len(chunks) - len(missing)} from cache")

    for c in chunks:
        c["vector"] = cache[c["key"]]
    return chunks


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def search_policy_docs(query: str, top_k: int = 3):
    global _index
    if _index is None:
        _index = _build_index()
    q = _embed([query])[0]
    scored = sorted(_index, key=lambda c: _cosine(q, c["vector"]), reverse=True)
    return [
        {"chunk_id": c["id"], "text": c["text"], "score": round(_cosine(q, c["vector"]), 3)}
        for c in scored[:int(top_k)]
    ]


SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_policy_docs",
        "description": "Search company policy documents. Call before stating any refund, shipping, deadline or policy rule.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look up"},
                "top_k": {"type": "integer", "description": "Number of chunks, default 3"},
            },
            "required": ["query"],
        },
    },
}


if __name__ == "__main__":
    for hit in search_policy_docs("Can I get a refund for a damaged item?"):
        print(hit["score"], hit["chunk_id"])
