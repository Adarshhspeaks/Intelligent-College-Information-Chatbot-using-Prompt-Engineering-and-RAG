"""Query the vector DB from the terminal.
Run: python retrieve.py
"""
import math
import re
from collections import Counter
import chromadb
from chromadb.utils import embedding_functions

DB_PATH = "chroma_db"
COLLECTION = "college"

_ef = embedding_functions.ONNXMiniLM_L6_V2()
_client = chromadb.PersistentClient(path=DB_PATH)
try:
    _col = _client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=_ef,
        metadata={"hnsw:space": "cosine"}
    )
except ValueError:
    _col = _client.get_collection(name=COLLECTION)

# Lightweight in-memory BM25 index (built lazily from ChromaDB documents)
_BM25_CACHE = None


def _tokenize(text: str):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _build_bm25_index():
    """Load all documents from ChromaDB once to build a lightweight BM25 index."""
    global _BM25_CACHE
    if _BM25_CACHE is not None:
        return _BM25_CACHE

    data = _col.get(include=["documents", "metadatas"])
    docs = data.get("documents") or []
    metas = data.get("metadatas") or []

    tokenized_docs = [_tokenize(d) for d in docs]
    doc_freqs = Counter()
    for tokens in tokenized_docs:
        for t in set(tokens):
            doc_freqs[t] += 1

    avg_dl = sum(len(t) for t in tokenized_docs) / max(len(tokenized_docs), 1)
    _BM25_CACHE = {
        "docs": docs,
        "metas": metas,
        "tokenized": tokenized_docs,
        "df": doc_freqs,
        "n_docs": len(docs),
        "avg_dl": avg_dl,
    }
    return _BM25_CACHE


def _bm25_search(query: str, k: int = 8):
    """Score documents using BM25 (k1=1.5, b=0.75) for exact keyword/code matches."""
    idx = _build_bm25_index()
    n_docs = idx["n_docs"]
    if n_docs == 0:
        return []

    q_tokens = _tokenize(query)
    if not q_tokens:
        return []

    k1, b = 1.5, 0.75
    avg_dl = idx["avg_dl"] or 1.0
    df = idx["df"]

    scores = []
    for i, doc_tokens in enumerate(idx["tokenized"]):
        dl = len(doc_tokens)
        tf = Counter(doc_tokens)
        score = 0.0
        for t in q_tokens:
            if t not in tf:
                continue
            idf = math.log((n_docs - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
            freq = tf[t]
            denom = freq + k1 * (1 - b + b * (dl / avg_dl))
            score += idf * (freq * (k1 + 1)) / denom
        if score > 0:
            scores.append((i, score))

    scores.sort(key=lambda x: x[1], reverse=True)
    results = []
    for i, _ in scores[:k]:
        meta = idx["metas"][i] or {}
        results.append({
            "text": idx["docs"][i],
            "source": meta.get("source", ""),
            "title": meta.get("title", ""),
        })
    return results


def retrieve(query, k=8):
    """Hybrid search combining ChromaDB dense vector search + BM25 via Reciprocal Rank Fusion."""
    fetch_k = max(k * 2, 12)
    res = _col.query(query_texts=[query], n_results=fetch_k)
    dense_hits = []
    if res and res.get("documents") and res["documents"][0]:
        dense_hits = [
            {"text": d, "source": m.get("source", ""), "title": m.get("title", ""), "score": round(1 - dist, 3)}
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    bm25_hits = _bm25_search(query, k=fetch_k)
    if not bm25_hits:
        return dense_hits[:k]

    # Reciprocal Rank Fusion (RRF, k_rrf=60) while preserving dense cosine score when available
    rrf_k = 60
    fused = {}
    for rank, item in enumerate(dense_hits, 1):
        key = item["text"]
        fused[key] = {"item": item, "rrf": 1.0 / (rrf_k + rank)}

    for rank, item in enumerate(bm25_hits, 1):
        key = item["text"]
        if key in fused:
            fused[key]["rrf"] += 1.0 / (rrf_k + rank)
        else:
            fused[key] = {
                "item": {**item, "score": round(1.0 / (1.0 + rank * 0.1), 3)},
                "rrf": 1.0 / (rrf_k + rank),
            }

    ranked = sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)
    return [entry["item"] for entry in ranked[:k]]



if __name__ == "__main__":
    while True:
        q = input("\nAsk (or 'q' to quit): ").strip()
        if q.lower() in {"q", "quit", "exit"}:
            break
        for i, h in enumerate(retrieve(q), 1):
            print(f"\n#{i}  score={h['score']}  {h['source']}\n{h['text'][:400]}...")
