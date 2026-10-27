"""Query the vector DB from the terminal.
Run: python retrieve.py
"""
import chromadb
from chromadb.utils import embedding_functions

DB_PATH = "chroma_db"
COLLECTION = "college"

_ef = embedding_functions.ONNXMiniLM_L6_V2()
_col = chromadb.PersistentClient(path=DB_PATH).get_or_create_collection(
    name=COLLECTION,
    embedding_function=_ef,
    metadata={"hnsw:space": "cosine"}
)


def retrieve(query, k=8):
    res = _col.query(query_texts=[query], n_results=k)
    if not res or not res.get("documents") or not res["documents"][0]:
        return []
    return [
        {"text": d, "source": m.get("source", ""), "title": m.get("title", ""), "score": round(1 - dist, 3)}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]



if __name__ == "__main__":
    while True:
        q = input("\nAsk (or 'q' to quit): ").strip()
        if q.lower() in {"q", "quit", "exit"}:
            break
        for i, h in enumerate(retrieve(q), 1):
            print(f"\n#{i}  score={h['score']}  {h['source']}\n{h['text'][:400]}...")
