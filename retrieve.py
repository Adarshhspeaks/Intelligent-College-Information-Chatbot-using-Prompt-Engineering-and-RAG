"""Query the vector DB from the terminal.
Run: python retrieve.py
"""
import chromadb
from sentence_transformers import SentenceTransformer

DB_PATH = "chroma_db"
COLLECTION = "college"
MODEL_NAME = "all-MiniLM-L6-v2"

_model = SentenceTransformer(MODEL_NAME)
_col = chromadb.PersistentClient(path=DB_PATH).get_collection(COLLECTION)


def retrieve(query, k=4):
    emb = _model.encode([query], normalize_embeddings=True).tolist()
    res = _col.query(query_embeddings=emb, n_results=k)
    return [
        {"text": d, "source": m["source"], "title": m["title"], "score": round(1 - dist, 3)}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


if __name__ == "__main__":
    while True:
        q = input("\nAsk (or 'q' to quit): ").strip()
        if q.lower() in {"q", "quit", "exit"}:
            break
        for i, h in enumerate(retrieve(q), 1):
            print(f"\n#{i}  score={h['score']}  {h['source']}\n{h['text'][:400]}...")
