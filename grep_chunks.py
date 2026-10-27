"""
grep_chunks.py
--------------
Loads the ChromaDB 'college' collection and, for each target term,
prints every chunk containing it (source title, chunk index, and 300 chars
before and after the match).
Prints "NONE FOUND" when absent.

Terms to search: "attendance", "Trilochan", "Qualification", "commence", "1st week"
"""

import sys
import re
from pathlib import Path
import chromadb

ROOT_DIR = Path(__file__).resolve().parent
DB_PATH = str(ROOT_DIR / "chroma_db")
COLLECTION_NAME = "college"
SEARCH_TERMS = ["attendance", "Trilochan", "Qualification", "commence", "1st week"]


def grep_chunks():
    client = chromadb.PersistentClient(path=DB_PATH)
    try:
        col = client.get_collection(COLLECTION_NAME)
    except Exception as e:
        print(f"Error accessing collection '{COLLECTION_NAME}': {e}")
        return

    data = col.get(include=["documents", "metadatas"])
    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []
    ids = data.get("ids") or []

    print(f"Loaded {len(documents)} chunks from ChromaDB collection '{COLLECTION_NAME}'.\n")

    for term in SEARCH_TERMS:
        print("=" * 80)
        print(f"SEARCH TERM: \"{term}\"")
        print("=" * 80)

        matches_found = 0
        pattern = re.compile(re.escape(term), re.IGNORECASE)

        for i, (doc, meta, chunk_id) in enumerate(zip(documents, metadatas, ids)):
            if not doc:
                continue

            matches = list(pattern.finditer(doc))
            if not matches:
                continue

            matches_found += 1
            title = meta.get("title", "Unknown Title") if meta else "Unknown Title"
            chunk_idx = meta.get("chunk", i) if meta else i
            source = meta.get("source", "") if meta else ""

            print(f"\n--- Chunk #{chunk_idx} | Title: \"{title}\" (ID: {chunk_id}) ---")
            print(f"Source URL: {source}")

            # Print 300 characters before and after each match
            for occ_num, m in enumerate(matches, 1):
                start = max(0, m.start() - 300)
                end = min(len(doc), m.end() + 300)
                context_window = doc[start:end].replace("\n", " ").strip()
                prefix = "..." if start > 0 else ""
                suffix = "..." if end < len(doc) else ""
                print(f"  [Occurrence {occ_num} at char {m.start()}]:")
                print(f"    {prefix}{context_window}{suffix}")

        if matches_found == 0:
            print("NONE FOUND")

        print("\n" + "-" * 80)


if __name__ == "__main__":
    grep_chunks()
