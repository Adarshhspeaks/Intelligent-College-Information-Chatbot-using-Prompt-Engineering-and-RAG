"""Scrape college web pages and PDFs -> chunk -> embed -> store in ChromaDB.
Run: python ingest.py   (re-run any time; it rebuilds the collection)
"""
import hashlib
import io
import time
import requests
import chromadb
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import pypdf

URLS_FILE = "urls.txt"
DB_PATH = "chroma_db"
COLLECTION = "college"
MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_WORDS = 300   # ~400 tokens
OVERLAP = 50


def get_with_retry(url, timeout=30, max_retries=3):
    headers = {"User-Agent": "Mozilla/5.0 (college-chatbot; windows)"}
    last_err = None
    for attempt in range(max_retries):
        try:
            r = requests.get(url, timeout=timeout, headers=headers)
            r.raise_for_status()
            return r
        except Exception as e:
            last_err = e
            if attempt < max_retries - 1:
                time.sleep(2)
    raise last_err


PDF_CLEAN_TITLES = {
    "fees-scholarship-2026.pdf": "Fees & Scholarship 2026",
    "mandatory-disclosure.pdf": "Mandatory Disclosure",
}


def fetch_pdf(url):
    r = get_with_retry(url, timeout=45)
    reader = pypdf.PdfReader(io.BytesIO(r.content))
    
    # Determine clean title (map known PDFs or sanitize metadata)
    filename = url.split("/")[-1].split("?")[0].strip().lower()
    if filename in PDF_CLEAN_TITLES:
        title = PDF_CLEAN_TITLES[filename]
    else:
        title = url.split("/")[-1].replace(".pdf", "").replace("-", " ").replace("_", " ").title()
        try:
            if reader.metadata and reader.metadata.title:
                doc_title = str(reader.metadata.title).strip()
                # Exclude printer / layout metadata like "SI (A4)" or generic "untitled"
                ignored_metadata = ["si (a4)", "untitled", "microsoft word", "scan", "document"]
                if len(doc_title) > 3 and not any(bad in doc_title.lower() for bad in ignored_metadata):
                    title = doc_title
        except Exception:
            pass

    pages_text = []
    for page_idx, page in enumerate(reader.pages):
        try:
            page_content = page.extract_text() or ""
        except Exception:
            page_content = ""
        lines = []
        for line in page_content.splitlines():
            line = " ".join(line.split())
            if len(line) > 1:
                lines.append(line)
        if lines:
            pages_text.append(f"[Page {page_idx + 1}]\n" + "\n".join(lines))

    return title, "\n\n".join(pages_text)


def fetch_page(url):
    r = get_with_retry(url, timeout=25)
    soup = BeautifulSoup(r.text, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "form", "aside"]):
        tag.decompose()

    # Flatten table rows so fees/dates stay on one line: "B.Tech | 4 years | 1,20,000"
    for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        tr.replace_with(soup.new_string("\n" + " | ".join(c for c in cells if c) + "\n"))

    title = soup.title.get_text(strip=True) if soup.title else url
    lines, prev = [], None
    for line in soup.get_text("\n").splitlines():
        line = " ".join(line.split())
        if len(line) > 1 and line != prev:
            lines.append(line)
        prev = line
    return title, "\n".join(lines)


def fetch_document(url):
    clean_url = url.split("?")[0].split("#")[0].strip()
    if clean_url.lower().endswith(".pdf"):
        return fetch_pdf(url)
    return fetch_page(url)


def chunk_text(text):
    words = text.split()
    step = CHUNK_WORDS - OVERLAP
    return [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, max(len(words), 1), step)
            if words[i:i + CHUNK_WORDS]]


def main():
    urls = [u.strip() for u in open(URLS_FILE, encoding="utf-8") if u.strip() and not u.startswith("#")]
    if not urls:
        raise SystemExit("Add URLs to urls.txt first.")

    print(f"Loading embedding model '{MODEL_NAME}'...")
    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=DB_PATH)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    total = 0
    print(f"\nIngesting {len(urls)} source URLs/PDFs into ChromaDB...")
    for url in urls:
        try:
            title, text = fetch_document(url)
        except Exception as e:
            print(f"[skip] {url}: {e}")
            continue
        chunks = chunk_text(text)
        if not chunks:
            print(f"[empty] {url} (page may be JavaScript-rendered or empty)")
            continue
        base = hashlib.md5(url.encode()).hexdigest()[:8]
        col.add(
            ids=[f"{base}-{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=model.encode(chunks, normalize_embeddings=True).tolist(),
            metadatas=[{"source": url, "title": title, "chunk": i} for i in range(len(chunks))],
        )
        total += len(chunks)
        print(f"[ok] {url} -> {len(chunks)} chunks (title: \"{title}\")")
    print(f"\nDone. {total} chunks stored in '{DB_PATH}'.")


if __name__ == "__main__":
    main()
