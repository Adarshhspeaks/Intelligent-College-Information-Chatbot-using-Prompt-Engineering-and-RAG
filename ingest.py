"""Scrape college web pages and PDFs -> chunk -> embed -> store in ChromaDB.
Run: python ingest.py   (re-run any time; it rebuilds the collection)
"""
import hashlib
import io
import re
import time
import requests
import chromadb
from chromadb.utils import embedding_functions
from bs4 import BeautifulSoup

# PDF Extractors with fallback ladder: PyMuPDF (fitz) -> pdfplumber -> pypdf
try:
    import fitz  # PyMuPDF
    HAVE_FITZ = True
except ImportError:
    HAVE_FITZ = False

try:
    import pdfplumber
    HAVE_PDFPLUMBER = True
except ImportError:
    HAVE_PDFPLUMBER = False

import pypdf

URLS_FILE = "urls.txt"
DB_PATH = "chroma_db"
COLLECTION = "college"
MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_WORDS = 160
OVERLAP = 40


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


def fix_pdf_stray_spaces(text: str) -> str:
    """
    Fix words split by stray spaces from PDF extraction / kerning artifacts
    (e.g., 'Tuit ion', 'Fee s', 'attend ance', 'Qualifi cation', 'Trilo chan', 'commen ce').
    """
    if not text:
        return ""

    # Common splits in college PDF documents
    specific_replacements = [
        (re.compile(r"\b(Tuit)\s+(ion)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(Fee)\s+s\b", re.IGNORECASE), r"\1s"),
        (re.compile(r"\b(attend)\s+(ance)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(Trilo)\s+(chan)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(Qualifi)\s*(?:ca)?\s+(tion)\b", re.IGNORECASE), r"\1cation"),
        (re.compile(r"\b(Qualifi)\s+(cation)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(commen)\s+(ce)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(comm)\s+(ence)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(scholar)\s+(ship)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(semes)\s+(ter)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(disclo)\s+(sure)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(mandat)\s+(ory)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(autono)\s+(mous)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(eligi)\s+(bility|ble)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(candi)\s+(date|dates)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(facul)\s+(ty|ties)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(labora)\s+(tory|tories)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(bhuban)\s+(eswar)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(bala)\s+(ram)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(appro)\s+(val|ved)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(transpor)\s+(tation)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(techno)\s+(logy|logical)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(engi)\s+(neer|neering)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(infor)\s+(mation)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(manage)\s+(ment)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(depart)\s+(ment)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(place)\s+(ment|ments)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(insti)\s+(tute|tution)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(gov)\s+(ernment)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(acade)\s+(mic)\b", re.IGNORECASE), r"\1\2"),
        (re.compile(r"\b(profe)\s+(ssor|ssional)\b", re.IGNORECASE), r"\1\2"),
    ]

    for pattern, repl in specific_replacements:
        text = pattern.sub(repl, text)

    # General pattern 1: word of 3+ letters followed by single lowercase letter 's'
    # e.g., "Student s" -> "Students", "Course s" -> "Courses", "Fee s" -> "Fees"
    text = re.sub(r"\b([A-Za-z]{3,})\s+s\b", r"\1s", text)

    # General pattern 2: word of 3+ letters followed by bound suffixes
    # (ing, tion, ment, ance, ence, ible, able, less, ness)
    text = re.sub(
        r"\b([A-Za-z]{3,})\s+(ing|tion|ment|ance|ence|ible|able|less|ness)\b",
        r"\1\2",
        text,
        flags=re.IGNORECASE,
    )

    return text


def is_tfw_or_student_list_page(page_text: str, is_mandatory_disc: bool) -> bool:
    """
    Detects if a page in MANDATORY-DISCLOSURE.pdf is mostly student-name lists
    or Tuition Fee Waiver (TFW) tables so it can be dropped from indexing.
    """
    if not is_mandatory_disc:
        return False
    lower = page_text.lower()

    tfw_keywords = [
        "tuition fee waiver",
        "tfw scheme",
        "tfw candidates",
        "tfw quota",
        "list of students admitted",
        "admitted under tfw",
        "tfw list",
    ]
    has_tfw_header = any(kw in lower for kw in tfw_keywords)

    lines = [l.strip() for l in page_text.splitlines() if l.strip()]
    if not lines:
        return False

    student_row_count = 0
    for line in lines:
        # Match serial number table rows e.g. "1. Name", "1 Name", "1 | Name", "12 | 23010..."
        if re.match(r"^\d{1,3}[\.\s\|]+[A-Za-z0-9]", line):
            student_row_count += 1
        elif any(kw in line.lower() for kw in ["jee rank", "ojee rank", "bput roll", "regd no", "roll no"]):
            student_row_count += 1

    # Condition 1: TFW header present with multiple rows of student data
    if has_tfw_header and (student_row_count >= 3 or "tfw" in lower):
        return True

    # Condition 2: Overwhelming density of student table rows (> 30% of lines)
    if student_row_count >= 8 and (student_row_count / len(lines) > 0.30):
        if any(w in lower for w in ["student", "name", "rank", "quota", "admitted", "tfw", "branch", "category"]):
            return True

    return False


def fetch_pdf(url):
    r = get_with_retry(url, timeout=45)
    pdf_bytes = r.content

    filename = url.split("/")[-1].split("?")[0].strip().lower()
    if filename in PDF_CLEAN_TITLES:
        title = PDF_CLEAN_TITLES[filename]
    else:
        title = url.split("/")[-1].replace(".pdf", "").replace("-", " ").replace("_", " ").title()

    is_mandatory_disc = "mandatory" in filename or "mandatory" in title.lower()

    pages_text = []

    # 1. Try PyMuPDF (fitz)
    if HAVE_FITZ:
        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            try:
                doc_title = (doc.metadata.get("title") or "").strip()
                ignored = ["si (a4)", "untitled", "microsoft word", "scan", "document"]
                if len(doc_title) > 3 and not any(bad in doc_title.lower() for bad in ignored):
                    if filename not in PDF_CLEAN_TITLES:
                        title = doc_title
            except Exception:
                pass

            dropped_pages = 0
            for page_idx, page in enumerate(doc):
                raw_text = page.get_text("text") or ""
                cleaned_text = fix_pdf_stray_spaces(raw_text)
                if is_tfw_or_student_list_page(cleaned_text, is_mandatory_disc):
                    dropped_pages += 1
                    continue
                lines = []
                for line in cleaned_text.splitlines():
                    line = " ".join(line.split())
                    if len(line) > 1:
                        lines.append(line)
                if lines:
                    pages_text.append(f"[Page {page_idx + 1}]\n" + "\n".join(lines))
            if dropped_pages:
                print(f"[pdf clean] {title}: Dropped {dropped_pages} student-list/TFW table pages.")
        except Exception:
            pages_text = []

    # 2. Try pdfplumber if fitz wasn't available or failed
    if not pages_text and HAVE_PDFPLUMBER:
        try:
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                try:
                    doc_title = (pdf.metadata.get("Title") or "").strip()
                    ignored = ["si (a4)", "untitled", "microsoft word", "scan", "document"]
                    if len(doc_title) > 3 and not any(bad in doc_title.lower() for bad in ignored):
                        if filename not in PDF_CLEAN_TITLES:
                            title = doc_title
                except Exception:
                    pass

                dropped_pages = 0
                for page_idx, page in enumerate(pdf.pages):
                    raw_text = page.extract_text() or ""
                    cleaned_text = fix_pdf_stray_spaces(raw_text)
                    if is_tfw_or_student_list_page(cleaned_text, is_mandatory_disc):
                        dropped_pages += 1
                        continue
                    lines = []
                    for line in cleaned_text.splitlines():
                        line = " ".join(line.split())
                        if len(line) > 1:
                            lines.append(line)
                    if lines:
                        pages_text.append(f"[Page {page_idx + 1}]\n" + "\n".join(lines))
                if dropped_pages:
                    print(f"[pdf clean] {title}: Dropped {dropped_pages} student-list/TFW table pages.")
        except Exception:
            pages_text = []

    # 3. Fallback to pypdf
    if not pages_text:
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        try:
            if reader.metadata and reader.metadata.title:
                doc_title = str(reader.metadata.title).strip()
                ignored = ["si (a4)", "untitled", "microsoft word", "scan", "document"]
                if len(doc_title) > 3 and not any(bad in doc_title.lower() for bad in ignored):
                    if filename not in PDF_CLEAN_TITLES:
                        title = doc_title
        except Exception:
            pass

        dropped_pages = 0
        for page_idx, page in enumerate(reader.pages):
            try:
                raw_text = page.extract_text() or ""
            except Exception:
                raw_text = ""
            cleaned_text = fix_pdf_stray_spaces(raw_text)
            if is_tfw_or_student_list_page(cleaned_text, is_mandatory_disc):
                dropped_pages += 1
                continue
            lines = []
            for line in cleaned_text.splitlines():
                line = " ".join(line.split())
                if len(line) > 1:
                    lines.append(line)
            if lines:
                pages_text.append(f"[Page {page_idx + 1}]\n" + "\n".join(lines))
        if dropped_pages:
            print(f"[pdf clean] {title}: Dropped {dropped_pages} student-list/TFW table pages.")

    return title, "\n\n".join(pages_text)


def fetch_page(url):
    r = get_with_retry(url, timeout=25)
    soup = BeautifulSoup(r.text, "html.parser")

    # Decompose script, style, navigation, footer, header, forms, aside
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "form", "aside", "svg"]):
        tag.decompose()

    # Determine title
    title = soup.title.get_text(strip=True) if soup.title else url
    title = re.sub(r"\s+", " ", title).strip()

    # Extract only the main content: try <main>, <article>, .entry-content, #content, then body
    main_el = None
    for selector in ["main", "article", ".entry-content", "#content", "body"]:
        el = soup.select_one(selector)
        if el and el.get_text(strip=True):
            main_el = el
            break

    if not main_el:
        main_el = soup

    # Decompose any remaining header/nav/footer/menu sub-elements inside main_el
    for tag in main_el.select(".header, .footer, .nav, .menu, .site-header, .site-footer, .sidebar, .wp-block-navigation"):
        tag.decompose()

    # Flatten table rows so fees/dates stay on one line: "B.Tech | 4 years | 1,20,000"
    for tr in main_el.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        if cells:
            tr.replace_with(soup.new_string("\n" + " | ".join(c for c in cells if c) + "\n"))

    raw_text = main_el.get_text("\n")

    # Strip header/menu/footer text such as:
    # "Online Payment Whatsapp Facebook Twitter Youtube Linked In Instagram Virtual Tour Skip to content"
    # and "Admission Enquiry Form Menu"
    boilerplate_phrases = [
        "Online Payment Whatsapp Facebook Twitter Youtube Linked In Instagram Virtual Tour Skip to content",
        "Admission Enquiry Form Menu",
        "Skip to content",
        "Admission Enquiry Form",
    ]

    lines, prev = [], None
    for line in raw_text.splitlines():
        line = " ".join(line.split())
        if len(line) <= 1 or line == prev:
            continue

        # Drop entire line if it matches known navigation/header/social boilerplate lines
        lower_line = line.lower()
        if any(bp in lower_line for bp in [
            "online payment whatsapp facebook twitter",
            "admission enquiry form menu",
            "skip to content",
            "virtual tour skip to content",
        ]):
            continue

        # Strip boilerplate phrases if embedded in line
        for bp in boilerplate_phrases:
            if bp.lower() in lower_line:
                line = re.sub(re.escape(bp), "", line, flags=re.IGNORECASE).strip()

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


def chunk_text(text: str, chunk_words: int = CHUNK_WORDS, overlap_words: int = OVERLAP):
    """
    Chunk text into ~160 words with ~40 words overlap, never cutting inside a sentence or line.
    """
    raw_lines = text.splitlines()
    units = []

    for raw_line in raw_lines:
        line = raw_line.strip()
        if not line:
            continue
        # If line contains table formatting or markdown headers, keep whole line intact
        if "|" in line or line.startswith("[Page") or line.startswith("#"):
            units.append(line)
            continue

        # Protect known abbreviations by temporarily substituting periods
        protected_line = line
        for abbr in ["Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "vs.", "e.g.", "i.e.", "etc.", "Rs.", "Ph.D.", "No.", "Vol."]:
            if abbr in protected_line:
                protected_line = protected_line.replace(abbr, abbr.replace(".", "@DOT@"))

        # Split on sentence boundaries (fixed-width 1-char lookbehind is 100% compliant with Python 3.11)
        raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", protected_line)
        for s in raw_sentences:
            s_clean = s.replace("@DOT@", ".").strip()
            if s_clean:
                units.append(s_clean)

    if not units:
        return []

    chunks = []
    current_units = []
    current_words = 0

    unit_idx = 0
    while unit_idx < len(units):
        u = units[unit_idx]
        u_words = len(u.split())

        # If adding this unit stays within target chunk_words or current chunk is empty
        if current_words + u_words <= chunk_words or not current_units:
            current_units.append(u)
            current_words += u_words
            unit_idx += 1
        else:
            # Chunk reached word target; finalize current chunk
            chunks.append("\n".join(current_units))

            # Assemble overlap from the tail of current_units (target ~40 words)
            overlap_units = []
            overlap_count = 0
            for prev_u in reversed(current_units):
                prev_w = len(prev_u.split())
                if overlap_count + prev_w <= overlap_words or not overlap_units:
                    overlap_units.insert(0, prev_u)
                    overlap_count += prev_w
                else:
                    break

            # Guarantee forward progress: overlap cannot contain the entire current_units
            if len(overlap_units) >= len(current_units):
                overlap_units = overlap_units[1:]

            current_units = list(overlap_units)
            current_words = sum(len(x.split()) for x in current_units)

    if current_units:
        chunks.append("\n".join(current_units))

    return chunks


def main():
    urls = [u.strip() for u in open(URLS_FILE, encoding="utf-8") if u.strip() and not u.startswith("#")]
    if not urls:
        raise SystemExit("Add URLs to urls.txt first.")

    print("Loading ONNX embedding model 'all-MiniLM-L6-v2' (lightweight, torch-free)...")
    ef = embedding_functions.ONNXMiniLM_L6_V2()
    client = chromadb.PersistentClient(path=DB_PATH)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(
        COLLECTION,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"}
    )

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

        # Prepend the source title to each chunk before embedding
        title_prefixed_chunks = [f"[{title}] {c}" for c in chunks]

        base = hashlib.md5(url.encode()).hexdigest()[:8]
        col.add(
            ids=[f"{base}-{i}" for i in range(len(chunks))],
            documents=title_prefixed_chunks,
            metadatas=[{"source": url, "title": title, "chunk": i} for i in range(len(chunks))],
        )
        total += len(chunks)
        print(f"[ok] {url} -> {len(chunks)} chunks (title: \"{title}\")")
    print(f"\nDone. {total} chunks stored in '{DB_PATH}'.")


if __name__ == "__main__":
    main()

