"""
backend/rag.py - Retrieval-Augmented Generation Pipeline
--------------------------------------------------------
Coordinates the entire RAG cycle:
1. Receives the user question and desired prompt version (v1, v2, v3).
2. For v2 & v3: Queries the ChromaDB vector database using `retrieve(question, k=8)`.
   (v1 skips retrieval to demonstrate pure zero-shot LLM baseline).
3. Synthesizes retrieved context and question into the prompt via `build_prompt()`.
4. Executes LLM inference via the Gemini wrapper.
5. Measures end-to-end latency and returns formatted results with sources.

For viva explanation:
- Cosine Distance to Similarity: score = round(1 - distance, 3)
- Grounding: v3 strictly limits answers to retrieved chunks.
- Latency measurement: Captures the retrieval + generation duration in seconds.
"""

import sys
import re
import time
from pathlib import Path
from typing import Dict, Any, List, Optional

# Ensure project root is in sys.path so we can import `retrieve`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.llm import get_llm, BaseLLM
from backend.prompts import build_prompt

# ==============================================================================
# Model & Retriever Singletons (Loaded ONCE at startup, not per request)
# ==============================================================================
_RETRIEVER_FUNC = None
_CACHED_LLM_INSTANCES: Dict[str, BaseLLM] = {}
_IS_INITIALIZED = False

# In-memory TTL/LRU cache for repeated FAQ queries (saves Gemini quota & cuts latency)
_RESPONSE_CACHE: Dict[tuple, tuple] = {}
_CACHE_TTL_SECONDS = 600  # 10 minutes
_CACHE_MAX_SIZE = 128


def init_rag_pipeline(provider: str = "gemini"):
    """
    Load models and Chroma client ONCE at startup.
    Pre-warms the SentenceTransformer embedding model and LLM connection
    so all subsequent request latencies stay well under 5 seconds.
    """
    global _RETRIEVER_FUNC, _CACHED_LLM_INSTANCES, _IS_INITIALIZED
    if _IS_INITIALIZED:
        return

    print("[Startup] Pre-loading ONNX embedding model, ChromaDB collection, and LLM...")
    t0 = time.perf_counter()
    try:
        from retrieve import retrieve, _ef, _col
        _RETRIEVER_FUNC = retrieve
        # Warm up ONNX embedding model once so weights/session are in RAM
        _ef(["system startup warmup"])
        t_embed = time.perf_counter() - t0
        print(f"[Startup] ONNX Embedding Model & ChromaDB ready in {t_embed:.2f}s")
    except Exception as e:
        print(f"[Startup Warning] Could not preload ChromaDB/retriever: {e}")

    # Pre-instantiate LLM singleton with warm connection
    t1 = time.perf_counter()
    try:
        if provider not in _CACHED_LLM_INSTANCES:
            _CACHED_LLM_INSTANCES[provider] = get_llm(provider=provider)
        print(f"[Startup] LLM client ({provider}) ready in {time.perf_counter() - t1:.2f}s")
    except Exception as e:
        print(f"[Startup Warning] Could not preload LLM: {e}")

    _IS_INITIALIZED = True
    print("[Startup] RAG pipeline fully initialized!")


def get_retrieved_chunks(question: str, k: int = 8) -> List[Dict[str, Any]]:
    """
    Retrieve top-k relevant chunks from ChromaDB using cached retriever.
    Safely handles scenarios where database is empty or not yet populated.
    """
    global _RETRIEVER_FUNC
    try:
        if _RETRIEVER_FUNC is None:
            from retrieve import retrieve
            _RETRIEVER_FUNC = retrieve
        chunks = _RETRIEVER_FUNC(question, k=k)
        return chunks or []
    except Exception as e:
        print(f"[RAG Retrieval Warning] Could not retrieve from ChromaDB: {e}")
        return []


def check_small_talk(text: str) -> Optional[str]:
    """
    Detects polite greetings, gratitude, and small talk phrases.
    Returns a brief official response without sources if matched, else None.
    """
    cleaned = "".join(c.lower() for c in text if c.isalnum() or c.isspace()).strip()
    if not cleaned:
        return "Hello! How can I help you with information about GIFT Autonomous, Bhubaneswar today?"

    greetings = {
        "hi", "hello", "hey", "hola", "namaste", "greetings",
        "hi there", "hello there", "hey there",
        "good morning", "good afternoon", "good evening",
    }
    gratitude = {
        "thanks", "thank you", "thank u", "thx", "appreciate it",
        "thank you so much", "thanks a lot", "many thanks",
    }
    farewells = {
        "bye", "goodbye", "see you", "see ya", "cya", "have a nice day", "have a good day",
    }

    if cleaned in greetings:
        return "Hello! How can I help you with information about GIFT Autonomous, Bhubaneswar today?"

    if cleaned in gratitude:
        return "You're welcome! Feel free to ask if you have any questions about GIFT Autonomous."

    if cleaned in farewells:
        return "Goodbye! Have a great day ahead, and feel free to reach out anytime for college information."

    return None


def _get_cached_llm(provider: str = "gemini", llm_instance: Optional[BaseLLM] = None) -> BaseLLM:
    """Return provided LLM instance or reuse the pre-warmed singleton for `provider`."""
    if llm_instance is not None:
        return llm_instance
    if provider not in _CACHED_LLM_INSTANCES:
        _CACHED_LLM_INSTANCES[provider] = get_llm(provider=provider)
    return _CACHED_LLM_INSTANCES[provider]


def answer(
    question: str,
    version: str = "v3",
    provider: str = "gemini",
    llm_instance: Optional[BaseLLM] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Executes the RAG pipeline.

    :param question: The student/user query.
    :param version: "v1" (zero-shot), "v2" (few-shot RAG), or "v3" (grounded RAG).
    :param provider: LLM provider name ("gemini" or "mock").
    :param llm_instance: Optional pre-instantiated LLM instance.
    :return: Dict with {answer, sources, latency, version, question}
    """
    start_time = time.perf_counter()
    v_norm = version.lower().strip()
    if v_norm not in {"v1", "v2", "v3", "v4"}:
        v_norm = "v3"

    # Check TTL cache when using default singleton LLM and no conversation history
    cache_key = None
    if llm_instance is None and not history:
        norm_q = " ".join(question.lower().split())
        cache_key = (v_norm, provider.lower().strip(), norm_q)
        cached = _RESPONSE_CACHE.get(cache_key)
        if cached is not None:
            cached_ts, cached_res = cached
            if time.time() - cached_ts < _CACHE_TTL_SECONDS:
                hit = dict(cached_res)
                hit["latency"] = round(time.perf_counter() - start_time, 3)
                return hit
            _RESPONSE_CACHE.pop(cache_key, None)

    # Version 4: Agentic RAG (LangGraph StateGraph Workflow)
    if v_norm == "v4":
        from backend.graph import run_graph
        llm = _get_cached_llm(provider=provider, llm_instance=llm_instance)
        res = run_graph(
            question=question,
            provider=provider,
            llm_instance=llm,
            history=history,
        )
        if cache_key is not None and res.get("answer"):
            if len(_RESPONSE_CACHE) >= _CACHE_MAX_SIZE:
                _RESPONSE_CACHE.pop(next(iter(_RESPONSE_CACHE)))
            _RESPONSE_CACHE[cache_key] = (time.time(), dict(res))
        return res

    # Step 0: Handle greetings/small talk in v3 before retrieval (brief reply, no sources)
    if v_norm == "v3":
        small_talk_reply = check_small_talk(question)
        if small_talk_reply:
            latency = round(time.perf_counter() - start_time, 3)
            print(
                f"[RAG Timing] Query: '{question}' ({v_norm}) -> Small talk handled in {latency:.3f}s "
                f"(Retrieval & LLM skipped)"
            )
            return {
                "answer": small_talk_reply,
                "sources": [],
                "latency": latency,
                "version": v_norm,
                "question": question,
            }

    # Step 1: Retrieval (skipped for v1 zero-shot baseline)
    t_retrieval_start = time.perf_counter()
    chunks = []
    if v_norm in {"v2", "v3"}:
        print(f"[RAG Step 1/3] Retrieving context chunks from vector DB for query: '{question}'...")
        chunks = get_retrieved_chunks(question, k=8)
    t_retrieval = time.perf_counter() - t_retrieval_start
    print(f"[RAG Step 1/3] Retrieval completed in {t_retrieval:.3f}s ({len(chunks)} chunks retrieved)")

    # Step 2: Prompt Engineering
    t_prompt_start = time.perf_counter()
    system_instruction, user_prompt = build_prompt(
        question=question,
        context_chunks=chunks,
        version=v_norm,
    )
    if history and v_norm in {"v2", "v3"}:
        recent = "\n".join(f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}" for m in history[-4:])
        user_prompt = f"Recent Conversation:\n{recent}\n\n{user_prompt}"
    t_prompt = time.perf_counter() - t_prompt_start
    print(f"[RAG Step 2/3] Prompt build ({v_norm}) completed in {t_prompt:.3f}s")

    # Step 3: LLM Generation (reuse pre-warmed singleton instance)
    t_llm_start = time.perf_counter()
    llm = _get_cached_llm(provider=provider, llm_instance=llm_instance)

    print(f"[RAG Step 3/3] Calling LLM ({provider}) for response generation...")
    raw_answer = llm.generate(
        prompt=user_prompt,
        system_instruction=system_instruction,
        temperature=0.2 if v_norm == "v3" else 0.4,
    )
    t_llm = time.perf_counter() - t_llm_start
    print(f"[RAG Step 3/3] LLM response received in {t_llm:.3f}s")

    # Step 4: Latency calculation
    latency = round(time.perf_counter() - start_time, 3)

    print(
        f"[RAG Latency Summary] Query: '{question[:40]}' ({v_norm}) -> Total: {latency:.3f}s | "
        f"Retrieval: {t_retrieval:.3f}s | Prompt Build: {t_prompt:.3f}s | LLM Generation: {t_llm:.3f}s"
    )

    # Step 5: Format sources list
    # Deduplicate sources while preserving top rank & titles
    sources: List[Dict[str, Any]] = []
    seen_sources = set()
    for chunk in chunks:
        src = chunk.get("source", "")
        if src and src not in seen_sources:
            seen_sources.add(src)
            sources.append({
                "source": src,
                "title": chunk.get("title", "College Info"),
                "score": chunk.get("score", 0.0),
            })

    from backend.graph import is_refusal_or_fallback, strip_source_lines

    # Requirement 4: v2 few-shot: make sure answers never start with "Assistant Answer:" (strip it in post-processing)
    if v_norm == "v2" and raw_answer:
        raw_answer = re.sub(r"^(?:\*\*)?Assistant\s+Answer:\s*(?:\*\*)?\s*", "", raw_answer.strip(), flags=re.IGNORECASE)

    # Refusal check: if answer is a refusal/fallback, return empty sources and strip source lines
    if is_refusal_or_fallback(raw_answer):
        raw_answer = strip_source_lines(raw_answer)
        sources = []
    elif v_norm == "v3":
        # Requirement 2: in v3 and v4, remove any "Source:" line the LLM writes,
        # then append "Source: <url>" built from the retrieved chunk metadata (top 1-2 unique URLs),
        # only when the answer is not a refusal. Never show a URL the retriever did not return.
        clean_text = strip_source_lines(raw_answer)
        unique_urls = [s["source"] for s in sources if s.get("source")][:2]
        if unique_urls:
            raw_answer = f"{clean_text}\n\nSource: {', '.join(unique_urls)}"
        else:
            raw_answer = clean_text

    result = {
        "answer": raw_answer,
        "sources": sources,
        "latency": latency,
        "version": v_norm,
        "question": question,
    }
    if cache_key is not None and result["answer"]:
        if len(_RESPONSE_CACHE) >= _CACHE_MAX_SIZE:
            _RESPONSE_CACHE.pop(next(iter(_RESPONSE_CACHE)))
        _RESPONSE_CACHE[cache_key] = (time.time(), dict(result))
    return result


if __name__ == "__main__":
    print("Testing RAG pipeline from terminal...")
    test_q = "What are the B.Tech admission eligibility criteria?"
    for ver in ["v1", "v2", "v3"]:
        print(f"\n{'='*20} Testing {ver.upper()} {'='*20}")
        res = answer(test_q, version=ver)
        print(f"Latency: {res['latency']}s")
        print(f"Sources: {[s['source'] for s in res['sources']]}")
        print(f"Answer:\n{res['answer']}\n")
