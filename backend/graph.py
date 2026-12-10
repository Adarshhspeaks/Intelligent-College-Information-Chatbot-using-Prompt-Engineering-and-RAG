"""
backend/graph.py - Version 4 Agentic RAG using LangGraph
---------------------------------------------------------
Implements an agentic StateGraph workflow for GIFT Autonomous College inquiries:

Workflow Nodes:
1. classify: Combines intent classification (greeting | off_topic | college)
   and query reformulation (Hinglish/vague -> clean English query) in ONE LLM call returning JSON.
2. retrieve: Queries ChromaDB vector store with BOTH original question and rewritten query,
   merging and deduplicating chunks to keep top 8 by score.
3. grade: Checks top retrieval similarity score.
   - First attempt: If score >= HIGH_CONFIDENCE_THRESHOLD (0.55), fast-path approves without LLM call.
     Borderline (0.25 <= score < 0.55) runs LLM grader (answer yes if chunks contain ANY requested facts, even partially).
     Score < 0.25 triggers rewrite. LLM grader only triggers rewrite, never final fallback.
   - Post-retry: Fallback only if best score < 0.35. If best score >= 0.35, always proceed to generate.
4. rewrite: Reformulates the query preserving user key terms exactly if grading failed and retries < 1.
5. generate: Synthesizes a grounded plain-text response reusing the v3 grounded prompt.
6. fallback: Returns standardized college office contact details when context is ungrounded.

Conditional Edges:
- greeting / off_topic -> Direct brief reply with no sources (no retrieval needed).
- grade=no and retries < 1 -> rewrite -> retrieve again.
- Post-retry (retries >= 1): score >= 0.35 -> generate; score < 0.35 -> fallback.

Viva / Architecture Note:
- Uses StateGraph without heavy LangChain abstractions.
- Directly reuses backend/llm.py wrapper and retrieve() from retrieve.py.
- Guaranteed plain text answers (all markdown stripped).
"""

import sys
import re
import json
import time
from pathlib import Path
from typing import TypedDict, List, Dict, Any, Optional

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.llm import get_llm, BaseLLM
from backend.prompts import build_prompt

# ==============================================================================
# Tunable Constants
# ==============================================================================
# Retrieval score threshold above which documents are considered relevant
# without an expensive LLM grading call (first attempt fast-path).
HIGH_CONFIDENCE_THRESHOLD: float = 0.55

# Retrieval score threshold below which documents trigger rewrite on first attempt.
LOW_CONFIDENCE_THRESHOLD: float = 0.25

# Retrieval score threshold after retry below which the pipeline falls back.
# If best score >= 0.35 after retry, always proceed to generate.
POST_RETRY_FALLBACK_THRESHOLD: float = 0.35

# Standardized fallback message when ungrounded / retries exhausted
FALLBACK_ANSWER: str = "I do not know, contact the college office at info@gift.edu.in or +917873008163."


# ==============================================================================
# Graph State Definition
# ==============================================================================
class GraphState(TypedDict, total=False):
    question: str
    history: List[Dict[str, str]]
    rewritten_query: str
    classification: str     # "greeting" | "off_topic" | "college"
    reply: str
    documents: List[Dict[str, Any]]
    grade: str              # "yes" | "no"
    retry_count: int
    answer: str
    sources: List[Dict[str, Any]]
    llm_calls: int
    top_score: float


# ==============================================================================
# Plain Text Sanitizer (No Markdown)
# ==============================================================================
def clean_plain_text(text: str) -> str:
    """
    Strips markdown formatting (bold, italic, headers, code fences, bullet stars)
    to guarantee a clean plain-text response.
    """
    if not text:
        return ""
    # Strip markdown code blocks
    text = re.sub(r"```[a-zA-Z]*\n?", "", text)
    text = re.sub(r"```", "", text)
    # Strip headers like # Header or ### Subheader
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Strip bold / italic markers (**text**, *text*, __text__)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"__([^_]+)__", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    # Replace markdown bullet points (* or +) with simple plain dash
    text = re.sub(r"^\s*[\*\+]\s+", "- ", text, flags=re.MULTILINE)
    # Convert markdown links [Text](URL) -> Text (URL)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    return text.strip()


# ==============================================================================
# Refusal & Source Sanitizers
# ==============================================================================
def is_refusal_or_fallback(text: str) -> bool:
    """
    Detects whether the generated text represents a fallback message
    or an LLM refusal acknowledging lack of information.
    """
    if not text:
        return True

    t_lower = text.strip().lower()

    if FALLBACK_ANSWER.lower() in t_lower:
        return True

    refusal_patterns = [
        r"\bi\s*(?:do\s*not|don'?t)\s*know\b",
        r"\bwe\s*(?:do\s*not|don'?t)\s*know\b",
        r"\bnot\s+(?:found|available|mentioned|provided|specified)\s+in\s+the\s+(?:provided\s+)?context\b",
        r"\bcontext\s+does\s+not\s+(?:contain|mention|provide|have|state)\b",
        r"\bno\s+information\s+(?:is\s+)?(?:available|provided|found|given)\b",
        r"\bcannot\s+(?:find|answer|determine|verify)\b.*?\b(?:context|records|documents)\b",
        r"\bunable\s+to\s+(?:find|answer|locate|determine)\b",
        r"\bdo\s*not\s*have\s+(?:the\s+)?information\b",
        r"\bnot\s+stated\s+in\s+the\s+(?:provided\s+)?context\b",
    ]
    for pattern in refusal_patterns:
        if re.search(pattern, t_lower):
            return True

    # Detect redirection to college contact due to missing information
    if ("info@gift.edu.in" in t_lower or "7873008163" in t_lower):
        negative_words = ["not", "no", "unable", "cannot", "lack", "missing", "unspecified", "unavailable"]
        if any(w in t_lower for w in negative_words):
            return True

    return False


def strip_source_lines(text: str) -> str:
    """
    Drops any 'Source:' or 'Sources:' line (including markdown bold like **Source:**)
    and any attached URL lines from the answer text.
    """
    if not text:
        return ""

    lines = text.splitlines()
    cleaned_lines = []
    skip_next_url = False

    for line in lines:
        stripped = line.strip()
        # Case 1: Line begins with Source: or Sources: (with optional markdown bold)
        if re.match(r"^(?:\*\*)?sources?\s*:\s*(?:\*\*)?", stripped, re.IGNORECASE):
            skip_next_url = True
            continue

        # Case 2: If previous line was Source: and this line is just a URL or bracket citation
        if skip_next_url:
            if re.match(r"^https?://\S+", stripped) or re.match(r"^\[.*?\]", stripped) or not stripped:
                continue
            skip_next_url = False

        # Case 3: Inline 'Source: ...' at the end of a line
        inline_stripped = re.sub(
            r"\s*(?:\*\*)?sources?\s*:\s*(?:\*\*)?\s*(?:https?://\S+|\[.*?\]|\S+.*)?$",
            "",
            line,
            flags=re.IGNORECASE,
        ).rstrip()
        if inline_stripped:
            cleaned_lines.append(inline_stripped)

    return "\n".join(cleaned_lines).strip()


# ==============================================================================
# Helper to invoke the active LLM wrapper
# ==============================================================================
def _call_llm(
    llm: BaseLLM,
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.2,
) -> str:
    """Invokes the existing llm.py wrapper."""
    return llm.generate(
        prompt=prompt,
        system_instruction=system_instruction,
        temperature=temperature,
    )


# ==============================================================================
# Node 1: Classify Intent & Rewrite Query in ONE LLM Call
# ==============================================================================
CLASSIFY_REWRITE_SYSTEM = """You are an intelligent input classifier and query optimizer for GIFT Autonomous College (Bhubaneswar, Odisha).
Analyze the student query (which may be in English, casual slang, or Hinglish) and perform two tasks:

1. CLASSIFY the intent into exactly ONE category:
   - "greeting": Polite pleasantries, greetings, farewells, or gratitude (e.g. "hi", "hello", "hey", "namaste", "thanks", "bye").
   - "off_topic": Inquiries completely unrelated to GIFT Autonomous (e.g. general coding, movies, sports, recipes, world history).
   - "college": Any inquiry seeking information about GIFT Autonomous (courses, B.Tech, M.Tech, MBA, MCA, admissions, fees, hostel, mess, cutoffs, placements, faculty, rules, contact info, etc.).

2. REWRITE / FORMULATE:
   - For "college": Translate any Hinglish or casual phrasing into a clear, concise, standalone English search query optimized for vector database retrieval.
     CRITICAL REQUIREMENT: The rewritten query MUST preserve the user's key terms exactly (course names, "credit card", "non-credit card", amounts, names) and must not add assumptions or new topics.
     Examples:
       * "btech cse ki fees kitni hai" -> "What is the annual tuition fee for B.Tech Computer Science and Engineering at GIFT Autonomous?"
       * "mess food review" -> "What are the hostel and mess food facilities at GIFT Autonomous?"
       * "placement kaisa hai" -> "What are the campus placement statistics and salary packages at GIFT Autonomous?"
       * "What is the fee for MCA at GIFT for non-credit card versus credit card students?" -> "What is the fee for MCA at GIFT for non-credit card versus credit card students?"
   - For "greeting": Provide a short, polite plain-text greeting introducing yourself as the GIFT Autonomous info assistant.
   - For "off_topic": Provide a short plain-text response stating you only answer GIFT Autonomous college queries and suggest contacting info@gift.edu.in.

Return ONLY a single valid JSON object with NO markdown fences, matching this schema:
{"classification": "greeting"|"off_topic"|"college", "rewritten_query": "<English search query>", "reply": "<plain text message if greeting or off_topic, else empty string>"}"""


def classify_node(state: GraphState, llm: BaseLLM) -> GraphState:
    t0 = time.perf_counter()
    q = state.get("question", "").strip()

    # Fast-path obvious greetings, gratitude, and farewells without an LLM call
    from backend.rag import check_small_talk
    small_talk_reply = check_small_talk(q)
    if small_talk_reply:
        t_elapsed = time.perf_counter() - t0
        print(
            f"[LangGraph Node: classify] Time: {t_elapsed:.3f}s | LLM Calls: 0 | "
            f"Classification: 'greeting' (small-talk fast-path)"
        )
        state["classification"] = "greeting"
        state["rewritten_query"] = q
        state["reply"] = small_talk_reply
        state["answer"] = small_talk_reply
        state["sources"] = []
        state["llm_calls"] = state.get("llm_calls", 0)
        return state

    history = state.get("history") or []
    history_block = ""
    if history:
        recent = "\n".join(f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}" for m in history[-4:])
        history_block = f"Recent Conversation:\n{recent}\n\n"

    prompt = f"{history_block}Student Query: {q}\n\nReturn JSON:"
    raw_response = _call_llm(llm, prompt=prompt, system_instruction=CLASSIFY_REWRITE_SYSTEM, temperature=0.1)
    llm_calls = state.get("llm_calls", 0) + 1

    # Clean JSON output
    cleaned_json = raw_response.strip()
    cleaned_json = re.sub(r"^```(?:json)?\s*", "", cleaned_json, flags=re.IGNORECASE)
    cleaned_json = re.sub(r"\s*```$", "", cleaned_json)

    try:
        parsed = json.loads(cleaned_json)
        classification = parsed.get("classification", "college").strip().lower()
        rewritten = parsed.get("rewritten_query", q).strip() or q
        reply = clean_plain_text(parsed.get("reply", ""))
    except Exception as parse_err:
        print(f"[Graph classify Node Warning] Failed to parse JSON: {parse_err}. Raw: {raw_response[:80]}")
        # Robust fallback
        from backend.rag import check_small_talk
        st = check_small_talk(q)
        if st:
            classification = "greeting"
            rewritten = q
            reply = st
        else:
            classification = "college"
            rewritten = q
            reply = ""

    t_elapsed = time.perf_counter() - t0
    print(
        f"[LangGraph Node: classify] Time: {t_elapsed:.3f}s | LLM Calls: 1 | "
        f"Classification: '{classification}' | Rewritten: '{rewritten}'"
    )

    state["classification"] = classification
    state["rewritten_query"] = rewritten
    state["reply"] = reply
    state["llm_calls"] = llm_calls

    if classification in {"greeting", "off_topic"}:
        state["answer"] = reply
        state["sources"] = []

    return state


# ==============================================================================
# Node 2: Retrieve Relevant College Documents
# ==============================================================================
def retrieve_node(state: GraphState) -> GraphState:
    t0 = time.perf_counter()
    from backend.rag import get_retrieved_chunks

    orig_q = (state.get("question") or "").strip()
    rewritten_q = (state.get("rewritten_query") or "").strip()

    # Search with BOTH the original question and the rewritten query (in parallel when distinct)
    if orig_q and rewritten_q and rewritten_q.lower() != orig_q.lower():
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_orig = pool.submit(get_retrieved_chunks, orig_q, 8)
            f_rewritten = pool.submit(get_retrieved_chunks, rewritten_q, 8)
            chunks_orig = f_orig.result()
            chunks_rewritten = f_rewritten.result()
    else:
        chunks_orig = get_retrieved_chunks(orig_q, k=8) if orig_q else []
        chunks_rewritten = []

    # Merge the chunks, deduplicate, and keep the top 8 by score
    merged: Dict[str, Dict[str, Any]] = {}
    for c in chunks_orig + chunks_rewritten:
        key = c.get("text", "").strip()
        if not key:
            continue
        # Keep chunk entry with higher similarity score if duplicate
        if key not in merged or c.get("score", 0.0) > merged[key].get("score", 0.0):
            merged[key] = c

    # Sort descending by score and keep top 8
    chunks = sorted(merged.values(), key=lambda x: x.get("score", 0.0), reverse=True)[:8]
    t_elapsed = time.perf_counter() - t0

    best_score = max([d.get("score", 0.0) for d in chunks], default=0.0)
    print(
        f"[LangGraph Node: retrieve] Time: {t_elapsed:.3f}s | LLM Calls: 0 | "
        f"Retrieved: {len(chunks)} chunks (from {len(chunks_orig)} orig + {len(chunks_rewritten)} rewritten) | "
        f"Top Similarity Score: {best_score:.3f}"
    )

    state["documents"] = chunks
    state["top_score"] = best_score
    return state


# ==============================================================================
# Node 3: Grade Document Relevance
# ==============================================================================
GRADE_SYSTEM = """You are an academic grader evaluating whether retrieved college documents are relevant to a student's query.
Answer yes if the chunks contain ANY of the requested facts, even partially; answer no only if they are clearly about a different topic.
Respond ONLY with 'yes' or 'no'."""


def grade_node(state: GraphState, llm: BaseLLM) -> GraphState:
    t0 = time.perf_counter()
    docs = state.get("documents", [])
    best_score = max([d.get("score", 0.0) for d in docs], default=0.0)
    llm_calls = state.get("llm_calls", 0)
    retries = state.get("retry_count", 0)

    # 1. Post-retry evaluation (retries >= 1):
    # Fallback ONLY if the best score after the retry is below 0.35.
    # If the best score is >= 0.35 after the retry, ALWAYS proceed to generate
    # with the grounded v3 prompt. The LLM grader may only trigger a rewrite,
    # never a final fallback on its own.
    if retries >= 1:
        if best_score >= POST_RETRY_FALLBACK_THRESHOLD:
            grade = "yes"
            reason = f"Post-retry score {best_score:.3f} >= threshold {POST_RETRY_FALLBACK_THRESHOLD} -> ALWAYS proceed to generate"
        else:
            grade = "no"
            reason = f"Post-retry score {best_score:.3f} < threshold {POST_RETRY_FALLBACK_THRESHOLD} -> fallback"

        t_elapsed = time.perf_counter() - t0
        print(
            f"[LangGraph Node: grade] Time: {t_elapsed:.3f}s | LLM Calls: 0 | "
            f"Result: '{grade}' ({reason})"
        )
        state["grade"] = grade
        return state

    # 2. First attempt (retries == 0):
    # Fast-Path at score >= HIGH_CONFIDENCE_THRESHOLD (0.55) without LLM call
    if best_score >= HIGH_CONFIDENCE_THRESHOLD:
        grade = "yes"
        t_elapsed = time.perf_counter() - t0
        print(
            f"[LangGraph Node: grade] Time: {t_elapsed:.3f}s | LLM Calls: 0 | "
            f"Result: 'yes' (Fast-path attempt 1: score {best_score:.3f} >= threshold {HIGH_CONFIDENCE_THRESHOLD})"
        )
        state["grade"] = grade
        return state

    # 3. If no documents or score below low confidence threshold (< 0.25), trigger rewrite directly
    if not docs or best_score < LOW_CONFIDENCE_THRESHOLD:
        grade = "no"
        t_elapsed = time.perf_counter() - t0
        print(
            f"[LangGraph Node: grade] Time: {t_elapsed:.3f}s | LLM Calls: 0 | "
            f"Result: 'no' (Low score {best_score:.3f} < threshold {LOW_CONFIDENCE_THRESHOLD} -> trigger rewrite)"
        )
        state["grade"] = grade
        return state

    # 4. LLM Grader (borderline scores 0.25 <= score < 0.55 on first attempt):
    # The LLM grader may only trigger a rewrite, never a final fallback on its own.
    llm_calls += 1
    query = state.get("question") or state.get("rewritten_query") or ""
    context_snippets = "\n---\n".join([f"[{i+1}] {d.get('text', '')[:600]}" for i, d in enumerate(docs[:8])])
    prompt = (
        f"User Query: {query}\n\n"
        f"Retrieved Context:\n{context_snippets}\n\n"
        f"Answer yes if the chunks contain ANY of the requested facts, even partially; "
        f"answer no only if they are clearly about a different topic. (yes/no):"
    )

    grade_resp = _call_llm(llm, prompt=prompt, system_instruction=GRADE_SYSTEM, temperature=0.0)
    grade = "yes" if "yes" in grade_resp.lower() else "no"

    t_elapsed = time.perf_counter() - t0
    print(
        f"[LangGraph Node: grade] Time: {t_elapsed:.3f}s | LLM Calls: 1 | "
        f"Result: '{grade}' (First attempt score {best_score:.3f} evaluated by LLM grader -> {'generate' if grade == 'yes' else 'rewrite'})"
    )

    state["grade"] = grade
    state["llm_calls"] = llm_calls
    return state


# ==============================================================================
# Node 4: Query Reformulation / Rewrite Node
# ==============================================================================
REWRITE_SYSTEM = """You are a query reformulation assistant for GIFT Autonomous college vector retrieval.
The previous search query did not return sufficiently relevant documents from the college database.
Reformulate the student query into an alternative, specific English search query using official college keywords, departmental names, or related academic terminology.
CRITICAL: The rewritten query MUST preserve the user's key terms exactly (course names, "credit card", "non-credit card", amounts, names) and must not add assumptions or new topics.
Output ONLY the rewritten search query with NO quotes, markdown, or explanations."""


def rewrite_node(state: GraphState, llm: BaseLLM) -> GraphState:
    t0 = time.perf_counter()
    orig_q = state.get("question") or ""
    current_query = state.get("rewritten_query") or orig_q
    prompt = (
        f"Original User Question: {orig_q}\n"
        f"Previous Search Query: {current_query}\n\n"
        f"Provide an alternative search query. The rewritten query MUST preserve the user's key terms exactly "
        f"(course names, 'credit card', 'non-credit card', amounts, names) and must not add assumptions or new topics:"
    )

    new_query = _call_llm(llm, prompt=prompt, system_instruction=REWRITE_SYSTEM, temperature=0.2)
    new_query = clean_plain_text(new_query)
    llm_calls = state.get("llm_calls", 0) + 1

    retries = state.get("retry_count", 0) + 1
    t_elapsed = time.perf_counter() - t0
    print(
        f"[LangGraph Node: rewrite] Time: {t_elapsed:.3f}s | LLM Calls: 1 | "
        f"Retry #{retries} | Reformulated Query: '{new_query}'"
    )

    state["rewritten_query"] = new_query
    state["retry_count"] = retries
    state["llm_calls"] = llm_calls
    return state


# ==============================================================================
# Node 5: Generate Grounded Answer (Reusing v3 prompt, Plain text only)
# ==============================================================================
def generate_node(state: GraphState, llm: BaseLLM) -> GraphState:
    t0 = time.perf_counter()
    q = state.get("question", "")
    docs = state.get("documents", [])

    # Reuse v3 grounded prompt template
    system_inst, user_prompt = build_prompt(question=q, context_chunks=docs, version="v3")

    # Enforce strict plain text instruction
    system_inst += " Ensure the response is in pure plain text with absolutely no markdown formatting (no **, no #, no bullet stars)."

    raw_answer = _call_llm(llm, prompt=user_prompt, system_instruction=system_inst, temperature=0.2)
    clean_ans = clean_plain_text(raw_answer)
    llm_calls = state.get("llm_calls", 0) + 1

    # Extract deduplicated sources list
    sources: List[Dict[str, Any]] = []
    seen = set()
    for d in docs:
        src = d.get("source", "")
        if src and src not in seen:
            seen.add(src)
            sources.append({
                "source": src,
                "title": d.get("title", "College Info"),
                "score": d.get("score", 0.0),
            })

    # Requirement 2: in v3 and v4, remove any "Source:" line the LLM writes,
    # then append "Source: <url>" built from the retrieved chunk metadata (top 1-2 unique URLs),
    # only when the answer is not a refusal. Never show a URL the retriever did not return.
    clean_ans = strip_source_lines(clean_ans)

    if is_refusal_or_fallback(clean_ans):
        sources = []
    else:
        unique_urls = [s["source"] for s in sources if s.get("source")][:2]
        if unique_urls:
            clean_ans = f"{clean_ans}\n\nSource: {', '.join(unique_urls)}"

    t_elapsed = time.perf_counter() - t0
    print(
        f"[LangGraph Node: generate] Time: {t_elapsed:.3f}s | LLM Calls: 1 | "
        f"Generated {len(clean_ans)} chars | Sources: {len(sources)}"
    )

    state["answer"] = clean_ans
    state["sources"] = sources
    state["llm_calls"] = llm_calls
    return state


# ==============================================================================
# Node 6: Fallback Response (Ungrounded queries / Retries exhausted)
# ==============================================================================
def fallback_node(state: GraphState) -> GraphState:
    t0 = time.perf_counter()
    ans = strip_source_lines(FALLBACK_ANSWER)
    t_elapsed = time.perf_counter() - t0
    print(
        f"[LangGraph Node: fallback] Time: {t_elapsed:.3f}s | LLM Calls: 0 | "
        f"Answer: '{ans}'"
    )

    state["answer"] = ans
    state["sources"] = []
    return state


# ==============================================================================
# Conditional Routing Functions
# ==============================================================================
def route_classify(state: GraphState) -> str:
    c = state.get("classification", "college").lower()
    if c in {"greeting", "off_topic"}:
        return "direct"
    return "college"


def route_grade(state: GraphState) -> str:
    retries = state.get("retry_count", 0)
    docs = state.get("documents", [])
    best_score = max([d.get("score", 0.0) for d in docs], default=0.0)

    # After retry (retries >= 1):
    # Fallback ONLY if the best score after retry is below 0.35.
    # If best score >= 0.35 after retry, ALWAYS proceed to generate.
    if retries >= 1:
        if best_score >= POST_RETRY_FALLBACK_THRESHOLD:
            return "generate"
        return "fallback"

    # First attempt (retries == 0):
    # The LLM grader may only trigger a rewrite, never a final fallback on its own.
    grade = state.get("grade", "no").lower()
    if grade == "yes":
        return "generate"
    return "rewrite"


# ==============================================================================
# Graph Engine: LangGraph StateGraph with Pure-Python Fallback
# ==============================================================================
try:
    from langgraph.graph import StateGraph, END, START
    _LANGGRAPH_AVAILABLE = True
except ImportError:
    _LANGGRAPH_AVAILABLE = False
    START = "__start__"
    END = "__end__"


class SimpleStateGraph:
    """
    Lightweight, robust fallback executor matching LangGraph StateGraph API
    in case the `langgraph` package has not yet been installed by pip.
    """
    def __init__(self, state_schema):
        self.state_schema = state_schema
        self.nodes = {}
        self.edges = {}
        self.conditional_edges = {}

    def add_node(self, name: str, func):
        self.nodes[name] = func

    def add_edge(self, from_node: str, to_node: str):
        self.edges[from_node] = to_node

    def add_conditional_edges(self, from_node: str, router_func, path_map: Dict[str, str]):
        self.conditional_edges[from_node] = (router_func, path_map)

    def compile(self):
        return self

    def invoke(self, initial_state: Dict[str, Any]) -> Dict[str, Any]:
        state = dict(initial_state)
        current = self.edges.get(START, "classify")

        while current != END:
            func = self.nodes.get(current)
            if not func:
                break
            state = func(state)

            if current in self.conditional_edges:
                router_func, path_map = self.conditional_edges[current]
                route_key = router_func(state)
                current = path_map.get(route_key, END)
            elif current in self.edges:
                current = self.edges[current]
            else:
                break

        return state


def build_agent_graph(llm: BaseLLM):
    """Constructs and compiles the StateGraph workflow."""
    if _LANGGRAPH_AVAILABLE:
        builder = StateGraph(GraphState)
    else:
        builder = SimpleStateGraph(GraphState)

    # Bind active LLM to node functions
    builder.add_node("classify", lambda s: classify_node(s, llm))
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade", lambda s: grade_node(s, llm))
    builder.add_node("rewrite", lambda s: rewrite_node(s, llm))
    builder.add_node("generate", lambda s: generate_node(s, llm))
    builder.add_node("fallback", fallback_node)

    # Flow connections
    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        route_classify,
        {
            "direct": END,
            "college": "retrieve",
        }
    )
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade",
        route_grade,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "fallback": "fallback",
        }
    )
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("generate", END)
    builder.add_edge("fallback", END)

    return builder.compile()


# ==============================================================================
# Public Entrypoint: run_graph()
# ==============================================================================
def run_graph(
    question: str,
    provider: str = "gemini",
    llm_instance: Optional[BaseLLM] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Executes the v4 Agentic RAG pipeline.

    :param question: Student query.
    :param provider: "gemini" or "mock".
    :param llm_instance: Optional BaseLLM instance.
    :return: Dict matching v3 interface {answer, sources, latency, version, question}
    """
    t_start = time.perf_counter()
    llm = llm_instance or get_llm(provider=provider)

    app = build_agent_graph(llm)

    initial_state: GraphState = {
        "question": question,
        "history": history or [],
        "rewritten_query": "",
        "classification": "college",
        "reply": "",
        "documents": [],
        "grade": "no",
        "retry_count": 0,
        "answer": "",
        "sources": [],
        "llm_calls": 0,
    }

    final_state = app.invoke(initial_state)
    total_latency = round(time.perf_counter() - t_start, 3)

    ans = clean_plain_text(final_state.get("answer") or FALLBACK_ANSWER)
    sources = final_state.get("sources", [])
    llm_calls = final_state.get("llm_calls", 0)
    retries = final_state.get("retry_count", 0)
    docs = final_state.get("documents", [])
    top_score = round(final_state.get("top_score", max([d.get("score", 0.0) for d in docs], default=0.0)), 4)

    # Requirement 2: If the final answer is the fallback or refusal,
    # return sources: [] and drop any "Source:" line from the answer text.
    if is_refusal_or_fallback(ans):
        ans = strip_source_lines(ans)
        sources = []

    print(
        f"[LangGraph Latency Summary] Query: '{question[:45]}' (v4) -> "
        f"Total: {total_latency:.3f}s | LLM Calls: {llm_calls} | Retries: {retries} | Top Score: {top_score} | "
        f"Classification: {final_state.get('classification')} | Grade: {final_state.get('grade')}"
    )

    return {
        "answer": ans,
        "sources": sources,
        "latency": total_latency,
        "version": "v4",
        "question": question,
        "llm_calls": llm_calls,
        "retries": retries,
        "top_score": top_score,
    }


if __name__ == "__main__":
    print("Testing v4 Agentic RAG graph pipeline...")
    test_queries = [
        "hi",
        "tell me a joke about cats",
        "btech fees kitni hai",
        "What is the eligibility for working professionals?",
    ]
    for q in test_queries:
        print(f"\n{'='*20} Testing Query: '{q}' {'='*20}")
        out = run_graph(q, provider="gemini")
        print(f"Latency: {out['latency']}s")
        print(f"Sources: {[s['source'] for s in out['sources']]}")
        print(f"Answer:\n{out['answer']}\n")
