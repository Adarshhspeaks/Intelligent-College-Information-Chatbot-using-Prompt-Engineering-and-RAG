"""
backend/graph.py - Version 4 Agentic RAG using LangGraph
---------------------------------------------------------
Implements an agentic StateGraph workflow for GIFT Autonomous College inquiries:

Workflow Nodes:
1. classify: Combines intent classification (greeting | off_topic | college)
   and query reformulation (Hinglish/vague -> clean English query) in ONE LLM call returning JSON.
2. retrieve: Queries ChromaDB vector store using the reformulated query.
3. grade: Checks top retrieval similarity score first. If score >= HIGH_CONFIDENCE_THRESHOLD (0.45),
   approves without an LLM call. If borderline (0.20 <= score < 0.45), queries the LLM to grade relevance.
4. rewrite: Reformulates the query if grading failed and retries < 1.
5. generate: Synthesizes a grounded plain-text response reusing the v3 grounded prompt.
6. fallback: Returns standardized college office contact details when context is ungrounded.

Conditional Edges:
- greeting / off_topic -> Direct brief reply with no sources (no retrieval needed).
- grade=no and retries < 1 -> rewrite -> retrieve again.
- grade=no and retries >= 1 -> fallback.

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
# without an expensive LLM grading call.
HIGH_CONFIDENCE_THRESHOLD: float = 0.45

# Retrieval score threshold below which documents are rejected outright.
LOW_CONFIDENCE_THRESHOLD: float = 0.20

# Standardized fallback message when ungrounded / retries exhausted
FALLBACK_ANSWER: str = "I do not know, contact the college office at info@gift.edu.in or +917873008163."


# ==============================================================================
# Graph State Definition
# ==============================================================================
class GraphState(TypedDict, total=False):
    question: str
    rewritten_query: str
    classification: str     # "greeting" | "off_topic" | "college"
    reply: str
    documents: List[Dict[str, Any]]
    grade: str              # "yes" | "no"
    retry_count: int
    answer: str
    sources: List[Dict[str, Any]]
    llm_calls: int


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
     Examples:
       * "btech cse ki fees kitni hai" -> "What is the annual tuition fee for B.Tech Computer Science and Engineering at GIFT Autonomous?"
       * "mess food review" -> "What are the hostel and mess food facilities at GIFT Autonomous?"
       * "placement kaisa hai" -> "What are the campus placement statistics and salary packages at GIFT Autonomous?"
   - For "greeting": Provide a short, polite plain-text greeting introducing yourself as the GIFT Autonomous info assistant.
   - For "off_topic": Provide a short plain-text response stating you only answer GIFT Autonomous college queries and suggest contacting info@gift.edu.in.

Return ONLY a single valid JSON object with NO markdown fences, matching this schema:
{"classification": "greeting"|"off_topic"|"college", "rewritten_query": "<English search query>", "reply": "<plain text message if greeting or off_topic, else empty string>"}"""


def classify_node(state: GraphState, llm: BaseLLM) -> GraphState:
    t0 = time.perf_counter()
    q = state.get("question", "").strip()

    prompt = f"Student Query: {q}\n\nReturn JSON:"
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

    query = state.get("rewritten_query") or state.get("question") or ""
    chunks = get_retrieved_chunks(query, k=4)
    t_elapsed = time.perf_counter() - t0

    best_score = max([d.get("score", 0.0) for d in chunks], default=0.0)
    print(
        f"[LangGraph Node: retrieve] Time: {t_elapsed:.3f}s | LLM Calls: 0 | "
        f"Retrieved: {len(chunks)} chunks | Top Similarity Score: {best_score:.3f}"
    )

    state["documents"] = chunks
    return state


# ==============================================================================
# Node 3: Grade Document Relevance
# ==============================================================================
GRADE_SYSTEM = """You are an academic grader evaluating whether retrieved college documents are relevant to a student's query.
If the documents contain factual information or keywords directly relevant to answering the query, reply with 'yes'.
Otherwise, reply with 'no'.
Respond ONLY with 'yes' or 'no'."""


def grade_node(state: GraphState, llm: BaseLLM) -> GraphState:
    t0 = time.perf_counter()
    docs = state.get("documents", [])
    best_score = max([d.get("score", 0.0) for d in docs], default=0.0)
    llm_calls = state.get("llm_calls", 0)

    # 1. High Confidence Fast-Path (No LLM Call)
    if best_score >= HIGH_CONFIDENCE_THRESHOLD:
        grade = "yes"
        t_elapsed = time.perf_counter() - t0
        print(
            f"[LangGraph Node: grade] Time: {t_elapsed:.3f}s | LLM Calls: 0 | "
            f"Result: 'yes' (Fast-path: score {best_score:.3f} >= threshold {HIGH_CONFIDENCE_THRESHOLD})"
        )
        state["grade"] = grade
        return state

    # 2. Score below minimal threshold (Reject outright without LLM call)
    if best_score < LOW_CONFIDENCE_THRESHOLD or not docs:
        grade = "no"
        t_elapsed = time.perf_counter() - t0
        print(
            f"[LangGraph Node: grade] Time: {t_elapsed:.3f}s | LLM Calls: 0 | "
            f"Result: 'no' (Low score {best_score:.3f} < threshold {LOW_CONFIDENCE_THRESHOLD})"
        )
        state["grade"] = grade
        return state

    # 3. Borderline Case (Call LLM to grade relevance)
    llm_calls += 1
    query = state.get("rewritten_query") or state.get("question") or ""
    context_snippets = "\n---\n".join([d.get("text", "")[:300] for d in docs[:2]])
    prompt = f"User Query: {query}\n\nRetrieved Context:\n{context_snippets}\n\nIs this context relevant? (yes/no):"

    grade_resp = _call_llm(llm, prompt=prompt, system_instruction=GRADE_SYSTEM, temperature=0.0)
    grade = "yes" if "yes" in grade_resp.lower() else "no"

    t_elapsed = time.perf_counter() - t0
    print(
        f"[LangGraph Node: grade] Time: {t_elapsed:.3f}s | LLM Calls: 1 | "
        f"Result: '{grade}' (Borderline score {best_score:.3f} graded by LLM)"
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
Output ONLY the rewritten search query with NO quotes, markdown, or explanations."""


def rewrite_node(state: GraphState, llm: BaseLLM) -> GraphState:
    t0 = time.perf_counter()
    current_query = state.get("rewritten_query") or state.get("question") or ""
    prompt = f"Original Query: {current_query}\n\nProvide alternative search query:"

    new_query = _call_llm(llm, prompt=prompt, system_instruction=REWRITE_SYSTEM, temperature=0.3)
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
    t_elapsed = time.perf_counter() - t0
    print(
        f"[LangGraph Node: fallback] Time: {t_elapsed:.3f}s | LLM Calls: 0 | "
        f"Answer: '{FALLBACK_ANSWER}'"
    )

    state["answer"] = FALLBACK_ANSWER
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
    grade = state.get("grade", "no").lower()
    if grade == "yes":
        return "generate"

    # grade == "no"
    retries = state.get("retry_count", 0)
    if retries < 1:
        return "rewrite"
    return "fallback"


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

    print(
        f"[LangGraph Latency Summary] Query: '{question[:45]}' (v4) -> "
        f"Total: {total_latency:.3f}s | LLM Calls: {llm_calls} | "
        f"Classification: {final_state.get('classification')} | Grade: {final_state.get('grade')}"
    )

    return {
        "answer": ans,
        "sources": sources,
        "latency": total_latency,
        "version": "v4",
        "question": question,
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
