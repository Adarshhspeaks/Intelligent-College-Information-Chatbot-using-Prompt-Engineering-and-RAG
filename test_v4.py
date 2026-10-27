"""
test_v4.py - Verification script for Version 4 Agentic RAG (LangGraph)
Calls backend.rag.answer() with version="v4" for 4 designated queries.
Prints question, answer, source titles with scores, latency, and LLM call counts.
"""
import sys
from pathlib import Path

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.rag import answer, init_rag_pipeline

TEST_QUESTIONS = [
    "hi",
    "CSE fee kitni hai?",
    "mess food",
    "cricket score",
]


def run_tests():
    print("=" * 70)
    print("Running v4 Agentic RAG (LangGraph) 4-Question Test Suite")
    print("=" * 70)

    # Call init_rag_pipeline once at startup so embedding-model cold start is never counted in latency
    init_rag_pipeline(provider="gemini")

    for idx, question in enumerate(TEST_QUESTIONS, 1):
        print(f"\n--- [Test {idx}/4] Query: \"{question}\" ---")
        try:
            # Fresh invocation for each query
            result = answer(question, version="v4")

            ans = result.get("answer", "")
            latency = result.get("latency", 0.0)
            sources = result.get("sources", [])
            llm_calls = result.get("llm_calls", "N/A")
            retries = result.get("retries", 0)
            top_score = result.get("top_score", "N/A")

            print(f"Question   : {question}")
            print(f"Answer     : {ans}")
            
            # Print list of source titles with scores
            if sources:
                sources_str = ", ".join(
                    f"'{s.get('title') or s.get('source', 'Unknown')}' ({round(s.get('score', 0.0), 4) if isinstance(s.get('score'), (int, float)) else s.get('score')})"
                    for s in sources
                )
                print(f"Sources    : [{sources_str}]")
            else:
                print("Sources    : []")

            print(f"Latency    : {latency}s")
            print(f"LLM Calls  : {llm_calls}")
            print(f"Retries    : {retries}")
            print(f"Top Score  : {top_score}")

        except Exception as e:
            print(f"ERROR processing query \"{question}\": {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 70)
    print("Test Suite Complete.")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
