"""
inspect_retrieval.py
--------------------
Inspects retrieval performance for questions 8, 12, and 14 from evaluation/questions.json:
- Retrieves the top 10 chunks for each question (k=10)
- Prints rank, score, source title, and first 200 characters
- Evaluates keyword occurrences in each chunk:
    * Q8: regex r"attendance[^.]{0,80}80\s?%"
    * Q12: "Trilochan" AND "Qualification"
    * Q14: "1st week" AND "August"
- Reports at which rank the first chunk containing the target keyword(s) appears.
"""

import sys
import re
import json
from pathlib import Path

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from retrieve import retrieve


def inspect_retrieval():
    questions_file = ROOT_DIR / "evaluation" / "questions.json"
    if not questions_file.exists():
        print(f"[Error] {questions_file} not found.")
        return

    with open(questions_file, "r", encoding="utf-8") as f:
        questions = json.load(f)

    # Configured targets and their keyword rules
    targets = {
        8: {
            "name": "Q8",
            "rule": r'Regex: r"attendance[^.]{0,80}80\s?%"',
            "eval": lambda text: (
                bool(re.search(r"attendance[^.]{0,80}80\s?%", text, re.IGNORECASE)),
                f"regex match: {bool(re.search(r'attendance[^.]{0,80}80\s?%', text, re.IGNORECASE))}"
            )
        },
        12: {
            "name": "Q12",
            "rule": "Keywords: 'Trilochan' AND 'Qualification'",
            "eval": lambda text: (
                ("trilochan" in text.lower()) and ("qualification" in text.lower()),
                f"'Trilochan': {'trilochan' in text.lower()}, 'Qualification': {'qualification' in text.lower()}"
            )
        },
        14: {
            "name": "Q14",
            "rule": "Keywords: '1st week' AND 'August'",
            "eval": lambda text: (
                ("1st week" in text.lower()) and ("august" in text.lower()),
                f"'1st week': {'1st week' in text.lower()}, 'August': {'august' in text.lower()}"
            )
        }
    }

    target_items = [q for q in questions if q.get("id") in targets]
    target_items.sort(key=lambda q: q.get("id"))

    for item in target_items:
        q_id = item["id"]
        cfg = targets[q_id]
        question_text = item["question"]
        ground_truth = item.get("ground_truth", "")

        print("=" * 80)
        print(f"[{cfg['name']} - ID {q_id}] Question: {question_text}")
        print(f"Ground Truth: {ground_truth}")
        print(f"Evaluation Rule: {cfg['rule']}")
        print("=" * 80)

        chunks = retrieve(question_text, k=10)
        first_match_rank = None

        for rank, chunk in enumerate(chunks, 1):
            score = chunk.get("score", 0.0)
            title = chunk.get("title", "Unknown Title")
            source = chunk.get("source", "Unknown Source")
            text = chunk.get("text", "")
            first_200_chars = text[:200].replace("\n", " ").strip()

            is_match, status_str = cfg["eval"](text)
            status_tag = "[MATCH]" if is_match else "[NO MATCH]"

            if is_match and first_match_rank is None:
                first_match_rank = rank

            print(f"Rank {rank:2d} | Score: {score:.3f} | {status_tag} ({status_str})")
            print(f"  Source Title : {title}")
            print(f"  Source URL   : {source}")
            print(f"  First 200 Chars: {first_200_chars}...")
            print("-" * 80)

        if first_match_rank is not None:
            print(f"==> FIRST MATCH: Chunk at rank {first_match_rank} contains the target keyword(s).\n")
        else:
            print("==> FIRST MATCH: No chunk among top 10 contains the target keyword(s).\n")


if __name__ == "__main__":
    inspect_retrieval()
