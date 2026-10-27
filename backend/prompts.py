"""
backend/prompts.py - Prompt Engineering Strategies for College RAG
-------------------------------------------------------------------
This module defines three distinct prompt engineering iterations:

1. Version 1 (v1) - Zero-Shot (No Context / Baseline):
   - Represents a traditional LLM without RAG.
   - The model must rely solely on its pre-trained parametric weights.
   - Viva insight: Prone to hallucinating college fees, cutoffs, and policies.

2. Version 2 (v2) - Few-Shot In-Context Learning RAG:
   - Injects retrieved context chunks into the prompt.
   - Provides 3 curated demonstration pairs (Fees, Eligibility, Important Dates).
   - Demonstrates In-Context Learning (ICL) to show the model how to extract facts
     and cite sources accurately.

3. Version 3 (v3) - Grounded RAG (Production / Guardrailed):
   - Implements strict system constraints to eradicate hallucinations.
   - Rules:
     * Answer ONLY from retrieved context.
     * Say "I do not know" and suggest contacting the college office if missing.
     * Never guess numbers, percentages, or dates.
     * Refuse off-topic questions (e.g. general trivia, coding, sports).
     * Output a concise answer followed by "Source: <URL>".
"""

from typing import List, Dict, Tuple, Optional

# ==============================================================================
# 1. System Prompts for Each Version
# ==============================================================================

V1_SYSTEM_PROMPT = (
    "You are a helpful college information assistant for GIFT Autonomous, Bhubaneswar. "
    "Answer the user's question directly based on your general knowledge. "
    "Do not cite any external documents."
)

V2_SYSTEM_PROMPT = (
    "You are an intelligent college information assistant for GIFT Autonomous, Bhubaneswar. "
    "You will be given context retrieved from the college website and database. "
    "Follow the style and extraction format shown in the few-shot examples below. "
    "Base your response strictly on the provided context."
)

# Strict Grounded RAG system prompt requested by specifications
V3_SYSTEM_PROMPT = (
    "You are the official info assistant for GIFT Autonomous, Bhubaneswar. "
    "Answer ONLY from the provided context. "
    "If the answer is not found in the context, say you do not know and suggest contacting the college office at info@gift.edu.in or +917873008163. "
    "Never guess numbers or dates. "
    "Refuse off-topic questions. "
    "Output a short answer followed by a 'Source:' line with the URL."
)

# Version 4 System Prompt (Agentic RAG - Plain text, grounded)
V4_SYSTEM_PROMPT = (
    "You are the official info assistant for GIFT Autonomous, Bhubaneswar. "
    "Answer ONLY from the provided context. "
    "If the answer is not found in the context, say you do not know and suggest contacting the college office at info@gift.edu.in or +917873008163. "
    "Never guess numbers or dates. "
    "Refuse off-topic questions. "
    "Provide your answer in pure PLAIN TEXT only without markdown formatting (no bold **, no headers #, no bullet stars *). "
    "Output a short plain text answer followed by 'Source: <URL>'."
)

# ==============================================================================
# 2. Few-Shot Demonstration Pairs (for v2) - Built ONLY from Ingested Chunks
# ==============================================================================

FEW_SHOT_EXAMPLES = """
--- Example 1: Academic Course Fees & Hostel Charges ---
Context:
[Document 1] (Source: https://top-autonomous-college-in-odisha.gift.edu.in/wp-content/uploads/2026/02/Fees-Scholarship-2026.pdf | Title: Fees Scholarship 2026)
Sl Course Branch Fees (Non-Credit card) Fees (Credit card) Merit Scholarship 1 B.Tech CSE 124000 124000 10% to 100% as per Scheme-A 2 B.Tech CSE (AI / AIML) 130000 130000 10% to 100% as per Scheme-A. Hostel Fees Per Semester 37,500. Transportation fees per Semester 8,500.

User Question: What is the tuition fee for B.Tech CSE and the semester hostel fee at GIFT?
Assistant Answer:
The tuition fee for B.Tech in Computer Science and Engineering (CSE) is Rs. 1,24,000 per year, and the hostel fee is Rs. 37,500 per semester.
Source: https://top-autonomous-college-in-odisha.gift.edu.in/wp-content/uploads/2026/02/Fees-Scholarship-2026.pdf

--- Example 2: Working Professionals Eligibility Guidelines ---
Context:
[Document 1] (Source: https://top-autonomous-college-in-odisha.gift.edu.in/eligibility-criteria/ | Title: Eligibility Criteria – GIFT Bhubaneswar)
Guidelines for Working Professionals in AICTE Approved Institutions for Diploma, UG and PG Courses in Engineering & Technology (w.e.f. A/Y 2024-25) Professionals working in Registered Industry / Organization (Central / State) / Private/ Public Limited Company / MSMEs located within 75 KM radial distance from the Institute. Minimum of ONE Year Full time / Regular working Experience. Qualification Same as candidates eligible for Lateral Entry to Second Year (As Specified in Approval Process Handbook published by AICTE from time to time)

User Question: What are the eligibility criteria for working professionals at GIFT Autonomous?
Assistant Answer:
Working professionals must be employed in a registered industry, organization, or MSME located within a 75 KM radial distance from the institute, hold at least one year of full-time regular work experience, and have qualifications matching the lateral entry criteria specified in the AICTE Approval Process Handbook.
Source: https://top-autonomous-college-in-odisha.gift.edu.in/eligibility-criteria/

--- Example 3: Accreditation & Institutional Awards ---
Context:
[Document 1] (Source: https://top-autonomous-college-in-odisha.gift.edu.in/ | Title: GIFT Bhubaneswar – NAAC A++ accredited Top Engineering College in Odisha)
accredited with an 'A++' grade by the National Assessment and Accreditation Council (NAAC). GIFT's commitment to innovation and research has been nationally recognized. The Ministry of Education, Government of India, ranked the institute 29th in the country... GIFT Autonomous College, Bhubaneswar was conferred with the most prestigious "Gandhi Award" for "Best Engineering College of Orissa State - 2021"

User Question: What is the NAAC accreditation grade and state award received by GIFT Autonomous?
Assistant Answer:
GIFT Autonomous College, Bhubaneswar is accredited with an 'A++' grade by NAAC (National Assessment and Accreditation Council) and was conferred with the Gandhi Award for "Best Engineering College of Orissa State - 2021".
Source: https://top-autonomous-college-in-odisha.gift.edu.in/
"""

# ==============================================================================
# 3. Context Formatter
# ==============================================================================

def format_context(chunks: Optional[List[Dict]]) -> str:
    """
    Format retrieved ChromaDB chunks into a clean context block.
    Each chunk contains: text, source (URL), title, score.
    """
    if not chunks:
        return "No relevant college documents found in the database."

    formatted_docs = []
    for i, c in enumerate(chunks, 1):
        source = c.get("source", "Unknown Source")
        title = c.get("title", "College Webpage")
        text = c.get("text", "").strip()
        formatted_docs.append(f"[Document {i}] (Source: {source} | Title: {title})\n{text}")

    return "\n\n".join(formatted_docs)


# ==============================================================================
# 4. Prompt Builder
# ==============================================================================

def build_prompt(
    question: str,
    context_chunks: Optional[List[Dict]] = None,
    version: str = "v3",
) -> Tuple[str, str]:
    """
    Constructs the system prompt and user prompt based on the chosen version.
    
    :param question: The user's college inquiry.
    :param context_chunks: Retrieved documents from ChromaDB (used in v2 and v3).
    :param version: "v1", "v2", or "v3".
    :return: (system_instruction, user_prompt)
    """
    version = version.lower().strip()
    context_text = format_context(context_chunks)

    if version == "v1":
        # Version 1: Zero-shot, no retrieved context
        system_instruction = V1_SYSTEM_PROMPT
        user_prompt = (
            f"Please answer the following college question to the best of your ability:\n\n"
            f"Question: {question.strip()}\n\n"
            f"Answer:"
        )

    elif version == "v2":
        # Version 2: Few-shot RAG (context + 3 examples for fees, eligibility, dates)
        system_instruction = V2_SYSTEM_PROMPT
        user_prompt = (
            f"Study the following few-shot examples carefully:\n"
            f"{FEW_SHOT_EXAMPLES}\n"
            f"===================================================\n"
            f"Now answer the new question using ONLY the retrieved college context below:\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {question.strip()}\n\n"
            f"Answer:"
        )

    elif version in {"v3", "v4"}:
        # Version 3 & 4: Grounded RAG (Strict instructions & guardrails)
        system_instruction = V4_SYSTEM_PROMPT if version == "v4" else V3_SYSTEM_PROMPT
        user_prompt = (
            f"College Context:\n{context_text}\n\n"
            f"User Question: {question.strip()}\n\n"
            f"Answer:"
        )

    else:
        raise ValueError(f"Unknown prompt version: '{version}'. Must be 'v1', 'v2', 'v3', or 'v4'.")

    return system_instruction, user_prompt
