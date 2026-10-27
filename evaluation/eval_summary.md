# RAG Evaluation Benchmark Results

**Date:** 2026-10-27 12:37:53  
**Sample Size:** 25 Questions across Admissions, Fees, Eligibility, Dates, Hostels, & Placements  

| Version | Strategy Description | Accuracy (%) | Hallucination Rate (%) | Avg Latency (s) |
|---|---|---|---|---|
| **v1** | v1 Zero-Shot (No Context) | **12.0%** | **72.0%** | **1.917s** |
| **v2** | v2 Few-Shot RAG (Context + 3 Examples) | **88.0%** | **4.0%** | **3.135s** |
| **v3** | v3 Grounded RAG (Strict Guardrails) | **88.0%** | **0.0%** | **1.828s** |

### Key Findings for Viva Examination:
1. **v1 Zero-Shot (No Retrieval):** Suffers from high hallucination rates because the model lacks college-specific institutional data and guesses fee figures and deadlines.
2. **v2 Few-Shot RAG:** Significant accuracy improvement via ChromaDB vector retrieval and in-context learning examples, but occasionally extrapolates beyond retrieved chunks.
3. **v3 Grounded RAG (Final):** Lowest hallucination rate. Strict negative constraint prompting ('answer ONLY from context, else say you do not know') ensures student inquiries receive certified college facts.

Full detailed question-by-question metrics saved to [`evaluation/results.csv`](results.csv).