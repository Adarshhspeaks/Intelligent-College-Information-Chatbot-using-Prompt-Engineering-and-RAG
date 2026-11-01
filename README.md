# Intelligent College Information Chatbot Using Prompt Engineering and RAG

> **Presentation:** [`docs/College_Chatbot_RAG.pptx`](docs/College_Chatbot_RAG.pptx) &nbsp;|&nbsp; [🌐 View Online (Office Viewer)](https://view.officeapps.live.com/op/view.aspx?src=https://raw.githubusercontent.com/Adarshhspeaks/Intelligent-College-Information-Chatbot-using-Prompt-Engineering-and-RAG/main/docs/College_Chatbot_RAG.pptx)

An enterprise-grade, explainable Retrieval-Augmented Generation (RAG) system built with **FastAPI**, **ChromaDB**, **ONNX Runtime (`all-MiniLM-L6-v2`)**, and the official **Google Gemini API (`google-genai`)**, paired with a modern dark-mode **React (Vite)** chat interface.

This project specifically investigates and evaluates the impact of **four distinct strategies** (v1 Zero-Shot, v2 Few-Shot RAG, v3 Grounded RAG, and v4 Agentic RAG with LangGraph) on accuracy, latency, and hallucination reduction for college administrative queries.

---

## 📽️ Project Presentation

<p align="center">
  <img src="docs/slides/slide_01.png" alt="Project Presentation - Cover Slide" width="850" />
</p>

<details open>
<summary><b>▶️ Click to expand/collapse all 12 presentation slides</b></summary>
<br/>

| Slide 01: Title | Slide 02: Overview |
| :---: | :---: |
| ![Slide 01](docs/slides/slide_01.png) | ![Slide 02](docs/slides/slide_02.png) |

| Slide 03: Architecture | Slide 04: Data & Ingestion |
| :---: | :---: |
| ![Slide 03](docs/slides/slide_03.png) | ![Slide 04](docs/slides/slide_04.png) |

| Slide 05: Tech Stack | Slide 06: Prompt Engineering |
| :---: | :---: |
| ![Slide 05](docs/slides/slide_05.png) | ![Slide 06](docs/slides/slide_06.png) |

| Slide 07: Agentic RAG | Slide 08: Evaluation Method |
| :---: | :---: |
| ![Slide 07](docs/slides/slide_07.png) | ![Slide 08](docs/slides/slide_08.png) |

| Slide 09: Evaluation Benchmarks | Slide 10: Analysis |
| :---: | :---: |
| ![Slide 09](docs/slides/slide_09.png) | ![Slide 10](docs/slides/slide_10.png) |

| Slide 11: Product / UI Demo | Slide 12: Conclusion & Future Scope |
| :---: | :---: |
| ![Slide 11](docs/slides/slide_11.png) | ![Slide 12](docs/slides/slide_12.png) |

</details>

---

## 🏗️ System Architecture

The following diagram outlines the end-to-end data pipeline, retrieval flow, and user interaction:

```mermaid
flowchart TD
    subgraph Ingestion_Pipeline["1. Offline Ingestion Pipeline"]
        A["College URLs (urls.txt)"] --> B["Web Scraper & HTML Cleaner (ingest.py)"]
        B --> C["Word-Based Chunking (300 words, 50 overlap)"]
        C --> D["Sentence Transformer (all-MiniLM-L6-v2)"]
        D --> E[("ChromaDB Vector Store (collection: 'college')")]
    end

    subgraph User_Interaction["2. User Interface"]
        F["Student / User"] <-->|"React (Vite) Chat UI"| G["Frontend Client (:5173)"]
        G -->|"POST /chat {question, version}"| H["FastAPI Backend (:8000)"]
    end

    subgraph RAG_Engine["3. Retrieval & Prompt Engineering"]
        H --> I["RAG Coordinator (backend/rag.py)"]
        I -->|"v1: Zero-Shot"| L["v1 Prompt (No Context Baseline)"]
        I -->|"v2: Few-Shot RAG"| M["v2 Prompt (Context + 3 Few-Shot Examples)"]
        I -->|"v3: Grounded RAG"| N["v3 Prompt (Context + Strict Negative Guardrails)"]
        I -->|"v4: Agentic RAG"| W["v4 LangGraph StateGraph (backend/graph.py)"]
        
        W -.->|"Query Vector Search"| J["Retriever (retrieve.py, k=4)"]
        I -.->|"Direct Retrieval"| J
        E -.->|"Cosine Distance Search"| J
    end

    subgraph LLM_Generation["4. Model Inference & Response"]
        L --> O["LLM Wrapper (backend/llm.py)"]
        M --> O
        N --> O
        W --> O
        O -->|"google-genai Client"| P["Google Gemini API (gemini-flash-lite-latest)"]
        P -->|"Grounded Response"| H
        H -->|"Answer + Sources + Latency"| G
    end

    subgraph Evaluation_Benchmarking["5. Benchmarking & LLM-as-a-Judge"]
        Q["evaluation/questions.json (25 Qs)"] --> R["Benchmarking Engine (evaluation/eval.py)"]
        R -->|"v1, v2, v3, v4 Pipeline Execution"| I
        R -->|"Candidate Answer + Ground Truth"| S["LLM-as-a-Judge Evaluator"]
        S -->|"Accuracy, Hallucination, Latency"| T["evaluation/results.csv & eval_summary.md"]
    end
```

---

## 🤖 Version 4: Agentic RAG StateGraph (LangGraph)

Version 4 introduces an agentic StateGraph workflow featuring intent routing, query reformulation, score-threshold grading, and adaptive retry loops:

```mermaid
flowchart TD
    Start(["Student Query"]) --> Classify["Node 1: Classify & Rewrite Query<br/><i>(Intent classification & Hinglish reformulation in 1 LLM call)</i>"]
    
    Classify -->|"greeting / off_topic"| DirectReply["Direct Plain-Text Response<br/><i>(Retrieval skipped, sources: [])</i>"]
    DirectReply --> End(["Response Delivered"])
    
    Classify -->|"college"| Retrieve["Node 2: Retrieve Chunks<br/><i>(ChromaDB top-4 cosine similarity)</i>"]
    
    Retrieve --> Grade{"Node 3: Grade Relevance<br/><i>(Score Threshold vs LLM)</i>"}
    
    Grade -->|"Best Score >= 0.45<br/>(High-Confidence Fast-Path)"| Generate["Node 4: Generate Grounded Answer<br/><i>(v3 grounded prompt, pure plain text)</i>"]
    Grade -->|"Borderline (0.20 <= Score < 0.45)"| LLMGrade["LLM Grader Verification"]
    
    LLMGrade -->|"Relevant ('yes')"| Generate
    
    LLMGrade -->|"Irrelevant ('no') & retries < 1"| Rewrite["Node 5: Rewrite Query<br/><i>(Alternative keyword search)</i>"]
    Grade -->|"Best Score < 0.20 & retries < 1"| Rewrite
    
    Rewrite -->|"Retry vector search"| Retrieve
    
    LLMGrade -->|"Irrelevant ('no') & retries >= 1"| Fallback["Node 6: Fallback Response<br/><i>('I do not know, contact college office...')</i>"]
    Grade -->|"Best Score < 0.20 & retries >= 1"| Fallback
    
    Generate --> End
    Fallback --> End
```

---

## 🚀 Key Features

1. **Lightweight & Transparent (No LangChain)**:
   - Built with plain, idiomatic Python and FastAPI so every step of chunking, vector searching, prompt construction, and response formatting can be clearly explained in a viva examination.
2. **Four Prompt Engineering & Agentic Paradigms**:
   - **v1 Zero-Shot (Baseline)**: Model answers purely from internal parametric knowledge without retrieval. Demonstrates severe hallucination tendencies when asked for exact fees, cutoffs, or dates.
   - **v2 Few-Shot RAG**: Uses In-Context Learning (ICL) by providing 3 curated example pairs (Fees, Eligibility, Important Dates) alongside retrieved context chunks.
   - **v3 Grounded RAG**: Strict negative constraints ("Answer ONLY from context; if missing, state you do not know and suggest contacting the college office; never guess numbers or dates; refuse off-topic queries").
   - **v4 Agentic RAG (LangGraph)**: Multi-step agent with query classification (greeting | off_topic | college) and rewrite in ONE call, threshold-based document grading, self-correcting reformulation loops, and plain text delivery.
3. **ChromaDB Vector Store & Sentence Transformers**:
   - Chunks stored and queried with `sentence-transformers/all-MiniLM-L6-v2` generating 384-dimensional dense embeddings.
   - Cosine similarity matching (`score = round(1 - distance, 3)`).
4. **Official Google Gemini API Integration (`google-genai`)**:
   - Encapsulated behind an abstract `BaseLLM` interface, enabling painless provider swapping (Gemini, OpenAI, Claude, or local Ollama).
5. **Modern Dark-Mode React UI**:
   - Glassmorphic design with animated typing indicators, latency badges (e.g. `⚡ 0.02s`), clickable source URL citations with match confidence tags, prompt version switchers, and quick starter chips.
6. **LLM-as-a-Judge Evaluation Suite**:
   - Evaluates 25 questions across Admissions, Fees, Eligibility, Hostels, and Placements. Compares v1, v2, v3, and v4 on **Accuracy (%)**, **Hallucination Rate (%)**, and **Average Latency (s)**.

---

## 📂 Project Structure

```
college-rag/
│
├── backend/
│   ├── __init__.py
│   ├── graph.py            # v4 Agentic RAG StateGraph (LangGraph workflow)
│   ├── llm.py              # LLM wrapper (google-genai Gemini + BaseLLM interface)
│   ├── prompts.py          # Prompt engineering templates (v1, v2 few-shot, v3 grounded)
│   ├── rag.py              # RAG pipeline coordinator (retrieval + prompt + inference)
│   └── main.py             # FastAPI server (POST /chat, GET /health, GET /versions)
│
├── frontend/               # React (Vite) dark-mode chat UI
│   ├── src/
│   │   ├── App.jsx         # Chat interface, message bubbles, source citations
│   │   ├── index.css       # Design system, glassmorphism, responsive styles
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
│
├── evaluation/
│   ├── questions.json      # 25 ground-truth college inquiry questions
│   ├── eval.py             # Automated benchmark comparing v1 vs v2 vs v3 vs v4
│   ├── results.csv         # Detailed query-by-query metrics log
│   └── eval_summary.md     # Markdown comparative benchmark table
│
├── chroma_db/              # ChromaDB persistent vector database (collection: 'college')
├── ingest.py               # Scrapes URLs from urls.txt, chunks, embeds, writes to ChromaDB
├── retrieve.py             # Top-k vector retrieval function retrieve(query, k=4)
├── urls.txt                # URLs list for scraper ingestion
├── requirements.txt        # Python package dependencies
├── .env.example            # Environment variables template
└── .env                    # Active environment variables (GEMINI_API_KEY)
```

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.10+ (tested on Python 3.12)
- Node.js 18+ and npm
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### 1. Clone & Set Up Python Environment
```bash
# Navigate to the project root
cd c:\Imp-Projects\college-rag

# Install backend dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and insert your Gemini API key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-flash-lite-latest
```

### 3. Ingest College Knowledge Base (Vector Database)
To populate ChromaDB with the sample college catalog:
```bash
python ingest.py
```
> **Tip for Custom Colleges:** Open `urls.txt`, paste your own college's public webpages (admissions, fees, hostels, syllabus), and run `python ingest.py`. The database will automatically re-index the collection.

### 4. Install Frontend Dependencies
```bash
cd frontend
npm install
cd ..
```

---

## 🖥️ Running the Application

### 1. Start the FastAPI Backend
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
- API Base URL: `http://127.0.0.1:8000`
- Interactive Swagger Docs: `http://127.0.0.1:8000/docs`
- Health Probe: `http://127.0.0.1:8000/health`

### 2. Start the React Frontend
In a new terminal window:
```bash
cd frontend
npm run dev
```
Open your browser and navigate to **`http://localhost:5173`**.

---

## 🚀 Deployment (Render Free Tier)

This application is optimized for **Render's Free Web Service Tier** (512 MB RAM limit) using a lightweight Docker multi-stage build without PyTorch or heavy dependencies.

### 1. Create a Web Service on Render
1. Push your repository to GitHub.
2. Go to [Render Dashboard](https://dashboard.render.com/) -> **New +** -> **Web Service**.
3. Connect your GitHub repository.
4. Select **Docker** as the Runtime environment.
5. Select the **Free** instance type (512 MB RAM).

### 2. Configure Environment Variables
Under the **Environment** tab on Render, add:
- `GEMINI_API_KEY`: Your Google Gemini API key from [Google AI Studio](https://aistudio.google.com/) (*Required; never committed to git*).
- `GEMINI_MODEL`: (Optional) Defaults to `gemini-flash-lite-latest`.

### 3. Build & Runtime Architecture
- **Stage 1 (Node 20 Alpine)**: Builds the production React frontend into `frontend/dist`.
- **Stage 2 (Python 3.11 Slim)**:
  - Installs lightweight `onnxruntime` and dependencies (strictly no PyTorch, keeping memory < 100 MB).
  - Pre-downloads the ONNX `all-MiniLM-L6-v2` embedding model at build time for sub-second startup.
  - Runs `python ingest.py` at build time to construct the `chroma_db` vector database (fails build loudly on error).
  - Launches Uvicorn on `${PORT:-10000}` with `--workers 1` to strictly preserve memory under 512 MB.


---

## 📊 Running the Evaluation Suite

To run the benchmarking comparison across all 25 college questions:

```bash
# Run evaluation across all strategies (v1, v2, v3, v4)
python evaluation/eval.py

# Run ONLY v4 and merge/append results into existing results.csv without re-running v1-v3
python evaluation/eval.py --versions v4 --delay 8

# Quick evaluation on first 5 questions for v4
python evaluation/eval.py --limit 5 --versions v4

# Offline evaluation with mock judge
python evaluation/eval.py --limit 5 --provider mock --versions v4
```

The script benchmarks each strategy and outputs:
- `evaluation/results.csv`: Row-by-row accuracy, hallucination flags, latency, and judge reasoning.
- `evaluation/eval_summary.md`: Summary comparison table.

### Benchmark Results Summary

Results are generated by evaluation/eval.py into evaluation/eval_summary.md

---

## 🎓 Viva Examination & Defense Guide

If you need to defend this project in a viva or technical presentation, here are key theoretical concepts to highlight:

### 1. Why RAG instead of Fine-Tuning?
- **Zero Hallucination of Facts**: Fine-tuning adjusts model weights for style or task adaptation, but cannot reliably update specific numbers, fee changes, or deadlines without risk of catastrophic forgetting. RAG supplies certified documents as in-context grounding.
- **Dynamic Updates**: When the college updates fees or dates, you only re-run `python ingest.py` in seconds. Fine-tuning would require expensive retraining.
- **Attribution & Verifiability**: RAG returns the exact source URL and title so students and administrators can verify every claim.

### 2. What are the 4 Prompt Engineering & Agentic Strategies?
- **v1 Zero-Shot**: Asks the LLM without external documents. The LLM guesses based on standard colleges, inventing fee amounts and deadlines (demonstrating why parametric memory is inadequate for institutions).
- **v2 Few-Shot RAG**: Uses In-Context Learning (ICL) by providing 3 structured demonstration examples (Fees, Eligibility, Dates). This guides the LLM on how to extract and format facts from unstructured context chunks.
- **v3 Grounded RAG (Negative Constraint Prompting)**: Explicitly instructs the system: *"Answer ONLY from the provided context. If not found, state you do not know and suggest contacting the college office at info@gift.edu.in or +917873008163. Never guess numbers or dates."* This eliminates hallucination.
- **v4 Agentic RAG (LangGraph StateGraph)**: Implements a multi-node cyclical graph workflow: classifies intent and rewrites casual/Hinglish queries in ONE call, retrieves top vector chunks, conditionally grades retrieval relevance via score thresholds (fast-path >= 0.45 vs LLM grading), triggers self-correcting query reformulation loops on low relevance, and falls back gracefully in pure plain text.

### 3. How does the Vector Search Work?
- `SentenceTransformer("all-MiniLM-L6-v2")` converts both text chunks and user queries into 384-dimensional dense vectors.
- ChromaDB uses an **HNSW (Hierarchical Navigable Small World)** index with cosine distance.
- Cosine Similarity formula:
  $$\text{Cosine Similarity} = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|}$$
  In `retrieve.py`, similarity score is computed as:
  ```python
  score = round(1 - distance, 3)
  ```

### 4. Why no LangChain?
- Frameworks like LangChain add heavy abstractions and unpredictable dependency overhead. Writing pure Python ensures full transparency, minimal latency, and straightforward code defense in front of an academic committee.

---

## 📜 API Documentation

### `POST /chat`
Submits a question to the RAG pipeline.

**Request Body:**
```json
{
  "question": "What salary package was offered by Federal Bank during campus placement?",
  "version": "v3"
}
```

**Response Body:**
```json
{
  "answer": "During the campus placement drive at GIFT on 15th January 2020, Federal Bank offered a package of 4.16 LPA (4.16L / A).\n\nSource: https://top-autonomous-college-in-odisha.gift.edu.in/placement/",
  "sources": [
    {
      "source": "https://top-autonomous-college-in-odisha.gift.edu.in/placement/",
      "title": "Placement – GIFT Bhubaneswar",
      "score": 0.582
    }
  ],
  "latency": 1.42,
  "version": "v3",
  "question": "What salary package was offered by Federal Bank during campus placement?"
}
```

### `GET /health`
Returns backend operational state and ChromaDB vector store readiness.
