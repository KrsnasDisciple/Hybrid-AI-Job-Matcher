# Hybrid AI Job Matcher

A constraint-aware job matching pipeline that separates hard preference enforcement from semantic ranking. Structured user constraints (negations, industry exclusions, company overrides, and conditional unpaid rules) are extracted with Pydantic-validated Gemini outputs, enforced deterministically in SQLite, and ranked via Reciprocal Rank Fusion (RRF) over BM25 and 768-dim normalized embeddings.

## Architecture

1. **Structured Preference Extraction (`src/schemas.py`, `src/extractor.py`)**
   - Uses Gemini (`gemini-3.8-flash`) with JSON schema enforcement via Pydantic (`UserPreferences`).
   - Distinguishes hard dealbreakers from soft preferences, normalizes Indian stipend shorthand (`40k` -> `40000`, `1L` -> `100000`), maps domain synonyms (`banking/payments` -> `fintech`), and models unpaid preferences as a 3-state policy (`allow_all`, `strict_forbid`, `conditional`).
2. **Deterministic SQL Gatekeeper (`src/retriever.py`)**
   - Dynamically builds parameterized SQLite `WHERE` clauses with explicit handling for undisclosed stipends (`-1`) and company overrides (`no fintech except Stripe`).
   - Fails open for free-text conditional unpaid exceptions that cannot be evaluated from tabular columns (e.g., *"unpaid okay if founder is ex-Google"*), delegating verification downstream while tracking drop counts per constraint.
3. **Hybrid Retrieval (`src/db.py`, `src/retriever.py`)**
   - Pre-computes L2-normalized 768-dim document embeddings (`gemini-embedding-001`, `RETRIEVAL_DOCUMENT`) stored in SQLite.
   - Scores surviving candidates with cosine similarity (`RETRIEVAL_QUERY`) and `BM25Okapi`, then merges rankings via RRF (`1 / (60 + rank)`).
4. **Grounded Verification & Explanations (`src/explainer.py`)**
   - Runs isolated single-job structured verification (`MatchExplanation`) to resolve fail-open exceptions, cite only skills explicitly present in the resume, and flag missing requirements or undisclosed compensation.

## Evaluation Benchmark

Evaluated on 12 constraint-heavy test cases covering industry exclusions, company exceptions, stipend floors, undisclosed compensation, and conditional unpaid policies (`python eval.py`):

| System | Dealbreaker Violations | Precision@3 | MRR | p50 Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25-Only | 36.1% | 58.3% | 0.861 | 1.75 ms | 2.24 ms |
| Vector-Only | 36.1% | 61.1% | 0.875 | 0.11 ms | 0.16 ms |
| **Hybrid (SQL + BM25 + Vector RRF)** | **0.0%** | **86.1%** | **1.000** | **10.64 ms** | **14.78 ms** |

*Note: Retrieval latency measures local filtering and ranking (excluding upstream embedding API time). On SQLite, hybrid retrieval opens a connection and parses JSON vectors per query; at larger scale (100k+ listings), moving to PostgreSQL + `pgvector` HNSW indexes with connection pooling removes JSON deserialization overhead.*

## Project Structure

```text
.
├── app.py               # Streamlit web interface
├── eval.py              # 12-case retrieval benchmark (BM25 vs Vector vs Hybrid)
├── requirements.txt
└── src/
    ├── schemas.py       # Pydantic models & enum constraints
    ├── extractor.py     # LLM structured preference extraction
    ├── jobs_data.py     # 30 curated internship listings with edge cases
    ├── db.py            # SQLite indexing & 768-dim normalized embeddings
    ├── retriever.py     # SQL gatekeeper + BM25/Vector RRF ranker
    └── explainer.py     # Fail-open verification & grounded match summaries
```

## Setup & Usage

```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file in the project root:

```text
GEMINI_API_KEY=your_api_key_here
```

Build the local job index, run the benchmark, or launch the web app:

```bash
python -m src.db
python eval.py
streamlit run app.py
```

## Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub (`.env` and `jobs.db` are ignored by `.gitignore`).
2. Create a new app in Streamlit Community Cloud pointing to `app.py`.
3. Add `GEMINI_API_KEY = "your_api_key_here"` under **Settings -> Secrets**. On first boot, `app.py` builds `jobs.db` automatically.
