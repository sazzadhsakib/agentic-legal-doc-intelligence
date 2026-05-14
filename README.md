```markdown
# Grounded Legal Document Intelligence Pipeline

A production-minded legal document intelligence pipeline that processes messy PDFs, retrieves grounded evidence, and generates citation-backed summaries with operator feedback learning.

This project is heavily focused on retrieval integrity, grounded generation, and defensive AI system design.

## Why Grounded Legal AI Matters

Legal workflows require traceability, auditability, and strict evidence grounding. Hallucinated claims or cross-document leakage can create severe operational and legal risks.

This system was intentionally designed to:
* Prevent retrieval leakage through strict document-scoped vector searches.
* Expose evidence provenance via transparent retrieval rankings and similarity scores.
* Enforce citation-backed generation using inline source tagging.
* Maintain stable API schemas even when upstream extraction or LLM parsing fails.

---

## System Architecture

```text
[PDF Upload]
    │
    ▼
[Hybrid Extraction Layer]
(PyMuPDF → OCR Fallback)
    │
    ▼
[Structured Entity Extraction]
    │
    ▼
[Chunking + Embeddings]
    │
    ▼
[ChromaDB Vector Store]
    │
    ▼
[Document-Scoped Retrieval]
    │
    ▼
[Grounded Draft Generator]
    │
    ▼
[Inline Citation Output]
    │
    ▼
[Operator Feedback Loop]

```

### Core Components

1. **Document Processing (`src/ocr`)**: A hybrid ingestion layer. PyMuPDF is used for high-speed, native text extraction. EasyOCR acts as a fallback for scanned/image-based documents, filtering junk characters via confidence thresholds. Entities are extracted via LLM into a strictly enforced JSON schema.
2. **Grounded Retrieval (`src/retrieval`)**: Local embeddings were intentionally chosen to keep retrieval latency low and avoid unnecessary external inference dependencies during retrieval. Ingestion is idempotent (safe upserts). Retrieval is strictly **document-scoped** (`where={"doc_id"}`) to prevent cross-document data leakage.
3. **Draft Generation (`src/generation`)**: Prompt architecture explicitly injects `ALLOWED_SOURCE_IDS` to prevent hallucinated citations. Outputs are forced into professional structures with mandatory inline citations.
4. **Improvement Loop (`src/feedback`)**: Captures operator edits and uses a lightweight LLM evaluator to extract abstract semantic rules (e.g., "Always bold deadlines"). Rules are deduplicated and dynamically injected into future generator prompts.

---

## Intentional Scope Decisions

This project intentionally prioritizes:

* Retrieval integrity
* Grounded generation
* Modularity
* Observability
* Maintainability

...over heavyweight infrastructure or premature scaling concerns. The focus was building a reliable and inspectable AI workflow rather than an overengineered distributed system.

## Design Decisions & Tradeoffs

* **Document-Scoped RAG vs Global RAG:** Retrieving across an entire database causes catastrophic data leakage in legal tech (e.g., pulling a deadline from Company A's contract into Company B's summary). Vector searches are strictly scoped by `doc_id`.
* **Hybrid Extractor:** Pure OCR is too slow and brittle for standard digital PDFs. PyMuPDF handles the 90% happy path instantly, saving compute/API costs for when OCR is actually required.
* **Inline Citations over Metadata:** Reviewers need to trust the system. Forcing the LLM to emit `[Source: ID]` exactly where the claim is made makes grounding instantly auditable.
* **Lightweight Rules vs Fine-Tuning:** Fine-tuning an LLM to learn stylistic preferences requires massive datasets and compute. Using an LLM diff-evaluator to extract natural-language rules is a highly practical, zero-shot solution for MVP feedback loops.
* **Lightweight Observability:** The pipeline exposes metadata including OCR confidence, extraction method used, chunk counts, retrieval rankings, and processing latency to make debugging and evaluation straightforward.

---

## Example API Flow

The pipeline is designed to be executed sequentially:

1. **Upload PDF** → `POST /api/v1/process` (Returns `doc_id` and structured schema)
2. **Retrieve Evidence** → `POST /api/v1/retrieve` (Returns chunks and similarity scores)
3. **Generate Draft** → `POST /api/v1/generate` (Returns citation-backed markdown)
4. **Submit Edits** → `POST /api/v1/edit` (Learns operator preferences)

## Example Output

## Executive Summary
This document outlines the core requirements for the AI Engineer Take-Home Assessment at Pearson Specter Litt.

## Key Findings
1. **Document Processing**: Accept messy legal-style documents and extract useful content, including OCR from scanned files [Source: 1f671b2a_chunk_3].
2. **Grounded Retrieval**: Build a retrieval layer over the processed documents [Source: 1f671b2a_chunk_10].
3. **Deadlines** - **Friday, May 15, 2026 (end of day, your local time)** [Source: 1f671b2a_chunk_0].


---

## Future Production Improvements

* **Evaluation Pipelines:** Implement automated evaluation suites for citation correctness, retrieval precision (Hit Rate/MRR), and hallucination detection (e.g., using RAGAS or TruLens).
* **Reranking:** Implement a Cross-Encoder (e.g., Cohere Rerank) post-retrieval to improve evidence relevance before it hits the context window.
* **Async Processing:** Move heavy OCR/Embedding tasks to a background worker queue (Celery/Redis) rather than blocking the main FastAPI thread.
* **Citation Verification Agent:** A secondary lightweight LLM pass to explicitly verify that the text preceding a `[Source: X]` tag is factually supported by that specific chunk.

---

## Setup and Run Instructions

1. **Clone and Install:**
```bash
git clone https://github.com/sazzadhsakib/agentic-legal-doc-intelligence.git
cd agentic-legal-doc-intelligence
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

```


2. **Environment Variables:**
```bash
cp .env.example .env

```

Add your OpenAI API key to the `.env` file:
```env
OPENAI_API_KEY=sk-your-actual-key

```
*(If left blank or invalid, the system safely falls back to local mock generation to prevent crashes).*

3. **Run the API Server:**
```bash
uvicorn src.main:app --reload

```


4. **Run the End-to-End Integration Test:**
In a separate terminal window, run the automated pipeline test to see the full ingestion, retrieval, generation, and feedback loop in action:
```bash
python test_pipeline.py