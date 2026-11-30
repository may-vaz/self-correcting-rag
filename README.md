# Self-Correcting RAG for Gardening Knowledge

A RAG system that answers questions from PDF guides on growing roses. It checks its own answers. If an answer is not supported by the documents, or does not answer the question, it tries again. Every question is screened for prompt injection and harmful content before anything else runs.

## Key features

* **Self-correction.** An LLM grader checks each answer for hallucination and relevance. A hallucinated answer is regenerated. An off-topic answer leads to a rewritten query.
* **Reranked retrieval.** Chunks are fetched from ChromaDB, then a cross-encoder reranks them and keeps the best 3.
* **Retry caps.** `MAX_RETRIES = 3` limits query rewrites and `MAX_GENERATIONS = 3` limits regenerations, so the graph always ends.
* **Citations.** Answers include the source page numbers.
* **Runs locally.** Ollama models and local embeddings, so there are no API costs.
* **Input guardrail.** Two classifiers screen every question before retrieval. Retrieved chunks are screened for hidden instructions too.
* **Safe fallback.** If the answer is still not supported by the documents after 3 tries, the user is told no reliable answer was found instead of getting a guess.

## How it works

The pipeline is a LangGraph state machine.

```mermaid
flowchart TD
    Q[User question] --> G{Input guard}
    G -- blocked --> X[Refusal and log entry]
    G -- safe --> R[Retrieve from ChromaDB and rerank]
    R --> D[Grade documents]
    D --> A[Generate answer]
    A --> H{Grade answer}
    H -- hallucinated --> A
    H -- still hallucinated after 3 tries --> F[Safe fallback message]
    H -- off topic --> T[Rewrite query]
    T --> R
    H -- good --> OUT[Answer with page numbers]
```

1. **Input guard.** The ProtectAI classifier looks for injection and jailbreak patterns. Llama Guard 3 looks for harmful content. If either flags the question, it stops here.
2. **Retrieve.** Fetch 6 chunks from ChromaDB, drop any chunk the injection classifier flags, then keep the top 3 after reranking.
3. **Grade documents.** The LLM drops chunks that are not relevant.
4. **Generate.** The LLM answers using only the kept chunks.
5. **Grade answer.** Two checks: is it supported by the chunks, and does it answer the question?
6. **Self-correct.** Regenerate, or rewrite the query and retrieve again. Both loops stop after 3 tries.

## AI safety

The controls are mapped to the **OWASP Top 10 for LLM Applications (2026 edition)**, with the known gaps listed. Full mapping and red-team results are in [`docs/owasp_compliance.md`](docs/owasp_compliance.md).

* Guardrail code: [`guardrails.py`](guardrails.py)
* Attack tests and over-defense check (does it wrongly block real users?): `python3 red_team/run_red_team.py`
* Every guardrail decision is logged to `logs/guardrail_log.jsonl` (a hash of the question, not the question itself)

## Tech stack

| Component | Technology |
| --- | --- |
| LLM | Llama 3 via Ollama |
| Embeddings | `nomic-embed-text` via Ollama |
| Vector store | ChromaDB |
| Framework | LangChain and LangGraph |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Input guardrails | ProtectAI `deberta-v3-base-prompt-injection-v2` and Llama Guard 3 |
| Document loader | PyPDFDirectoryLoader |
| Language | Python 3.12 |

## Setup

### 1. Create the environment

```bash
git clone https://github.com/may-vaz/self-correcting-rag
cd self-correcting-rag
python3 -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Pull the Ollama models

```bash
ollama pull llama3
ollama pull nomic-embed-text
ollama pull llama-guard3
```

### 3. Build the vector database

Put your PDFs in `./data`, then run this. It rebuilds the database from scratch each time, so you never get duplicate chunks.

```bash
python3 ingest.py
```

### 4. Ask questions

```bash
python3 app.py
```
