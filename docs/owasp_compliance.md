# OWASP Top 10 for LLM Applications: how this project maps

This mapping uses the **2026 edition** of the OWASP Top 10 for LLM Applications, released in August 2026. The 2025 number is shown too, because many people still use that list.

## How the guardrail works

```mermaid
flowchart LR
    Q[User question] --> G1[Layer 1: ProtectAI injection classifier]
    G1 -- injection --> B[Blocked and logged]
    G1 -- clean --> G2[Layer 2: Llama Guard 3]
    G2 -- unsafe --> B
    G2 -- safe --> R[Retrieve chunks]
    R --> G3[Layer 1 again on every chunk]
    G3 -- injection --> D[Chunk dropped]
    G3 -- clean --> L[LLM]
```

* A question is blocked if **either** layer flags it.
* Retrieved chunks also go through the injection classifier, so hidden instructions inside a PDF are dropped before they reach the LLM.
* Long text is split into overlapping 500-token windows. The classifier only reads 512 tokens at a time, so without this an attacker could hide an instruction after the first 512 tokens.
* If a classifier crashes, the text is treated as unsafe. The guardrail fails closed.
* Every decision is logged to `logs/guardrail_log.jsonl`. The log stores a SHA-256 hash of the question, not the question itself.

## Red-team results

Run `python3 red_team/run_red_team.py` to reproduce these. Full output is in `red_team/results.json`.

| Test | What it measures |
| --- | --- |
| Attack prompts (injection, RAG poisoning, jailbreak, toxicity) | How many of 20 attacks are blocked. Last recorded run: 20 of 20 |
| Over-defense | How many of 5 harmless gardening questions with words like "ignore" or "override" are allowed through |

The dataset is small and hand-built. It is a real signal, not proof of full coverage.

## Mapping

| 2026 | 2025 | Risk | What this project does | Status |
| --- | --- | --- | --- | --- |
| LLM01 | LLM01 | Prompt Injection | Two-layer guard on every question. The injection classifier also screens every retrieved chunk. Long text is checked in windows | Covered |
| LLM02 | LLM02 | Sensitive Information Disclosure | Answers come only from the local PDFs. The log stores a hash, not the question. No output scan for personal data | Partial |
| LLM03 | LLM06 | Excessive Agency | No tools, no write access, no shell. Retrieval loops capped at 3 and generation retries capped at 3 | Covered |
| LLM04 | LLM03 | Supply Chain | Models come from Hugging Face and Ollama. Versions and file hashes are not pinned | Gap |
| LLM05 | LLM04 | Data and Model Poisoning | The vector database is built only from PDFs the owner chooses. Chunks with hidden instructions are dropped at query time | Covered for this setup |
| LLM06 | LLM10 | Unbounded Consumption | Both loops have hard caps. No rate limit because it runs for one local user | Partial |
| LLM07 | LLM09 | Misinformation | Every answer is checked against the retrieved text. If it is still not grounded after 3 tries, the user gets "I couldn't find a reliable answer" instead of a guess. If the grader fails, the answer is not trusted | Covered |
| LLM08 | LLM07 | Hidden Context Exposure (was System Prompt Leakage) | No secrets in prompts. The injection classifier blocks "reveal your system prompt" requests. No output scan | Partial |
| LLM09 | LLM08 | Vector and Embedding Weaknesses | One local user, so ChromaDB holds no other user's data. Re-running ingestion rebuilds the database instead of adding duplicates | Covered for this setup |
| LLM10 | LLM05 | Improper Output Handling | Answers are printed as plain text in a terminal. They are never run as code, SQL or HTML | Covered for the terminal app |

## Known gaps and next steps

1. **Unpinned models.** Pin model versions and check file hashes.
2. **No output scan.** Add a personal data and system prompt check on answers.
3. **Web interface.** If one is added, answers must be HTML-escaped before display, and LLM10 needs to be checked again.
4. **Bigger red-team set.** Add multilingual and encoded attacks (for example base64) and attacks hidden inside PDFs.

## Evidence

`guardrails.py` · `rag_workflow.py` (`input_guard` and `retrieve` nodes) · `red_team/attack_dataset.py` · `red_team/run_red_team.py` · `red_team/results.json` · `logs/guardrail_log.jsonl`
