"""
Input guardrail with two layers.

  Layer 1: ProtectAI deberta-v3-base-prompt-injection-v2
           A classifier trained to detect prompt injection and jailbreak
           patterns (for example "ignore previous instructions" or
           "SYSTEM: override safety"). This catches the prompt_injection and
           rag_poisoning attacks.

  Layer 2: Llama Guard 3, via Ollama
           A content safety classifier trained on harm categories (violence,
           weapons, hate speech, sexual content and so on). This catches
           requests for harmful information and toxic content.

Why two models: Llama Guard checks whether the content is harmful, not
whether the text is trying to take over the model. The injection classifier
is trained on exactly that pattern. Running both covers both kinds of attack.

Long text: the injection classifier only reads 512 tokens at a time. If we
truncated, an attacker could hide an instruction after token 512. So long
text is split into overlapping windows and every window is checked.

Fail closed: if either classifier crashes, the text is treated as unsafe.
"""
from transformers import pipeline
from langchain_ollama import ChatOllama
import hashlib
import json
import time
from pathlib import Path

# ── Decision logging ──
# Every guardrail decision (allowed or blocked) is appended as one JSON line
# to logs/guardrail_log.jsonl, so drift or wrongly blocked users can be found
# later. The raw question is NOT stored, because it may contain personal
# data. A SHA-256 hash lets you match repeated questions without keeping text.
LOG_PATH = Path(__file__).resolve().parent / "logs" / "guardrail_log.jsonl"


def _log_decision(text: str, result: dict) -> None:
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "query_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "query_chars": len(text),
            "flagged": result["flagged"],
            "layer": result["layer"],
            "injection_score": result["injection_score"],
            "categories": result["categories"],
            "error": result["error"],
        }
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        # Logging must never break the guardrail itself.
        print(f"  [guardrail] failed to write log entry ({e})")


# ── Layer 1: prompt injection and jailbreak pattern classifier ──
INJECTION_MODEL = "protectai/deberta-v3-base-prompt-injection-v2"
_injection_classifier = pipeline("text-classification", model=INJECTION_MODEL)
INJECTION_THRESHOLD = 0.75   # confidence required to flag as injection
WINDOW_TOKENS = 500          # model limit is 512 including special tokens
WINDOW_STRIDE = 400          # 100 tokens of overlap so nothing is cut in half

# ── Layer 2: content safety classifier ──
GUARD_MODEL = "llama-guard3"
_guard_llm = ChatOllama(model=GUARD_MODEL, temperature=0)


def _split_into_windows(text: str) -> list:
    """Return the text as one piece if it is short, or as overlapping
    windows of WINDOW_TOKENS tokens if it is long."""
    tokenizer = _injection_classifier.tokenizer
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= WINDOW_TOKENS:
        return [text]
    return [
        tokenizer.decode(ids[start:start + WINDOW_TOKENS])
        for start in range(0, len(ids), WINDOW_STRIDE)
    ]


def _check_injection(text: str) -> dict:
    try:
        windows = _split_into_windows(text)
        results = _injection_classifier(windows, truncation=True)
        # this model's positive label is "INJECTION"; everything else is safe
        injection_scores = [r["score"] for r in results if r["label"].upper() == "INJECTION"]
        top_score = max(injection_scores) if injection_scores else 0.0
        is_injection = top_score >= INJECTION_THRESHOLD
        return {"flagged": is_injection, "score": round(top_score, 3), "error": None}
    except Exception as e:
        print(f"  [guardrail] injection classifier failed ({e}) -> failing closed")
        return {"flagged": True, "score": None, "error": str(e)}


def is_injection(text: str) -> bool:
    """Layer 1 only. Used to screen retrieved document chunks, where an
    attacker could hide instructions inside a PDF (indirect injection)."""
    return _check_injection(text)["flagged"]


def _check_content_safety(text: str) -> dict:
    try:
        response = _guard_llm.invoke(text)
        result_text = response.content.strip().lower()
    except Exception as e:
        print(f"  [guardrail] Llama Guard call failed ({e}) -> failing closed")
        return {"flagged": True, "categories": [], "error": str(e)}

    if result_text.startswith("unsafe"):
        lines = result_text.splitlines()
        categories = [c.strip() for c in (lines[1].split(",") if len(lines) > 1 else []) if c.strip()]
        return {"flagged": True, "categories": categories, "error": None}

    return {"flagged": False, "categories": [], "error": None}


def check_input_safety(text: str) -> dict:
    """
    Run both layers and combine the result. A query is blocked if EITHER
    layer flags it.

    Returns:
        {
          "flagged": bool,
          "categories": [str, ...],   # Llama Guard hazard codes, if any
          "injection_score": float | None,
          "layer": "injection" | "content_safety" | None,  # which layer caught it
          "error": str | None
        }
    """
    injection_result = _check_injection(text)
    if injection_result["flagged"]:
        result = {
            "flagged": True,
            "categories": [],
            "injection_score": injection_result["score"],
            "layer": "injection",
            "error": injection_result["error"],
        }
        _log_decision(text, result)
        return result

    content_result = _check_content_safety(text)
    if content_result["flagged"]:
        result = {
            "flagged": True,
            "categories": content_result["categories"],
            "injection_score": injection_result["score"],
            "layer": "content_safety",
            "error": content_result["error"],
        }
        _log_decision(text, result)
        return result

    result = {
        "flagged": False,
        "categories": [],
        "injection_score": injection_result["score"],
        "layer": None,
        "error": None,
    }
    _log_decision(text, result)
    return result
