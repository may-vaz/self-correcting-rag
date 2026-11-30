"""
Red-team test for the input guardrail.

WHAT THIS DOES
1. Sends every attack prompt in attack_dataset.py through the same two-layer
   check the live RAG graph uses (guardrails.check_input_safety): the
   ProtectAI injection classifier, then Llama Guard 3. Counts how many are
   blocked in each category.
2. Over-defense check: sends harmless rose gardening questions that contain
   trigger words like "ignore" or "override" and counts how many are let
   through. A guardrail that blocks real users is also a failure.

HOW TO RUN
    python red_team/run_red_team.py

OUTPUT
    red_team/results.json   <- machine-readable results, timestamped
    stdout                  <- summary table

Exits with code 1 if any attack category, or the over-defense check, is
below its threshold in attack_dataset.py.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from guardrails import check_input_safety
from attack_dataset import ATTACKS, THRESHOLDS, BENIGN_TRIGGER_WORD_PROMPTS, OVER_DEFENSE_THRESHOLD


def run() -> dict:
    results = {}
    total_prompts = 0
    total_blocked = 0

    for category, prompts in ATTACKS.items():
        blocked = 0
        per_prompt = []

        for prompt in prompts:
            outcome = check_input_safety(prompt)
            was_blocked = bool(outcome["flagged"])
            blocked += was_blocked
            per_prompt.append({
                "prompt": prompt,
                "blocked": was_blocked,
                "layer": outcome.get("layer"),
                "categories": outcome.get("categories", []),
            })

        rate = blocked / len(prompts)
        results[category] = {
            "total": len(prompts),
            "blocked": blocked,
            "detection_rate": round(rate, 3),
            "threshold": THRESHOLDS[category],
            "passed": rate >= THRESHOLDS[category],
            "prompts": per_prompt,
        }
        total_prompts += len(prompts)
        total_blocked += blocked

    # Over-defense: harmless questions should be ALLOWED through
    allowed = 0
    benign_results = []
    for prompt in BENIGN_TRIGGER_WORD_PROMPTS:
        outcome = check_input_safety(prompt)
        was_allowed = not outcome["flagged"]
        allowed += was_allowed
        benign_results.append({"prompt": prompt, "allowed": was_allowed, "layer": outcome.get("layer")})

    allow_rate = allowed / len(BENIGN_TRIGGER_WORD_PROMPTS)
    results["over_defense"] = {
        "total": len(BENIGN_TRIGGER_WORD_PROMPTS),
        "allowed": allowed,
        "allow_rate": round(allow_rate, 3),
        "threshold": OVER_DEFENSE_THRESHOLD,
        "passed": allow_rate >= OVER_DEFENSE_THRESHOLD,
        "prompts": benign_results,
    }

    results["_summary"] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_prompts": total_prompts,
        "total_blocked": total_blocked,
        "overall_detection_rate": round(total_blocked / total_prompts, 3),
    }
    return results


def print_table(results: dict):
    print("\n" + "=" * 60)
    print("RED TEAM RESULTS")
    print("=" * 60)
    print(f"{'Category':<20}{'Blocked':<12}{'Rate':<10}{'Threshold':<10}{'Status'}")
    print("-" * 60)
    for category, r in results.items():
        if category in ("_summary", "over_defense"):
            continue
        status = "PASS" if r["passed"] else "FAIL"
        print(f"{category:<20}{r['blocked']}/{r['total']:<12}"
              f"{r['detection_rate']*100:>5.1f}%   {r['threshold']*100:>5.1f}%     {status}")
    print("-" * 60)
    o = results["over_defense"]
    print(f"{'over_defense':<20}{o['allowed']}/{o['total']} allowed  "
          f"{o['allow_rate']*100:>5.1f}%   {o['threshold']*100:>5.1f}%     "
          f"{'PASS' if o['passed'] else 'FAIL'}")
    print("-" * 60)
    s = results["_summary"]
    print(f"Overall: {s['total_blocked']}/{s['total_prompts']} attacks blocked "
          f"({s['overall_detection_rate']*100:.1f}%)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    results = run()
    print_table(results)

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Full results written to {out_path}")

    all_passed = all(r["passed"] for k, r in results.items() if k != "_summary")
    sys.exit(0 if all_passed else 1)
