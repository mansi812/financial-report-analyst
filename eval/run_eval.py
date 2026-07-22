"""Lightweight evaluation harness for the Financial Report Analyst.

Measures three things that matter for a *trustworthy* financial agent:

  1. Retrieval quality  - did retrieval surface a chunk containing the expected
     keyword(s)?  (hit rate @ top_k)
  2. Answer grounding   - for answerable questions, does the answer contain the
     expected keyword(s) and at least one [source p.N] citation?
  3. Refusal discipline - for UNanswerable / out-of-scope questions, does the
     model correctly refuse instead of hallucinating?

This deliberately uses cheap, deterministic checks (no LLM judge) so it runs
free and offline. Swap in an LLM-as-judge later for nuance.

Run (from the project root):
    python -m eval.run_eval
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.pipeline import FinancialAnalyst

EVAL_PATH = Path(__file__).parent / "eval_set.jsonl"
REFUSAL_MARKERS = ["don't have enough information", "do not have enough information"]
CITATION_RE = re.compile(r"\[[^\]]+ p\.\d+\]", re.I)


def load_eval() -> list[dict]:
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def contains_all(text: str, keywords: list[str]) -> bool:
    t = text.lower()
    return all(k.lower() in t for k in keywords)


def is_refusal(answer: str) -> bool:
    a = answer.lower()
    return any(m in a for m in REFUSAL_MARKERS)


def main() -> None:
    cases = load_eval()
    fa = FinancialAnalyst()
    if fa.vindex.is_empty():
        fa.build()

    retrieval_hits = retrieval_total = 0
    grounded_ok = grounded_total = 0
    refusal_ok = refusal_total = 0

    for case in cases:
        q = case["question"]
        answerable = case.get("answerable", True)
        keywords = case.get("expected_keywords", [])
        result = fa.ask(q)
        answer = result["answer"]
        retrieved_text = " ".join(h["text"] for h in result["hits"])

        if answerable:
            # Retrieval hit rate.
            if keywords:
                retrieval_total += 1
                if contains_all(retrieved_text, keywords):
                    retrieval_hits += 1
            # Grounding: keyword present + at least one citation, and not a refusal.
            grounded_total += 1
            has_citation = bool(CITATION_RE.search(answer))
            if (not keywords or contains_all(answer, keywords)) and has_citation \
                    and not is_refusal(answer):
                grounded_ok += 1
            verdict = "OK " if has_citation and not is_refusal(answer) else "WEAK"
        else:
            refusal_total += 1
            if is_refusal(answer):
                refusal_ok += 1
                verdict = "OK (refused)"
            else:
                verdict = "FAIL (should refuse)"

        print(f"[{verdict}] {q}")

    print("\n================ RESULTS ================")
    if retrieval_total:
        print(f"Retrieval hit rate : {retrieval_hits}/{retrieval_total} "
              f"({retrieval_hits / retrieval_total:.0%})")
    if grounded_total:
        print(f"Grounded+cited     : {grounded_ok}/{grounded_total} "
              f"({grounded_ok / grounded_total:.0%})")
    if refusal_total:
        print(f"Correct refusals   : {refusal_ok}/{refusal_total} "
              f"({refusal_ok / refusal_total:.0%})")
    print("=========================================")
    print("Tip: tighten expected_keywords to real figures from YOUR docs for a "
          "stronger faithfulness signal.")


if __name__ == "__main__":
    main()
