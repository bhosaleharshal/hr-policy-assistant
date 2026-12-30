"""Benchmark script for RESEARCH.md.

Compares:
1. Chunking strategies:
   - By section heading (default)
   - Fixed size (150 words, 30 overlap)
   - Fixed size (80 words, 15 overlap)
2. Retrieval methods:
   - BM25 only
   - TF-IDF Vector only
   - Hybrid (BM25 + TF-IDF RRF)
3. Full end-to-end assistant accuracy on the 30-question evaluation set.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from assistant.chunker import chunk_fixed_size, extract_abbreviations, parse_sections  # noqa: E402
from assistant.qa import answer, load_handbook  # noqa: E402
from assistant.retriever import HybridRetriever  # noqa: E402
from test_assistant import EVAL_CASES, simple  # noqa: E402


def eval_retrieval(sections, abbrevs, mode: str) -> tuple[int, int]:
    retriever = HybridRetriever(sections, abbreviations=abbrevs)
    covered = [c for c in EVAL_CASES if c["section"] is not None]
    hits = 0
    for c in covered:
        res = retriever.search(c["question"], top_k=1, mode=mode)
        if res and res[0].section.section_id == c["section"]:
            hits += 1
    return hits, len(covered)


def main() -> None:
    text = load_handbook()
    abbrevs = extract_abbreviations(text)

    n_cov = sum(1 for c in EVAL_CASES if c["section"] is not None)
    print(f"=== 1. Chunking Comparison (Hybrid Retrieval Top-1 Section Accuracy on {n_cov} covered questions) ===")
    for name, secs in [
        ("By section heading", parse_sections(text, exclude_superseded=True)),
        ("Fixed size (150w, 30 overlap)", chunk_fixed_size(text, 150, 30, exclude_superseded=True)),
        ("Fixed size (80w, 15 overlap)", chunk_fixed_size(text, 80, 15, exclude_superseded=True)),
    ]:
        hits, total = eval_retrieval(secs, abbrevs, mode="hybrid")
        print(f"  {name:32s}: {hits}/{total} ({100*hits/total:.1f}%) | chunks={len(secs)}")

    print(f"\n=== 2. Retrieval Comparison (Section-heading chunks, Top-1 Section Accuracy on {n_cov} covered questions) ===")
    secs = parse_sections(text, exclude_superseded=True)
    for mode in ["bm25", "tfidf", "hybrid"]:
        hits, total = eval_retrieval(secs, abbrevs, mode=mode)
        print(f"  {mode:10s}: {hits}/{total} ({100*hits/total:.1f}%)")

    print(f"\n=== 3. End-to-End Evaluation on {len(EVAL_CASES)} Questions ===")
    total_q = len(EVAL_CASES)
    covered_q = [c for c in EVAL_CASES if c["section"] is not None]
    uncovered_q = [c for c in EVAL_CASES if c["section"] is None]

    right_fact = 0
    right_section = 0
    false_abstain = 0
    for c in covered_q:
        got = answer(c["question"])
        if got["section"] is None:
            false_abstain += 1
            print(f"  [FALSE ABSTAIN] {c['id']}: {got}")
            continue
        sec_m = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", str(got["section"]))
        if sec_m and sec_m.group(1) == c["section"]:
            right_section += 1
        else:
            print(f"  [WRONG SECTION] {c['id']}: got {got['section']} want {c['section']}")
        if all(re.search(rf"\b{re.escape(f)}\b", simple(got["answer"])) for f in c["must_include"]):
            right_fact += 1
        else:
            print(f"  [WRONG FACT]    {c['id']}: got {got['answer']!r} want {c['must_include']}")

    right_abstain = 0
    for c in uncovered_q:
        got = answer(c["question"])
        if got["section"] is None and "ask hr" in simple(got["answer"]):
            right_abstain += 1
        else:
            print(f"  [HALLUCINATION] {c['id']}: {got}")

    print(f"  Total questions          : {total_q}")
    print(f"  Right fact (covered)     : {right_fact}/{len(covered_q)}")
    print(f"  Right section (covered)  : {right_section}/{len(covered_q)}")
    print(f"  Not covered -> 'ask HR'  : {right_abstain}/{len(uncovered_q)}")
    print(f"  Covered -> 'ask HR' err  : {false_abstain}/{len(covered_q)}")


if __name__ == "__main__":
    main()
