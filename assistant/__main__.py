"""Command-line interface for the Tarangini Softworks HR Policy Assistant.

Usage:
    python -m assistant "How many casual leaves do I get in a year?"
    python -m assistant          # interactive REPL mode
"""
from __future__ import annotations

import json
import sys

from .qa import answer


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args:
        question = " ".join(args)
        result = answer(question)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    print("Tarangini Softworks HR Policy Assistant (type 'exit' or 'quit' to stop)")
    print("-" * 70)
    while True:
        try:
            question = input("\nAsk HR> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question or question.lower() in {"exit", "quit", "q"}:
            break
        result = answer(question)
        print(f"Answer : {result['answer']}")
        print(f"Section: {result['section']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
