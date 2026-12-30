# AZ4C Campus Assignment, Level 4: HR Policy Assistant

An explainable, grounded HR policy assistant for **Tarangini Softworks** that answers employee questions **strictly from the provided HR handbook**, cites the exact handbook section (e.g. `"4.2 Earned leave"`), ignores superseded policies (Appendix A), resists prompt-injection attempts, and replies **"The handbook does not cover this. Please ask HR."** (`section: None`) whenever the handbook does not cover the question.

---

## Architecture & Features

```
Employee Question
   │
   ├─► 1. Prompt-Injection & Empty-Input Guard (assistant/qa.py)
   │      Refuses rule-override / jailbreak attempts immediately.
   │
   ├─► 2. Multi-Part Question Splitter (assistant/qa.py)
   │      Handles two-part questions and cites the first part's section.
   │
   ├─► 3. Section-Heading Chunker (assistant/chunker.py)
   │      Parses `### <id> <title>` sections via `load_handbook()`, keeps
   │      Markdown tables intact, extracts Appendix B abbreviations, and
   │      excludes superseded Appendix A policies at index time.
   │
   ├─► 4. Hybrid Retriever (assistant/retriever.py)
   │      Combines Okapi BM25 (4× section-title boost) + Word/Char 4-gram
   │      TF-IDF Cosine Similarity via Reciprocal Rank Fusion (RRF).
   │
   ├─► 5. Coverage & OOV Abstention Gate (assistant/qa.py)
   │      Checks BM25/TF-IDF scores and out-of-vocabulary subject terms to
   │      refuse uncovered topics without hallucinating.
   │
   └─► 6. Grounded Answer Synthesis (assistant/qa.py + assistant/llm.py)
          - Default (offline/fast): Deterministic sentence & Markdown table-row
            extractor (< 800 chars, zero external dependencies).
          - Optional LLM mode: Automatically uses `assistant/llm.py` when
            `LLM_BASE_URL` or `LLM_API_KEY` is set in the environment, with
            strict JSON grounding and section-ID validation.
```

### Project Structure

```
az4c-l4-hr-assistant/
├── assistant/
│   ├── __init__.py       # Exports `answer` (starter interface preserved)
│   ├── __main__.py       # Interactive CLI & single-question runner
│   ├── chunker.py        # Markdown section parser, Appendix A filter, Appendix B extractor
│   ├── llm.py            # OpenAI-compatible client (starter file preserved)
│   ├── qa.py             # `handbook_path`, `load_handbook`, `answer`, guards & synthesis
│   └── retriever.py      # Pure-Python Hybrid Retriever (BM25 + TF-IDF + RRF)
├── data/
│   └── generate.py       # Personalized handbook & sample QA generator
├── scripts/
│   └── benchmark.py      # Reproducible ablation study for RESEARCH.md
├── tests/
│   ├── test_sample.py    # Starter sample tests (8 tests)
│   └── test_assistant.py # Extended 42-test suite (40 eval cases + structural/unseen tests)
├── app.py                # Optional zero-dependency Explainable Web UI (http://127.0.0.1:8000)
├── conftest.py
├── requirements.txt
├── RESEARCH.md           # Chunking, retrieval, abstention & accuracy analysis
└── README.md
```

---

## Installation & Setup

Requires **Python 3.10+** (tested on Python 3.14 on Windows). No heavy ML downloads or API keys are required.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate your personalized handbook and sample QA
python data/generate.py --me your.email@example.com
```

---

## How to Run

### 1. Run all tests (50 tests: 8 sample + 42 extended)

```bash
python -m pytest -v
```

### 2. Run the Research Benchmark (reproduces `RESEARCH.md` numbers)

```bash
python scripts/benchmark.py
```

### 3. Run the Explainable Web UI (Zero Extra Dependencies)

```bash
python app.py
# Open http://127.0.0.1:8000 in your browser
```

Shows live grounded answers, section citations, latency, guardrail status, and the top-3 retrieved sections with BM25, TF-IDF, and RRF scores.

### 4. Run the Assistant from the Command Line

```bash
# Single question (JSON output)
python -m assistant "How many casual leaves do I get in a year?"
python -m assistant "What is the hotel limit per night for grade G2 in India?"
python -m assistant "Does the company pay for my gym membership?"

# Interactive REPL mode
python -m assistant
```

### 4. Use from Python (Grading Interface)

```python
from assistant import answer

print(answer("How many earned leaves do I get in a year?"))
# {'answer': 'Every employee gets ... days of earned leave (EL) in a leave year. ...', 'section': '4.2 Earned leave'}

print(answer("Does the company pay for my gym?"))
# {'answer': 'The handbook does not cover this. Please ask HR.', 'section': None}
```

### 5. Optional: Run with an OpenAI-Compatible LLM (Ollama or Azure OpenAI)

```bash
# Example with local Ollama
set LLM_BASE_URL=http://localhost:11434/v1
set LLM_MODEL=llama3.2
python -m assistant "How many days a week can I work from home?"
```

Never commit API keys or `.env` files.

---

## Your Notes

### What was hard and how I solved it

1. **Preventing false matches on uncovered questions ("free bus", "gym", "parking"):** Early keyword retrieval matched `"Is there a free bus from the railway station to the office?"` to `19.5 Pantry` because of `"free"` and `"office"`. I solved this by combining score thresholds with an **out-of-vocabulary (OOV) content-word check** against the handbook corpus so questions whose core subject nouns do not exist in the handbook reliably abstain with `"Please ask HR"`.
2. **Avoiding chapter-title bleed across sibling sections:** `"How long is probation?"` initially matched `13.4 Long service awards` because `"long"` appeared in the title and `"probation"` appeared in Chapter 13's heading. Removing chapter titles from BM25 term counts, boosting exact section titles 4×, and filtering generic duration/quantity modifiers (`long`, `maximum`, `percentage`) fixed this cleanly.
3. **Handling Markdown tables and superseded policies:** Tables (travel grades, notice periods, insurance) are parsed into structured readable sentences so grade-specific queries (`G2`, `manager`) extract the exact row. Superseded policies in `Appendix A` are excluded at index time so they can never be returned.

### Limitations & What I Would Improve with More Time

- **Deep semantic paraphrases without an LLM:** In offline mode, very indirect phrasing that shares neither stems nor synonym-map entries with the handbook could abstain. Adding a lightweight local ONNX embedding model as a third RRF signal would further improve recall.
- **Multi-hop arithmetic:** Questions requiring combining numbers across two different sections (e.g., calculating a 20% Mumbai uplift on a G2 hotel limit) work best when an LLM is configured; deterministic mode currently reports both facts directly rather than computing the arithmetic.

### Honest Disclosure of AI Tool Usage

- I used an AI coding assistant (Google Antigravity / Gemini) to help design the modular architecture (`chunker.py`, `retriever.py`, `qa.py`), draft unit tests and the benchmark script, debug edge cases (such as OOV abstention and table row extraction), and polish documentation.
- Every file, test, and benchmark number was executed and verified locally on my machine, and I understand every component of the codebase well enough to explain and walk through it in the submission video.
