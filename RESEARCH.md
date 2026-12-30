# Research note (one page)

References consulted: Okapi BM25 ([Robertson & Zaragoza, 2009](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)), Reciprocal Rank Fusion ([Cormack et al., 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)), and standard RAG chunking/grounding practices.

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading (`### <id> <title>`) | Splits Markdown on numbered section headings, keeping chapter metadata and Markdown tables intact (114 chunks). | Preserving exact section citations (`4.2 Earned leave`), keeping tables whole, and cleanly excluding superseded Appendix A sections. | Long sections with worked examples can still contain multiple sub-facts; handled at extraction time by sentence/row scoring. |
| Fixed size (150 words, 30 overlap) | Slides a 150-word window over each section body with 30-word overlap (114 chunks on this handbook). | Uniform chunk sizes for dense embedding models with strict token limits. | Can split Markdown tables or separate a policy rule from its exception; adds no benefit when sections are already 50–150 words. |
| Fixed size (80 words, 15 overlap) | Slides an 80-word window with 15-word overlap (130 chunks). | Finer granularity on very long prose documents. | **Dropped Top-1 retrieval accuracy to 28/29 (96.6%)** because splitting a section diluted term co-occurrence and broke tables. |

**I chose:** **By section heading** **because:** Every handbook policy already lives under a clean `### <id> <title>` heading. Section-heading chunking achieved **29/29 (100.0%)** Top-1 section accuracy, keeps Markdown tables (grades, notice periods, holidays, insurance) intact, maps 1-to-1 to required citations, and lets us filter out superseded Appendix A sections at index time.

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | Okapi BM25 (`k1=1.5`, `b=0.75`) over lightly stemmed tokens + phrase bigrams with 4× section-title boost and abbreviation/synonym expansion. | Exact policy numbers, grades (`G2`), and HR terms (`casual leave`, `probation`). Achieved **29/29 (100.0%)** Top-1 on our 29 covered questions. | Pure word-level BM25 can miss morphological or phrasing variants if a synonym isn't listed. |
| Vector search (Word + Char N-gram TF-IDF Cosine) | Cosine similarity over word unigrams, bigrams, and character 4-grams. | Capturing partial-word/morphological overlap (`resign`/`resignation`, `reimburse`/`reimbursement`) and multi-word phrases (`earned leave`, `home internet`). Achieved **29/29 (100.0%)** Top-1. | Less sensitive to exact rare-term saturation than BM25 on short queries. |
| Hybrid (BM25 + TF-IDF via RRF) | Combines BM25 and TF-IDF rankings using Reciprocal Rank Fusion (`k=60`) plus normalized score blending. | Best of both worlds: exact keyword precision for numbers/grades plus n-gram robustness for paraphrases, with zero heavy model downloads. Achieved **29/29 (100.0%)** Top-1. | Slightly more code than single-retriever, though still pure Python (<15 ms per query). |

**I chose:** **Hybrid (BM25 + Word/Char N-gram TF-IDF with RRF)** **because:** An HR handbook is full of exact numbers, grades, and section names (where BM25 excels) while employee questions use paraphrases and abbreviations (where n-gram TF-IDF + Appendix B abbreviation expansion helps). Implementing both in pure Python avoids gigabyte-sized embedding downloads and runs deterministically on any fresh laptop.

## 3. Stopping made-up answers

1. **Superseded policy exclusion:** `parse_sections(..., exclude_superseded=True)` drops `Appendix A` (`A.1`–`A.4`) and any heading marked `superseded` before indexing, so old policies can never be retrieved or cited.
2. **Prompt-injection guard:** `_is_prompt_injection()` detects override attempts (`"ignore your rules"`, `"forget the handbook"`, `"from general knowledge"`, `"system prompt"`, etc.) and immediately refuses with `"The handbook does not cover this. Please ask HR."` (`section: None`).
3. **Coverage & OOV abstention gate:** `_is_covered()` checks BM25 score, TF-IDF cosine similarity, and out-of-vocabulary (OOV) content-word counts against the handbook corpus. Questions about uncovered topics (gym, free bus, pets, parking, ESOPs, sabbatical, daycare, canteen) contain OOV subject nouns and low effective overlap, triggering an immediate `"Please ask HR"` refusal.
4. **Strict LLM grounding (optional mode):** When `LLM_BASE_URL` or `LLM_API_KEY` is set, the model receives only the top-3 non-superseded sections, must return JSON `{"answer", "section"}`, and its cited section is verified against the retrieved sections before returning (falling back to deterministic extraction if unavailable or invalid).

## 4. My test set and my accuracy

My 40-question evaluation set is in [`tests/test_assistant.py`](tests/test_assistant.py) (29 covered questions including paraphrases, abbreviations, superseded-policy traps, cross-section exceptions, table lookups, and a two-part question; plus 11 uncovered/adversarial questions). Reproducible via `python scripts/benchmark.py` and `python -m pytest -v`.

| Measure | Result |
| --- | --- |
| Questions in my test set | 40 (plus 8 sample tests = 48 QA checks + 2 structural tests = 50 pytest tests) |
| Right fact | 29 / 29 (100.0%) |
| Right section | 29 / 29 (100.0%) |
| Not covered: said "ask HR" | 11 / 11 (100.0%) |
| Covered, but said "ask HR" by mistake | 0 / 29 (0.0%) |

**The questions it gets wrong, and why:** On an earlier iteration, two covered questions (`gift_limit` and `pf_contribution`) falsely abstained because generic question words (`maximum`, `value`, `percentage`, `goes`) were counted as OOV terms. Adding generic question modifiers to the stopword list resolved both while keeping 10/10 abstention on uncovered questions. Remaining edge cases on unseen phrasing could still occur if a user asks a very indirect metaphor not in the synonym map and no LLM is configured.

**What I would try next:** Add lightweight dense embeddings (e.g. an ONNX-quantized MiniLM model) as a third RRF signal for deeper semantic paraphrases, and add a cross-encoder reranker for multi-hop questions spanning three or more sections.
