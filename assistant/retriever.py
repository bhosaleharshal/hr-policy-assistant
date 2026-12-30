"""Hybrid retrieval engine (BM25 + Word/Char N-gram TF-IDF Cosine + RRF).

Pure Python standard library implementation: fast, deterministic, zero heavy
downloads, and fully explainable.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunker import Section

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "for", "from", "get", "gets", "got",
        "had", "has", "have", "he", "her", "here", "him", "his", "how", "i", "if",
        "in", "into", "is", "it", "its", "just", "may", "me", "might", "my", "no",
        "not", "of", "on", "or", "our", "out", "shall", "she", "should", "so",
        "some", "such", "than", "that", "the", "their", "them", "then", "there",
        "these", "they", "this", "those", "to", "too", "up", "us", "very", "was",
        "we", "were", "what", "when", "where", "which", "who", "whom", "why",
        "will", "with", "would", "you", "your", "company", "tarangini", "softworks",
        "employee", "employees", "handbook", "policy", "policies", "rule", "rules",
        "tell", "please", "give", "know", "need", "want", "take", "taking",
        "long", "much", "many", "often", "far", "also", "about", "around",
        "between", "before", "after", "during", "within", "every", "each",
        "any", "all", "still", "already", "does", "gets", "allowed", "eligible",
        "maximum", "minimum", "value", "percentage", "percent", "goes", "go",
        "provide", "provided", "offer", "offered", "available", "current",
        "happens", "happen",
    }
)

# Light domain synonym map to bridge everyday phrasing to handbook terminology.
SYNONYMS: dict[str, list[str]] = {
    "wfh": ["work", "home", "hybrid", "remote"],
    "remote": ["work", "home", "hybrid"],
    "quit": ["resign", "resignation", "notice", "leave"],
    "resign": ["resignation", "notice", "period"],
    "firing": ["dismissal", "disciplinary"],
    "fired": ["dismissal", "disciplinary"],
    "salary": ["pay", "payroll", "ctc", "payslip"],
    "paycheck": ["salary", "payroll", "payslip"],
    "raise": ["appraisal", "performance", "review"],
    "hike": ["appraisal", "performance", "review"],
    "ram": ["memory", "laptop", "gb"],
    "computer": ["laptop", "equipment"],
    "pc": ["laptop", "equipment"],
    "phone": ["mobile", "allowance"],
    "cellphone": ["mobile", "phone", "allowance"],
    "wifi": ["internet", "home", "allowance"],
    "broadband": ["internet", "home", "allowance"],
    "doctor": ["medical", "certificate", "sick"],
    "ill": ["sick", "illness", "medical"],
    "unwell": ["sick", "illness"],
    "wedding": ["marriage", "leave"],
    "funeral": ["bereavement", "death", "family"],
    "dad": ["paternity", "parent", "parents"],
    "father": ["paternity", "parent", "parents"],
    "mom": ["maternity", "parent", "parents"],
    "mother": ["maternity", "parent", "parents"],
    "baby": ["maternity", "paternity", "child"],
    "pregnant": ["maternity", "pregnancy"],
    "vacation": ["earned", "leave", "casual"],
    "pto": ["earned", "leave", "casual"],
    "holidays": ["holiday", "public", "floating"],
    "cab": ["taxi", "auto", "night", "shift"],
    "uber": ["taxi", "local", "travel"],
    "ola": ["taxi", "local", "travel"],
    "petrol": ["vehicle", "car", "km", "fuel"],
    "mileage": ["vehicle", "car", "km", "rate"],
    "certification": ["learning", "course", "exam"],
    "course": ["learning", "certification", "training"],
    "bribe": ["gift", "bribery", "ethics"],
    "harass": ["harassment", "internal", "committee"],
    "clothes": ["dress", "code", "casual"],
    "attire": ["dress", "code"],
    "counseling": ["counselling", "eap", "assistance"],
    "therapy": ["counselling", "eap", "assistance"],
    "mental": ["counselling", "eap", "wellbeing"],
    "compoff": ["compensatory", "weekend"],
    "overtime": ["weekend", "compensatory"],
    "fnf": ["full", "final", "settlement"],
    "pf": ["provident", "fund"],
    "tax": ["income", "declaration", "form"],
    "ijp": ["internal", "job", "move"],
    "abroad": ["outside", "india", "international"],
    "overseas": ["outside", "india", "international"],
    "foreign": ["outside", "india", "international"],
    "jeans": ["dress", "code", "casual", "friday"],
    "tshirt": ["dress", "code", "casual", "friday"],
    "stress": ["counselling", "eap", "assistance"],
    "macbook": ["laptop", "equipment"],
    "notebook": ["laptop", "equipment"],
    "leaving": ["notice", "period", "resign", "settlement"],
}


def normalize_text(text: str) -> str:
    """Lowercase, normalize Indian currency commas (₹1,50,000 -> 150000), collapse spaces."""
    s = text.lower().replace("₹", " ")
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    return s


def stem_token(tok: str) -> str:
    """Very light, predictable suffix normalization for English HR terms."""
    if len(tok) <= 3 or tok.isdigit():
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 5:
        base = tok[:-3]
        if base.endswith("tt") or base.endswith("nn") or base.endswith("pp"):
            base = base[:-1]
        return base
    if tok.endswith("ed") and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("es") and len(tok) > 4 and tok[-3] in "sxzho":
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith("ss") and len(tok) > 3:
        return tok[:-1]
    return tok


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize text into normalized, lightly stemmed words."""
    norm = normalize_text(text)
    raw = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", norm)
    tokens: list[str] = []
    for tok in raw:
        if remove_stopwords and tok in STOPWORDS:
            continue
        tokens.append(stem_token(tok))
    return tokens


def expand_query_tokens(
    query: str,
    abbreviations: dict[str, str] | None = None,
) -> list[str]:
    """Tokenize query and expand handbook abbreviations and common HR synonyms."""
    norm = normalize_text(query)
    raw_words = re.findall(r"[a-z0-9&]+(?:\.[0-9]+)?", norm)
    tokens = tokenize(query, remove_stopwords=True)
    extra: list[str] = []
    abbrevs = abbreviations or {}
    for w in raw_words:
        if w in abbrevs:
            extra.extend(tokenize(abbrevs[w], remove_stopwords=True))
        stemmed = stem_token(w)
        if w in SYNONYMS:
            extra.extend(stem_token(s) for s in SYNONYMS[w])
        elif stemmed in SYNONYMS:
            extra.extend(stem_token(s) for s in SYNONYMS[stemmed])
    return tokens + extra


def _char_ngrams(text: str, n: int = 4) -> list[str]:
    clean = re.sub(r"[^a-z0-9 ]+", " ", normalize_text(text))
    clean = " ".join(clean.split())
    if len(clean) < n:
        return [clean] if clean else []
    return [clean[i : i + n] for i in range(len(clean) - n + 1)]


@dataclass(frozen=True)
class RetrievalResult:
    section: Section
    score: float
    bm25_score: float
    tfidf_score: float
    overlap_ratio: float


class BM25Index:
    """Okapi BM25 index with 4x section-title boost and phrase bigrams."""

    def __init__(self, sections: list[Section], k1: float = 1.5, b: float = 0.75) -> None:
        self.sections = sections
        self.k1 = k1
        self.b = b
        self.doc_freqs: Counter[str] = Counter()
        self.doc_terms: list[Counter[str]] = []
        self.doc_lens: list[int] = []

        for sec in sections:
            # Weight section title 4x alongside body; include bigrams for multi-word precision
            title_toks = tokenize(sec.title, remove_stopwords=True)
            body_toks = tokenize(sec.body, remove_stopwords=True)
            title_bi = [f"{title_toks[i]}_{title_toks[i+1]}" for i in range(len(title_toks) - 1)]
            body_bi = [f"{body_toks[i]}_{body_toks[i+1]}" for i in range(len(body_toks) - 1)]
            combined = title_toks * 4 + title_bi * 4 + body_toks + body_bi
            counts = Counter(combined)
            self.doc_terms.append(counts)
            self.doc_lens.append(len(combined) or 1)
            for term in counts:
                self.doc_freqs[term] += 1

        self.n_docs = len(sections) or 1
        self.avg_dl = sum(self.doc_lens) / self.n_docs

    def score_all(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * len(self.sections)
        if not query_tokens:
            return scores
        q_bi = [f"{query_tokens[i]}_{query_tokens[i+1]}" for i in range(len(query_tokens) - 1)]
        q_counts = Counter(query_tokens + q_bi)
        for idx, terms in enumerate(self.doc_terms):
            dl = self.doc_lens[idx]
            s = 0.0
            for term, qf in q_counts.items():
                tf = terms.get(term, 0)
                if tf == 0:
                    continue
                df = self.doc_freqs.get(term, 0)
                idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avg_dl)
                s += idf * (tf * (self.k1 + 1.0) / denom) * (1.0 + 0.2 * (qf - 1))
            scores[idx] = s
        return scores


class TfidfIndex:
    """Word unigram + bigram + character 4-gram TF-IDF cosine similarity index."""

    def __init__(self, sections: list[Section]) -> None:
        self.sections = sections
        self.df: Counter[str] = Counter()
        self.doc_vecs: list[dict[str, float]] = []
        self.doc_norms: list[float] = []

        raw_docs: list[Counter[str]] = []
        for sec in sections:
            feats = self._extract_features(f"{sec.title} {sec.title} {sec.chapter_title} {sec.body}")
            raw_docs.append(feats)
            for f in feats:
                self.df[f] += 1

        n_docs = len(sections) or 1
        self.idf = {f: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0 for f, df in self.df.items()}

        for feats in raw_docs:
            vec = {f: (1.0 + math.log(c)) * self.idf[f] for f, c in feats.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.doc_vecs.append(vec)
            self.doc_norms.append(norm)

    @staticmethod
    def _extract_features(text: str) -> Counter[str]:
        toks = tokenize(text, remove_stopwords=True)
        bigrams = [f"{toks[i]}_{toks[i+1]}" for i in range(len(toks) - 1)]
        cgrams = [f"c:{g}" for g in _char_ngrams(" ".join(toks), 4)]
        counts: Counter[str] = Counter()
        for t in toks:
            counts[f"w:{t}"] += 2
        for b in bigrams:
            counts[f"b:{b}"] += 2
        for c in cgrams:
            counts[c] += 1
        return counts

    def score_all(self, query_text: str) -> list[float]:
        q_feats = self._extract_features(query_text)
        if not q_feats:
            return [0.0] * len(self.sections)
        q_vec = {f: (1.0 + math.log(c)) * self.idf.get(f, 0.0) for f, c in q_feats.items() if f in self.idf}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0.0:
            return [0.0] * len(self.sections)

        scores: list[float] = []
        for vec, norm in zip(self.doc_vecs, self.doc_norms):
            dot = sum(qv * vec.get(f, 0.0) for f, qv in q_vec.items())
            scores.append(dot / (q_norm * norm))
        return scores


class HybridRetriever:
    """Combines BM25 and TF-IDF via Reciprocal Rank Fusion + normalized score fusion."""

    def __init__(self, sections: list[Section], abbreviations: dict[str, str] | None = None) -> None:
        self.sections = sections
        self.abbreviations = abbreviations or {}
        self.bm25 = BM25Index(sections)
        self.tfidf = TfidfIndex(sections)
        self.sec_token_sets = [
            set(tokenize(f"{s.title} {s.chapter_title} {s.body}", remove_stopwords=True))
            for s in sections
        ]

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid") -> list[RetrievalResult]:
        if not self.sections:
            return []

        raw_q_tokens = tokenize(query, remove_stopwords=True)
        expanded_tokens = expand_query_tokens(query, self.abbreviations)
        expanded_text = " ".join(expanded_tokens) if expanded_tokens else query

        bm25_scores = self.bm25.score_all(expanded_tokens)
        tfidf_scores = self.tfidf.score_all(expanded_text)

        if mode == "bm25":
            combined = bm25_scores
        elif mode == "tfidf":
            combined = tfidf_scores
        else:
            # Reciprocal Rank Fusion + normalized score blend
            n = len(self.sections)
            bm25_order = sorted(range(n), key=lambda i: bm25_scores[i], reverse=True)
            tfidf_order = sorted(range(n), key=lambda i: tfidf_scores[i], reverse=True)
            bm25_rank = {idx: r + 1 for r, idx in enumerate(bm25_order)}
            tfidf_rank = {idx: r + 1 for r, idx in enumerate(tfidf_order)}

            max_bm25 = max(bm25_scores) or 1.0
            max_tfidf = max(tfidf_scores) or 1.0
            combined = []
            for i in range(n):
                rrf = (1.0 / (60.0 + bm25_rank[i])) + (1.0 / (60.0 + tfidf_rank[i]))
                norm_blend = 0.55 * (bm25_scores[i] / max_bm25) + 0.45 * (tfidf_scores[i] / max_tfidf)
                # Preserve zero-signal documents at 0
                if bm25_scores[i] <= 0.0 and tfidf_scores[i] <= 0.0:
                    combined.append(0.0)
                else:
                    combined.append(0.5 * norm_blend + 15.0 * rrf)

        q_set = set(raw_q_tokens)
        results: list[RetrievalResult] = []
        for i, sec in enumerate(self.sections):
            overlap = (len(q_set & self.sec_token_sets[i]) / len(q_set)) if q_set else 0.0
            results.append(
                RetrievalResult(
                    section=sec,
                    score=combined[i],
                    bm25_score=bm25_scores[i],
                    tfidf_score=tfidf_scores[i],
                    overlap_ratio=overlap,
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]
