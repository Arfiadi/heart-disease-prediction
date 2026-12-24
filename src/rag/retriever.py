"""Hybrid BM25 + TF-IDF cosine retriever with clinical metadata pre-filtering."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_CORPUS_PATH = Path("data/guidelines/cardiovascular_guidelines_v2.json")
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


class GuidelineChunk(BaseModel):
    """Structured guideline chunk returned by the hybrid RAG retriever."""

    chunk_id: str
    guideline_id: str
    year: int
    section: str
    language: str
    risk_tiers: list[str]
    mode: Literal["both", "tier1", "tier2"]
    tags: list[str] = Field(default_factory=list)
    rec_class: str
    evidence_level: str
    text: str
    source_url: str
    score: float = 0.0


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class GuidelineHybridRetriever:
    """Deterministic hybrid retriever combining BM25Okapi and TF-IDF cosine similarity."""

    def __init__(self, corpus_path: Path | str = DEFAULT_CORPUS_PATH) -> None:
        self.corpus_path = Path(corpus_path)
        if not self.corpus_path.exists():
            raise FileNotFoundError(f"Guideline corpus not found: {self.corpus_path}")
        raw_items = json.loads(self.corpus_path.read_text(encoding="utf-8"))
        self.chunks: list[GuidelineChunk] = [GuidelineChunk(**item) for item in raw_items]
        self._documents = [
            f"{c.guideline_id} {c.section} {' '.join(c.tags)} {c.text}" for c in self.chunks
        ]
        self._tokenized_docs = [_tokenize(doc) for doc in self._documents]
        self._bm25 = BM25Okapi(self._tokenized_docs)
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self._tfidf_matrix = self._tfidf.fit_transform(self._documents)

    def retrieve(
        self,
        query: str,
        *,
        risk_tier: str,
        mode: Literal["tier1", "tier2"],
        clinical_tags: list[str] | None = None,
        top_k: int = 5,
    ) -> list[GuidelineChunk]:
        """Retrieve top-k guideline chunks filtered by risk_tier and tier mode."""
        tags_set = {t.lower() for t in (clinical_tags or [])}

        # Metadata pre-filter: match mode & risk_tier first; widen to mode-only if insufficient
        primary_idx = [
            i
            for i, c in enumerate(self.chunks)
            if c.mode in {mode, "both"} and risk_tier in c.risk_tiers
        ]
        if len(primary_idx) < top_k:
            secondary_idx = [
                i
                for i, c in enumerate(self.chunks)
                if i not in primary_idx and c.mode in {mode, "both"}
            ]
            candidate_idx = primary_idx + secondary_idx
        else:
            candidate_idx = primary_idx

        if not candidate_idx:
            candidate_idx = list(range(len(self.chunks)))

        q_tokens = _tokenize(query + " " + " ".join(sorted(tags_set)))
        bm25_scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=float)
        q_vec = self._tfidf.transform([query + " " + " ".join(sorted(tags_set))])
        tfidf_scores = cosine_similarity(q_vec, self._tfidf_matrix).ravel()

        cand_bm25 = bm25_scores[candidate_idx]
        max_bm25 = float(np.max(cand_bm25)) if cand_bm25.size else 0.0
        cand_tfidf = tfidf_scores[candidate_idx]
        max_tfidf = float(np.max(cand_tfidf)) if cand_tfidf.size else 0.0

        scored: list[tuple[float, str, int]] = []
        for idx in candidate_idx:
            b_norm = (bm25_scores[idx] / max_bm25) if max_bm25 > 0 else 0.0
            t_norm = (tfidf_scores[idx] / max_tfidf) if max_tfidf > 0 else 0.0
            chunk = self.chunks[idx]
            chunk_tags = {t.lower() for t in chunk.tags}
            tag_overlap = (
                len(tags_set & chunk_tags) / max(len(tags_set), 1) if tags_set else 0.0
            )
            combined = 0.55 * b_norm + 0.45 * t_norm + 0.15 * tag_overlap
            scored.append((float(combined), chunk.chunk_id, idx))

        scored.sort(key=lambda item: (-item[0], item[1]))
        selected_indices = [idx for _, _, idx in scored[:top_k]]
        score_map = {idx: round(sc, 4) for sc, _, idx in scored}

        # Safety guarantee: always include severe_htn chunk when severe_htn flag is active
        if "severe_htn" in tags_set:
            htn_indices = [
                i for i, c in enumerate(self.chunks) if "severe_htn" in {t.lower() for t in c.tags}
            ]
            for h_idx in htn_indices:
                if h_idx not in selected_indices:
                    if len(selected_indices) >= top_k:
                        selected_indices[-1] = h_idx
                    else:
                        selected_indices.append(h_idx)
                    score_map.setdefault(h_idx, 1.0)
                    break

        results: list[GuidelineChunk] = []
        for idx in selected_indices:
            results.append(self.chunks[idx].model_copy(update={"score": score_map[idx]}))
        results.sort(key=lambda c: (-c.score, c.chunk_id))
        return results
