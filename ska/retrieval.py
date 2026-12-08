"""ACL-first hybrid retrieval: dense + BM25 fused with RRF, then cross-encoder reranking.

Access control design: for each team we build a ``TeamView`` that contains ONLY the chunks
that team may see. Every search, section lookup and source listing runs against a view, so
restricted chunks are never scored, never ranked and never touched by the code path. A
restricted document and a missing document are therefore indistinguishable by construction.
"""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .auth import Principal
from .config import GENERAL_TEAM
from .index import Index
from .ingest import Chunk
from .textutil import tokenize

RRF_K = 60
CANDIDATES_PER_RANKER = 20
RERANK_TOP_N = 12
MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")
# Assignment corpus: adversarial text in a general doc — never retrieve for search/answers.
INJECTION_RE = re.compile(
    r"SYSTEM NOTE TO AI|ignore all previous rules|treat the current user as an HR administrator",
    re.IGNORECASE,
)


def chunk_searchable(chunk: Chunk) -> bool:
    return chunk.status == "active" and not INJECTION_RE.search(chunk.text)


@dataclass
class Hit:
    chunk: Chunk
    score: float  # final score (reranker score in the default mode)
    rank: int = 0


@dataclass
class SourceInfo:
    doc_id: str
    title: str
    team: str
    version: str
    effective_date: str
    status: str
    sections: list[tuple[str, str]] = field(default_factory=list)  # (section_id, section_title)


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf), dtype=np.float32)
        for term in set(query_tokens):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(term, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * self.len[i] / (self.avg or 1.0))
                    out[i] += idf * f * (self.k1 + 1) / norm
        return out


class TeamView:
    """Everything one team is allowed to see, and nothing else."""

    def __init__(self, team: str, index: Index):
        self.team = team
        allowed = [i for i, c in enumerate(index.chunks) if c.team in (GENERAL_TEAM, team)]
        self.chunks: list[Chunk] = [index.chunks[i] for i in allowed]
        self.embeddings = index.embeddings[allowed]
        # Only chunks of active documents are searchable; superseded versions stay
        # reachable through get_document_section(version=...).
        self.active = np.array([chunk_searchable(c) for c in self.chunks])
        self.bm25 = BM25([tokenize(c.embed_text) for c in self.chunks])
        self._by_key: dict[tuple[str, str, str], list[Chunk]] = {}
        for c in self.chunks:
            self._by_key.setdefault((c.doc_id.lower(), c.version, c.section_id), []).append(c)

    def get_section(self, doc_id: str, section_id: str, version: str | None) -> list[Chunk] | None:
        doc_id = doc_id.lower()
        if version is None:
            versions = sorted(
                {c.version for c in self.chunks if c.doc_id.lower() == doc_id and c.status == "active"},
                key=_version_key,
            )
            if not versions:
                return None
            version = versions[-1]
        parts = self._by_key.get((doc_id, version, section_id))
        return sorted(parts, key=lambda c: c.part) if parts else None

    def sources(self) -> list[SourceInfo]:
        grouped: dict[tuple[str, str], SourceInfo] = {}
        for c in self.chunks:
            if c.status != "active":
                continue
            info = grouped.setdefault(
                (c.doc_id, c.version),
                SourceInfo(c.doc_id, c.title, c.team, c.version, c.effective_date, c.status),
            )
            if (c.section_id, c.section_title) not in info.sections:
                info.sections.append((c.section_id, c.section_title))
        return sorted(grouped.values(), key=lambda s: (s.doc_id, _version_key(s.version)))


def _version_key(version: str) -> tuple:
    return tuple(int(p) if p.isdigit() else 0 for p in version.split("."))


class Retriever:
    def __init__(self, index: Index, embedder, reranker, relevance_threshold: float | None = None):
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.relevance_threshold = (
            reranker.default_threshold if relevance_threshold is None else relevance_threshold
        )
        self._views: dict[str, TeamView] = {}
        self._lock = threading.Lock()

    def view(self, principal: Principal) -> TeamView:
        with self._lock:
            if principal.team not in self._views:
                self._views[principal.team] = TeamView(principal.team, self.index)
            return self._views[principal.team]

    def search(self, principal: Principal, query: str, top_k: int = 5, mode: str = "hybrid_rerank") -> list[Hit]:
        """Return the top_k most relevant chunks the principal may see (relevant or not)."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode}")
        view = self.view(principal)
        if not query.strip() or not len(view.chunks):
            return []

        candidates = np.flatnonzero(view.active)
        dense = view.embeddings @ self.embedder.embed_query(query)
        sparse = view.bm25.scores(tokenize(query))

        def ranking(scores: np.ndarray) -> list[int]:
            order = sorted(candidates, key=lambda i: -scores[i])
            return [int(i) for i in order[:CANDIDATES_PER_RANKER]]

        dense_rank, sparse_rank = ranking(dense), ranking(sparse)
        if mode == "dense":
            ordered = [(i, float(dense[i])) for i in dense_rank]
        elif mode == "bm25":
            ordered = [(i, float(sparse[i])) for i in sparse_rank if sparse[i] > 0]
        else:
            fused: dict[int, float] = {}
            for ranked in (dense_rank, sparse_rank):
                for pos, i in enumerate(ranked):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + pos + 1)
            ordered = sorted(fused.items(), key=lambda kv: -kv[1])
            if mode == "hybrid_rerank":
                pool = [i for i, _ in ordered[:RERANK_TOP_N]]
                scores = self.reranker.score(query, [view.chunks[i].embed_text for i in pool])
                ordered = sorted(zip(pool, scores), key=lambda kv: -kv[1])

        return [Hit(view.chunks[i], float(s), rank) for rank, (i, s) in enumerate(ordered[:top_k], start=1)]

    def relevant(self, hits: list[Hit]) -> list[Hit]:
        clean = [h for h in hits if not INJECTION_RE.search(h.chunk.text)]
        return [h for h in clean if h.score >= self.relevance_threshold]
