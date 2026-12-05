"""Embedding and reranking backends.

Default: local ONNX models via fastembed (no API key, no network at runtime once cached).
Fallback: a hashing embedder and a lexical reranker, used by tests and when the model
files are unavailable. Score scales differ between backends, so each reranker declares
its own default relevance threshold.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re

import numpy as np

from .textutil import tokenize

logger = logging.getLogger("ska.models")

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashEmbedder:
    """Deterministic bag-of-words + bigram feature hashing. Weak but dependency-free."""

    name = "hash-512"
    dim = 512

    def _vec(self, text: str) -> np.ndarray:
        tokens = tokenize(text)
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        vec = np.zeros(self.dim, dtype=np.float32)
        for feature in features:
            digest = hashlib.md5(feature.encode()).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            vec[idx] += 1.0 if digest[4] & 1 else -1.0
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.vstack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vec(text)[None, :])[0]


class FastEmbedEmbedder:
    name = f"fastembed:{EMBED_MODEL}"

    def __init__(self) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=EMBED_MODEL, cache_dir=os.environ.get("FASTEMBED_CACHE_PATH"))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.vstack(list(self._model.embed(texts))))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(np.vstack(list(self._model.embed([QUERY_PREFIX + text]))))[0]


class LexicalReranker:
    """IDF-free term coverage reranker. Score in [0, 1]."""

    name = "lexical"
    default_threshold = 0.5
    sentence_margin = 0.2
    hit_margin = 0.2

    def score(self, query: str, documents: list[str]) -> list[float]:
        q_terms = set(tokenize(query))
        if not q_terms:
            return [0.0] * len(documents)
        out = []
        for doc in documents:
            d_terms = set(tokenize(doc))
            out.append(len(q_terms & d_terms) / len(q_terms))
        return out


class CrossEncoderReranker:
    """ms-marco MiniLM cross-encoder. Scores are raw logits (roughly -12 .. +10)."""

    name = f"cross_encoder:{RERANK_MODEL}"
    # Calibrated with scripts/calibrate_grader.py on the dev questions: the weakest relevant top
    # hit scores -0.14 and the strongest irrelevant one -0.32. The held-out split in
    # eval/dataset.yaml shows how well this generalises. Recalibrate for your own corpus.
    default_threshold = -0.25
    sentence_margin = 3.0
    hit_margin = 1.5  # extra sections must score within this of the best one to be quoted

    def __init__(self) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=RERANK_MODEL, cache_dir=os.environ.get("FASTEMBED_CACHE_PATH"))

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        return [float(s) for s in self._model.rerank(query, documents)]


def build_embedder(backend: str):
    if backend == "hash":
        return HashEmbedder()
    try:
        return FastEmbedEmbedder()
    except Exception as exc:  # model files missing, no network, unsupported platform
        logger.warning("fastembed embedder unavailable (%s); falling back to hashing embedder", exc)
        return HashEmbedder()


def build_reranker(backend: str):
    if backend == "lexical":
        return LexicalReranker()
    try:
        return CrossEncoderReranker()
    except Exception as exc:
        logger.warning("cross-encoder unavailable (%s); falling back to lexical reranker", exc)
        return LexicalReranker()
