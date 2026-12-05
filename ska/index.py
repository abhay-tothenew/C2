"""Persistent chunk + embedding index with a content fingerprint for cache invalidation."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .ingest import Chunk, load_corpus

logger = logging.getLogger("ska.index")


@dataclass
class Index:
    chunks: list[Chunk]
    embeddings: np.ndarray  # (n_chunks, dim), L2-normalised

    def __len__(self) -> int:
        return len(self.chunks)


def corpus_fingerprint(corpus_dir: Path, embedder_name: str) -> str:
    h = hashlib.sha256(embedder_name.encode())
    for path in sorted(corpus_dir.rglob("*.md")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def build_or_load_index(corpus_dir: Path, data_dir: Path, embedder, *, force: bool = False) -> Index:
    data_dir.mkdir(parents=True, exist_ok=True)
    meta_path, emb_path = data_dir / "index_meta.json", data_dir / "embeddings.npy"
    fingerprint = corpus_fingerprint(corpus_dir, embedder.name)

    if not force and meta_path.exists() and emb_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") == fingerprint:
            chunks = [Chunk(**c) for c in meta["chunks"]]
            embeddings = np.load(emb_path)
            if len(chunks) == len(embeddings):
                logger.info("Loaded cached index: %d chunks", len(chunks))
                return Index(chunks, embeddings)

    chunks = load_corpus(corpus_dir)
    embeddings = embedder.embed_documents([c.embed_text for c in chunks])
    np.save(emb_path, embeddings)
    meta_path.write_text(
        json.dumps({"fingerprint": fingerprint, "chunks": [c.to_dict() for c in chunks]}), encoding="utf-8"
    )
    logger.info("Built index: %d chunks from %s", len(chunks), corpus_dir)
    return Index(chunks, embeddings)
