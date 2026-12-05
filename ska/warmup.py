"""Download the models and build the index. Run at image build time so containers start fast."""

from __future__ import annotations

import logging

from .config import Settings
from .service import KnowledgeService

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    service = KnowledgeService.from_settings(Settings.from_env())
    # Make sure both models are really usable (a silent fallback would hide a build problem).
    assert service.retriever.embedder.name.startswith("fastembed"), "embedding model unavailable"
    assert service.retriever.reranker.name.startswith("cross_encoder"), "reranker model unavailable"
    print(f"Warm-up complete: {len(service.retriever.index)} chunks indexed.")
