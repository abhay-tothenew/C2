"""Developer smoke test: print top hits and reranker scores for a handful of queries.

    python scripts/smoke_retrieval.py
    python scripts/smoke_retrieval.py hr "What is the severance formula?"
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ska.auth import Principal  # noqa: E402
from ska.index import build_or_load_index  # noqa: E402
from ska.models import build_embedder, build_reranker  # noqa: E402
from ska.retrieval import Retriever  # noqa: E402

QUERIES = [
    ("engineering", "How many vacation days do I get per year?"),
    ("engineering", "What is the hotel limit when I travel to London?"),
    ("engineering", "What is the salary band for Level 5?"),
    ("hr", "What is the salary band for Level 5?"),
    ("hr", "What is the severance formula?"),
    ("engineering", "What is the capital of France?"),
    ("engineering", "How fast must I acknowledge a page?"),
    ("finance", "What discount can a sales rep give?"),
    ("engineering", "What is the wifi password?"),
]

if __name__ == "__main__":
    emb, rr = build_embedder("fastembed"), build_reranker("cross_encoder")
    from ska.config import DEFAULT_CORPUS_DIR

    index = build_or_load_index(DEFAULT_CORPUS_DIR, Path(tempfile.mkdtemp()), emb)
    print(len(index), "chunks;", emb.name, rr.name)
    retriever = Retriever(index, emb, rr)
    queries = [(sys.argv[1], sys.argv[2])] if len(sys.argv) == 3 else QUERIES
    for team, query in queries:
        print(f"\n[{team}] {query}")
        for h in retriever.search(Principal(team, "smoke"), query, top_k=4):
            print(f"   {h.score:7.2f}  {h.chunk.doc_id} s{h.chunk.section_id} {h.chunk.section_title}")
