"""Print top rerank score and query-term coverage per evaluation question, to calibrate the grader.

    python scripts/calibrate_grader.py
"""

import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ska.auth import Principal  # noqa: E402
from ska.index import build_or_load_index  # noqa: E402
from ska.models import build_embedder, build_reranker  # noqa: E402
from ska.retrieval import Retriever  # noqa: E402
from ska.textutil import tokenize  # noqa: E402

if __name__ == "__main__":
    items = yaml.safe_load(Path("eval/dataset.yaml").read_text(encoding="utf-8"))
    emb, rr = build_embedder("fastembed"), build_reranker("cross_encoder")
    from ska.config import DEFAULT_CORPUS_DIR

    retriever = Retriever(build_or_load_index(DEFAULT_CORPUS_DIR, Path(tempfile.mkdtemp()), emb), emb, rr)
    rows = []
    for it in items:
        hit = retriever.search(Principal(it["team"], "cal"), it["question"], top_k=1)[0]
        q = set(tokenize(it["question"]))
        cov = len(q & set(tokenize(hit.chunk.embed_text))) / max(len(q), 1)
        should_answer = it["kind"] in ("answerable", "versioned")
        rows.append((hit.score, cov, should_answer, it["id"], f"{hit.chunk.doc_id}#{hit.chunk.section_id}"))
    for score, cov, ans, qid, where in sorted(rows):
        print(f"{score:7.2f}  cov={cov:.2f}  {'ANSWER ' if ans else 'REFUSE '} {qid}  {where}")
