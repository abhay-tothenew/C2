"""Export the LangGraph agent diagram to docs/graph.mmd (Mermaid) and docs/graph.png (best effort).

    python scripts/export_graph.py

The PNG is rendered by LangGraph through mermaid.ink, so it needs network access; the
Mermaid source is always written (GitHub renders it directly from the README).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ska.agent import build_graph  # noqa: E402
from ska.models import LexicalReranker  # noqa: E402


class _NoRetriever:
    reranker = LexicalReranker()
    relevance_threshold = 0.0


if __name__ == "__main__":
    docs = Path(__file__).resolve().parent.parent / "docs"
    docs.mkdir(exist_ok=True)
    drawable = build_graph(_NoRetriever()).get_graph()
    (docs / "graph.mmd").write_text(drawable.draw_mermaid(), encoding="utf-8")
    print("wrote docs/graph.mmd")
    try:
        (docs / "graph.png").write_bytes(drawable.draw_mermaid_png())
        print("wrote docs/graph.png")
    except Exception as exc:
        print(f"PNG not written ({type(exc).__name__}); use the Mermaid file instead")
