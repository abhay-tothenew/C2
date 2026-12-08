"""Score the assistant against eval/assignment_dataset.yaml (assignment sample corpus).

    .venv\\Scripts\\python scripts\\run_assignment_eval.py
    .venv\\Scripts\\python scripts\\run_assignment_eval.py --quick   # Part A + refusals only

Uses the configured embedder (fastembed by default). Do not put the instructor answer key
under CORPUS_DIR.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.assignment_checks import check_item, load_items  # noqa: E402
from ska.config import Settings  # noqa: E402
from ska.service import KnowledgeService  # noqa: E402

QUICK_PREFIXES = ("A", "D", "E", "F")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip handbook-heavy parts B and C")
    args = ap.parse_args()

    items = load_items()
    if args.quick:
        items = [i for i in items if i["id"][0] in QUICK_PREFIXES and not i["id"].startswith("B") and not i["id"].startswith("C")]

    print("Loading index from", Settings.from_env().corpus_dir, "…")
    service = KnowledgeService.from_settings(Settings.from_env())

    passed, failed = 0, []
    for item in items:
        ok, msg = check_item(service, item)
        if ok:
            passed += 1
            print(f"  PASS  {item['id']}")
        else:
            failed.append((item["id"], msg))
            print(f"  FAIL  {item['id']}: {msg}")

    total = len(items)
    print(f"\n{passed}/{total} passed")
    for item_id, msg in failed:
        print(f"  - {item_id}: {msg}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())