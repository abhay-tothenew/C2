"""Ask the agent directly (no HTTP) as a given team. Handy for demos and debugging.

    python scripts/ask_cli.py --team hr "What is the severance formula?"
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ska.auth import Principal  # noqa: E402
from ska.config import PRINCIPAL_TEAMS, Settings  # noqa: E402
from ska.service import KnowledgeService  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--team", choices=PRINCIPAL_TEAMS, default="general")
    args = parser.parse_args()
    service = KnowledgeService.from_settings(Settings.from_env())
    result = service.ask(Principal(args.team, f"cli-{args.team}"), args.question)
    print(f"[{args.team}] outcome={result.outcome} rewritten={result.rewritten}\n")
    print(result.answer)
