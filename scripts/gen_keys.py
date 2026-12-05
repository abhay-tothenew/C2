"""Generate one API key per team.

Writes only SHA-256 hashes to the key file (read by the servers). Raw keys are printed once
and optionally saved to a separate, git-ignored file for the operator.

    python scripts/gen_keys.py                    # state/api_keys.json + state/demo_keys.txt
    python scripts/gen_keys.py --if-missing       # no-op when the key file already exists
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEAMS = ("general", "hr", "finance", "engineering", "it", "sales")


def main() -> int:
    ap = argparse.ArgumentParser()
    state = Path(os.environ.get("KSA_STATE_DIR", ROOT / "state"))
    ap.add_argument("--out", type=Path, default=state / "api_keys.json")
    ap.add_argument("--raw-out", type=Path, default=state / "demo_keys.txt")
    ap.add_argument("--if-missing", action="store_true")
    args = ap.parse_args()

    if args.if_missing and args.out.exists():
        print(f"{args.out} already exists; keeping existing keys.")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    records, raw_lines = [], []
    for team in TEAMS:
        raw = "ksa_" + secrets.token_urlsafe(32)
        records.append({"key_id": f"{team}-key", "team": team, "hash": hashlib.sha256(raw.encode()).hexdigest()})
        raw_lines.append(f"{team}={raw}")

    args.out.write_text(json.dumps(records, indent=2), encoding="utf-8")
    args.raw_out.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    try:
        os.chmod(args.raw_out, 0o600)
    except OSError:
        pass
    print(f"Wrote key hashes to {args.out}")
    print("Raw keys (shown once - store them securely, they cannot be recovered from the hashes):")
    print("\n".join(raw_lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
