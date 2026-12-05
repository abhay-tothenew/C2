"""API-key authentication. The caller's team comes only from here, never from a question.

The server stores SHA-256 hashes of keys, never the keys themselves. Keys are long random
strings, so a fast hash is sufficient (no brute-force risk as with human passwords).

Key records are produced by scripts/gen_keys.py:
    [{"key_id": "hr-key", "team": "hr", "hash": "<sha256 hex>"}, ...]
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass

from .config import PRINCIPAL_TEAMS, Settings

KEY_PREFIX = "ksa_"
# Used to scrub key-looking strings from anything we log.
KEY_PATTERN = re.compile(r"ksa_[A-Za-z0-9_\-]{16,}")


@dataclass(frozen=True)
class Principal:
    team: str
    key_id: str  # non-secret label such as "hr-key", safe to log


def hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class KeyStore:
    def __init__(self, records: list[dict]):
        self._entries: list[tuple[str, str, str]] = []
        for rec in records:
            key_id, team, digest = rec.get("key_id"), rec.get("team"), rec.get("hash")
            if not key_id or team not in PRINCIPAL_TEAMS:
                raise ValueError(f"Invalid API key record for {key_id!r}: unknown team")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"API key record {key_id!r} does not hold a SHA-256 hex digest")
            self._entries.append((key_id, team, digest))

    @classmethod
    def from_json(cls, text: str) -> "KeyStore":
        return cls(json.loads(text))

    @classmethod
    def from_settings(cls, settings: Settings) -> "KeyStore":
        """Load from the API_KEYS env var (JSON) if set, else from the key file."""
        if settings.api_keys:
            return cls.from_json(settings.api_keys)
        if settings.keys_file.exists():
            return cls.from_json(settings.keys_file.read_text(encoding="utf-8"))
        return cls([])

    def __len__(self) -> int:
        return len(self._entries)

    def authenticate(self, raw_key: str | None) -> Principal | None:
        if not raw_key:
            return None
        candidate = hash_key(raw_key.strip())
        match: tuple[str, str, str] | None = None
        for entry in self._entries:  # no early exit: same work whether or not a key matches
            if hmac.compare_digest(entry[2], candidate):
                match = entry
        return Principal(team=match[1], key_id=match[0]) if match else None


def extract_api_key(headers) -> str | None:
    """Accept ``X-API-Key: <key>`` or ``Authorization: Bearer <key>``."""
    key = headers.get("x-api-key")
    if key:
        return key
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None
