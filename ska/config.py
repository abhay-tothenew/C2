"""Runtime configuration, read once from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Assignment-provided markdown corpus (override with CORPUS_DIR).
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "ingested_files" / "sample_docs"

# Documents tagged "general" are visible to everyone. Every other tag is a team,
# and a principal sees "general" plus its own team and nothing else.
GENERAL_TEAM = "general"
TEAMS = ("hr", "finance", "engineering", "it", "sales")
PRINCIPAL_TEAMS = (GENERAL_TEAM, *TEAMS)

# One and the same reply for "restricted" and "does not exist" (see README).
NOT_FOUND_MESSAGE = (
    "I don't know. I couldn't find an answer to that in the documents available to you."
)
SECTION_NOT_FOUND_MESSAGE = "No matching document section was found."


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    corpus_dir: Path
    data_dir: Path
    audit_log_path: Path
    keys_file: Path
    api_keys: str  # optional JSON list of key records (hashes only); overrides keys_file
    embedding_backend: str  # "fastembed" | "hash"
    rerank_backend: str  # "cross_encoder" | "lexical"
    relevance_threshold: float | None  # None -> default for the active reranker
    llm_provider: str  # "none" | "anthropic" | "gemini"
    llm_model: str
    max_question_chars: int = 1000

    @classmethod
    def from_env(cls) -> "Settings":
        threshold = os.environ.get("RELEVANCE_THRESHOLD")
        provider = _env("LLM_PROVIDER", "none")
        if provider == "gemini":
            default_model = "gemini-3.5-flash"
        else:
            default_model = "claude-sonnet-4-5"
        return cls(
            corpus_dir=Path(_env("CORPUS_DIR", str(DEFAULT_CORPUS_DIR))),
            data_dir=Path(_env("DATA_DIR", str(PROJECT_ROOT / "data"))),
            audit_log_path=Path(_env("AUDIT_LOG_PATH", str(PROJECT_ROOT / "logs" / "audit.jsonl"))),
            keys_file=Path(
                _env("API_KEYS_FILE", str(Path(_env("KSA_STATE_DIR", str(PROJECT_ROOT / "state"))) / "api_keys.json"))
            ),
            api_keys=os.environ.get("API_KEYS", ""),
            embedding_backend=_env("EMBEDDING_BACKEND", "fastembed"),
            rerank_backend=_env("RERANK_BACKEND", "cross_encoder"),
            relevance_threshold=float(threshold) if threshold else None,
            llm_provider=provider,
            llm_model=_env("LLM_MODEL", default_model),
        )
