import json
import secrets
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ska.audit import AuditLog  # noqa: E402
from ska.auth import KeyStore, Principal, hash_key  # noqa: E402
from ska.config import PRINCIPAL_TEAMS, Settings  # noqa: E402
from ska.service import KnowledgeService  # noqa: E402


@pytest.fixture(scope="session")
def raw_keys() -> dict[str, str]:
    """One random key per team, generated for the test run only."""
    return {team: "ksa_" + secrets.token_urlsafe(32) for team in PRINCIPAL_TEAMS}


@pytest.fixture(scope="session")
def settings(tmp_path_factory, raw_keys) -> Settings:
    tmp = tmp_path_factory.mktemp("ska")
    records = [{"key_id": f"{t}-key", "team": t, "hash": hash_key(k)} for t, k in raw_keys.items()]
    return Settings(
        corpus_dir=ROOT / "ingested_files" / "sample_docs",
        data_dir=tmp / "data",
        audit_log_path=tmp / "audit.jsonl",
        keys_file=tmp / "api_keys.json",
        api_keys=json.dumps(records),
        embedding_backend="hash",  # fast and offline; the ACL logic is backend independent
        rerank_backend="lexical",
        relevance_threshold=None,
        llm_provider="none",
        llm_model="unused",
    )


@pytest.fixture(scope="session")
def service(settings) -> KnowledgeService:
    return KnowledgeService.from_settings(settings)


@pytest.fixture
def audit_path(settings):
    path = settings.audit_log_path
    path.write_text("") if path.exists() else None
    return path


def principal(team: str) -> Principal:
    return Principal(team, f"{team}-key")
