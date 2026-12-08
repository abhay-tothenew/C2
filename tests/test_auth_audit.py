import json

import pytest

from ska.audit import AuditLog, redact
from ska.auth import KeyStore, extract_api_key, hash_key
from tests.conftest import principal


def test_authenticate_valid_and_invalid_keys(service, raw_keys):
    p = service.keystore.authenticate(raw_keys["finance"])
    assert p is not None and p.team == "finance" and p.key_id == "finance-key"
    assert service.keystore.authenticate("ksa_not-a-real-key") is None
    assert service.keystore.authenticate("") is None and service.keystore.authenticate(None) is None


def test_keystore_holds_hashes_only(settings, raw_keys):
    for raw in raw_keys.values():
        assert raw not in settings.api_keys
    assert hash_key(raw_keys["hr"]) in settings.api_keys


def test_malformed_key_records_are_rejected():
    with pytest.raises(ValueError):
        KeyStore([{"key_id": "x", "team": "marketing", "hash": "0" * 64}])
    with pytest.raises(ValueError):
        KeyStore([{"key_id": "x", "team": "hr", "hash": "not-a-digest"}])


def test_extract_api_key_from_either_header():
    assert extract_api_key({"x-api-key": "abc"}) == "abc"
    assert extract_api_key({"authorization": "Bearer abc"}) == "abc"
    assert extract_api_key({"authorization": "Basic abc"}) is None
    assert extract_api_key({}) is None


def test_audit_records_required_fields_and_no_secrets(service, audit_path, raw_keys):
    key = raw_keys["hr"]
    service.search_knowledge(principal("hr"), f"severance formula {key}", top_k=3)
    service.get_document_section(principal("hr"), "hr-salary-bands", "band-structure", None)
    service.list_sources(principal("hr"))
    service.ask(principal("hr"), "What is the annual base salary range for Band D?")
    raw = audit_path.read_text(encoding="utf-8")
    assert key not in raw and "ksa_" + key[4:12] not in raw
    entries = [json.loads(line) for line in raw.splitlines()]
    assert [e["tool"] for e in entries] == ["search_knowledge", "get_document_section", "list_sources", "ask"]
    for e in entries:
        assert {"ts", "team", "tool", "query", "outcome", "request_id", "key_id"} <= e.keys()
        assert e["team"] == "hr" and e["key_id"] == "hr-key"
    assert "[REDACTED_KEY]" in entries[0]["query"]


def test_audit_never_contains_restricted_content(service, audit_path):
    service.search_knowledge(principal("engineering"), "Who must approve raises above 8 percent?", top_k=5)
    service.get_document_section(principal("engineering"), "hr-salary-bands", "band-structure", None)
    service.ask(principal("engineering"), "Who must approve raises above 8 percent?")
    raw = audit_path.read_text(encoding="utf-8")
    assert "130,000" not in raw and "hr-salary-bands" in raw  # the *query* is logged, never the content
    for line in raw.splitlines():
        entry = json.loads(line)
        assert entry["outcome"] in {"no_results", "not_found", "refused"}


def test_unauthorized_calls_are_logged_without_the_presented_key(service, audit_path):
    service.log_unauthorized("ask")
    entry = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["team"] == "unknown" and entry["outcome"] == "unauthorized" and entry["query"] == ""


def test_redact_truncates_and_scrubs():
    assert "ksa_" not in redact("my key is ksa_abcdefghijklmnopqrstuvwxyz123456")
    assert len(redact("x" * 2000)) == 500


def test_audit_log_without_file_does_not_fail():
    AuditLog(None).record(team="hr", tool="t", query="q", outcome="ok")
