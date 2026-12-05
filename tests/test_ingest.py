from pathlib import Path

import pytest

from ska.ingest import load_corpus, parse_document

CORPUS = Path(__file__).resolve().parent.parent / "corpus"


def test_corpus_has_forty_documents_with_metadata():
    chunks = load_corpus(CORPUS)
    documents = {(c.doc_id, c.version) for c in chunks}
    assert len(documents) == 40
    for c in chunks:
        assert c.team and c.version and c.effective_date and c.status
        assert c.section_id and c.section_title and c.text


def test_sections_are_split_with_numeric_ids():
    chunks = parse_document(CORPUS / "general" / "GEN-003_leave-and-holiday-policy.md")
    assert [c.section_id for c in chunks] == ["1", "2", "3", "4", "5"]
    assert chunks[0].section_title == "Annual Leave"
    assert chunks[0].chunk_id == "GEN-003@2.1#1"
    assert "24 days" in chunks[0].text and "Sick" not in chunks[0].text


def test_superseded_version_is_kept_with_its_own_metadata():
    chunks = load_corpus(CORPUS)
    versions = {c.version: c.status for c in chunks if c.doc_id == "GEN-005"}
    assert versions == {"1.0": "superseded", "2.0": "active"}


def test_missing_front_matter_is_rejected(tmp_path):
    bad = tmp_path / "bad.md"
    bad.write_text("## 1. Section\ntext", encoding="utf-8")
    with pytest.raises(ValueError, match="front matter"):
        parse_document(bad)


def test_unknown_team_is_rejected(tmp_path):
    bad = tmp_path / "bad.md"
    bad.write_text(
        "---\ndoc_id: X-1\ntitle: T\nteam: marketing\nversion: '1'\neffective_date: 2026-01-01\nstatus: active\n---\n"
        "## 1. A\ntext\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown team"):
        parse_document(bad)
