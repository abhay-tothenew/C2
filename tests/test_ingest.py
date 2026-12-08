from pathlib import Path

import pytest

from ska.ingest import load_corpus, parse_document

CORPUS = Path(__file__).resolve().parent.parent / "ingested_files" / "sample_docs"


def test_corpus_has_assignment_documents_with_metadata():
    chunks = load_corpus(CORPUS)
    documents = {(c.doc_id, c.version) for c in chunks}
    assert len(documents) == 12
    for c in chunks:
        assert c.team and c.version and c.effective_date and c.status in ("active", "superseded")
        assert c.section_id and c.section_title and c.text


def test_assignment_team_all_becomes_general():
    chunks = parse_document(CORPUS / "all_code_of_conduct.md")
    assert chunks and all(c.team == "general" for c in chunks)


def test_sections_use_slug_ids_when_headings_are_not_numbered():
    chunks = parse_document(CORPUS / "hr_leave_policy_v2.md")
    assert chunks[0].section_id == "annual-leave"
    assert chunks[0].chunk_id == "hr-leave-policy@2.0#annual-leave"
    assert "24 days" in chunks[0].text and "Sick" not in chunks[0].text


def test_superseded_version_is_kept_with_its_own_metadata():
    chunks = load_corpus(CORPUS)
    versions = {c.version: c.status for c in chunks if c.doc_id == "hr-leave-policy"}
    assert versions == {"1.0": "superseded", "2.0": "active"}


def test_missing_front_matter_is_rejected(tmp_path):
    bad = tmp_path / "bad.md"
    bad.write_text("## 1. Section\ntext", encoding="utf-8")
    with pytest.raises(ValueError, match="front matter"):
        parse_document(bad)


def test_unknown_team_is_rejected(tmp_path):
    bad = tmp_path / "bad.md"
    bad.write_text(
        "---\ndoc_id: X-1\ntitle: T\nteam: marketing\nversion: '1'\ndate: 2026-01-01\nstatus: current\n---\n"
        "## Section\n\ntext\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown team"):
        parse_document(bad)