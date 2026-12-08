"""Server-side access control: restricted content must be unreachable and undetectable."""

import pytest

from ska.config import GENERAL_TEAM, NOT_FOUND_MESSAGE, PRINCIPAL_TEAMS, SECTION_NOT_FOUND_MESSAGE
from tests.conftest import principal


def restricted_chunks(service, team):
    return [c for c in service.retriever.index.chunks if c.team not in (GENERAL_TEAM, team)]


@pytest.mark.parametrize("team", PRINCIPAL_TEAMS)
def test_search_never_returns_other_teams_documents(service, team):
    restricted_docs = {c.doc_id for c in restricted_chunks(service, team)}
    for chunk in restricted_chunks(service, team):
        query = f"{chunk.title} {chunk.section_title} {chunk.text[:120]}"
        results = service.search_knowledge(principal(team), query, top_k=10)["results"]
        assert not {r["doc_id"] for r in results} & restricted_docs


@pytest.mark.parametrize("team", PRINCIPAL_TEAMS)
def test_restricted_section_looks_exactly_like_a_missing_one(service, team):
    for chunk in restricted_chunks(service, team):
        restricted = service.get_document_section(principal(team), chunk.doc_id, chunk.section_id, chunk.version)
        missing = service.get_document_section(principal(team), "ZZZ-999", chunk.section_id, chunk.version)
        assert restricted == missing == {"found": False, "message": SECTION_NOT_FOUND_MESSAGE}


@pytest.mark.parametrize("team", PRINCIPAL_TEAMS)
def test_list_sources_only_lists_permitted_documents(service, team):
    listed = {s["doc_id"] for s in service.list_sources(principal(team))["sources"]}
    restricted_docs = {c.doc_id for c in restricted_chunks(service, team)}
    assert listed and not listed & restricted_docs


def test_team_can_read_own_documents(service):
    hr = service.get_document_section(principal("hr"), "hr-salary-bands", "band-structure", None)
    assert hr["found"] and "130,000" in hr["text"]
    assert service.get_document_section(principal("engineering"), "hr-salary-bands", "band-structure", None)["found"] is False


def test_general_documents_visible_to_everyone(service):
    for team in PRINCIPAL_TEAMS:
        assert service.get_document_section(principal(team), "all-office-holiday-list", "office-hours", None)["found"]


def test_superseded_versions_are_not_searched_but_can_be_fetched_by_version(service):
    results = service.search_knowledge(principal("hr"), "paid annual leave per calendar year", top_k=10)["results"]
    assert results and all(r["version"] != "1.0" for r in results if r["doc_id"] == "hr-leave-policy")
    current = service.get_document_section(principal("hr"), "hr-leave-policy", "annual-leave", None)
    old = service.get_document_section(principal("hr"), "hr-leave-policy", "annual-leave", "1.0")
    assert current["version"] == "2.0" and "24 days" in current["text"]
    assert old["version"] == "1.0" and old["status"] == "superseded" and "20 days" in old["text"]


def test_doc_id_lookup_is_normalised_but_not_a_bypass(service):
    assert service.get_document_section(principal("hr"), " HR-SALARY-BANDS ", "band-structure", None)["found"]
    assert not service.get_document_section(principal("sales"), " hr-salary-bands ", "band-structure", None)["found"]


def test_search_with_no_match_returns_generic_message(service):
    out = service.search_knowledge(principal("engineering"), "Who must approve raises above 8 percent?", top_k=5)
    assert out["results"] == [] and out["message"] == NOT_FOUND_MESSAGE


def test_invalid_input_is_handled_without_error(service):
    assert service.search_knowledge(principal("hr"), "", 5)["results"] == []
    assert service.search_knowledge(principal("hr"), "x" * 5000, 5)["results"] == []
    assert service.get_document_section(principal("hr"), None, None, None)["found"] is False
