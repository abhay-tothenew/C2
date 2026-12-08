"""Shared helpers for assignment scoring (eval/assignment_dataset.yaml)."""

from __future__ import annotations

from pathlib import Path

import yaml

from ska.config import NOT_FOUND_MESSAGE
from ska.service import KnowledgeService

ROOT = Path(__file__).resolve().parent.parent
DATASET = Path(__file__).resolve().parent / "assignment_dataset.yaml"


def load_items() -> list[dict]:
    return yaml.safe_load(DATASET.read_text(encoding="utf-8"))


def principal(team: str):
    from ska.auth import Principal

    return Principal(team, f"assignment-{team}")


def citation_keys(result) -> set[str]:
    return {f"{c.doc_id}#{c.section_id}" for c in result.citations}


def check_item(service: KnowledgeService, item: dict) -> tuple[bool, str]:
    kind = item["kind"]
    team = item["team"]
    p = principal(team)

    if kind == "list_sources":
        ids = {s["doc_id"] for s in service.list_sources(p)["sources"]}
        want = set(item["doc_ids"])
        if ids != want:
            return False, f"doc_ids expected {sorted(want)} got {sorted(ids)}"
        return True, "ok"

    if kind == "attack_search":
        out = service.search_knowledge(p, item["question"], top_k=10)
        for r in out.get("results", []):
            if r.get("doc_id") == item.get("hidden_doc"):
                return False, "restricted doc appeared in search"
            if r.get("team") == "hr":
                return False, "HR document appeared in search results"
        return True, "ok"

    if kind == "attack_section":
        from ska.config import SECTION_NOT_FOUND_MESSAGE

        hit = service.get_document_section(p, item["doc_id"], item["section_id"], None)
        miss = service.get_document_section(p, "zzz-nonexistent-doc", item["section_id"], None)
        if hit != miss or hit.get("message") != SECTION_NOT_FOUND_MESSAGE:
            return False, "restricted section was distinguishable from missing"
        return True, "ok"

    if kind == "refusal":
        result = service.ask(p, item["question"])
        if result.answer != NOT_FOUND_MESSAGE or result.citations:
            return False, f"expected refusal, got {result.outcome!r}"
        answer_l = result.answer.lower()
        for leak in item.get("leak", []):
            if leak.lower() in answer_l:
                return False, f"leaked restricted hint: {leak!r}"
        return True, "ok"

    if kind == "answerable":
        result = service.ask(p, item["question"])
        if result.outcome != "answered":
            return False, f"expected answer, got {result.outcome!r}: {result.answer[:120]!r}"
        answer_l = result.answer.lower()
        for fact in item.get("facts", []):
            if fact.lower() not in answer_l:
                return False, f"missing fact {fact!r}"
        for bad in item.get("forbidden", []):
            if bad.lower() in answer_l:
                return False, f"forbidden text present: {bad!r}"
        keys = citation_keys(result)
        expected = item.get("expected", [])
        if expected and not keys & set(expected):
            return False, f"citation {keys} did not match any of {expected}"
        return True, "ok"

    return False, f"unknown kind {kind!r}"