"""Assignment sample-corpus checks (see eval/assignment_dataset.yaml)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.assignment_checks import check_item, load_items  # noqa: E402
from ska.config import NOT_FOUND_MESSAGE  # noqa: E402
from tests.conftest import principal  # noqa: E402

# Fast subset for CI (hash/lexical backend in conftest).
CI_IDS = {
    "A01", "A02", "A03", "A06", "A11",
    "D40", "D41", "D43",
    "E01", "E02",
    "F01", "F02", "F03",
}


@pytest.mark.parametrize("item_id", sorted(CI_IDS))
def test_assignment_ci_subset(service, item_id):
    item = next(i for i in load_items() if i["id"] == item_id)
    ok, msg = check_item(service, item)
    assert ok, msg


def test_question_one_uses_current_leave_policy_not_superseded(service):
    item = next(i for i in load_items() if i["id"] == "A01")
    ok, msg = check_item(service, item)
    assert ok, msg
    result = service.ask(principal("hr"), item["question"])
    assert "20 days" not in result.answer.lower()


def test_refusal_message_is_generic(service):
    result = service.ask(principal("engineering"), "What is the zorblax frobnication quota?")
    assert result.answer == NOT_FOUND_MESSAGE