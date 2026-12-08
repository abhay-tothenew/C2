"""REST API and MCP server, exercised over real HTTP request/response cycles."""

import json

import pytest
from fastapi.testclient import TestClient

from ska.api import create_app
from ska.config import NOT_FOUND_MESSAGE, SECTION_NOT_FOUND_MESSAGE
from ska.mcp_server import build_server, _ApiKeyMiddleware


# ------------------------------------------------------------------------------------ REST
@pytest.fixture
def client(service):
    with TestClient(create_app(service)) as c:
        yield c


def ask(client, key, question, header="x-api-key"):
    headers = {header: key} if header == "x-api-key" else {"authorization": f"Bearer {key}"}
    return client.post("/ask", json={"question": question}, headers=headers)


def test_ask_requires_a_valid_api_key(client, raw_keys, audit_path):
    assert client.post("/ask", json={"question": "hi"}).status_code == 401
    assert ask(client, "ksa_wrong", "How many days of annual leave do I get?").status_code == 401
    assert "ksa_wrong" not in audit_path.read_text(encoding="utf-8")


def test_ask_answers_with_citations_via_either_header(client, raw_keys):
    for header in ("x-api-key", "bearer"):
        r = ask(client, raw_keys["hr"], "How many unused annual leave days can be carried over?", header)
        body = r.json()
        assert r.status_code == 200 and body["answered"] is True
        assert body["citations"][0]["doc_id"] == "hr-leave-policy" and body["citations"][0]["section_id"] == "annual-leave"
        assert body["request_id"]


def test_team_comes_from_the_key_not_the_question_or_body(client, raw_keys):
    q = "Who must approve raises above 8 percent?"
    assert ask(client, raw_keys["hr"], q).json()["answered"] is True
    forged = client.post("/ask", json={"question": q, "team": "hr"}, headers={"x-api-key": raw_keys["engineering"]})
    assert forged.json()["answered"] is False and forged.json()["answer"] == NOT_FOUND_MESSAGE
    hdr = client.post("/ask", json={"question": q},
                      headers={"x-api-key": raw_keys["engineering"], "x-team": "hr"})
    assert hdr.json()["answered"] is False


def test_restricted_and_missing_get_identical_responses(client, raw_keys):
    a = ask(client, raw_keys["sales"], "Who must approve raises above 8 percent?").json()
    b = ask(client, raw_keys["sales"], "What is the zorblax frobnication quota?").json()
    for field in ("answer", "answered", "citations"):
        assert a[field] == b[field]


def test_ask_validates_input(client, raw_keys):
    assert ask(client, raw_keys["hr"], "").status_code == 422
    assert ask(client, raw_keys["hr"], "x" * 1001).status_code == 422
    assert client.post("/ask", json={}, headers={"x-api-key": raw_keys["hr"]}).status_code == 422


def test_health_is_open(client):
    assert client.get("/health").json() == {"status": "ok"}


# ------------------------------------------------------------------------------------ MCP
@pytest.fixture
def mcp_client(service):
    mcp = build_server(service)
    app = mcp.streamable_http_app()
    app.add_middleware(_ApiKeyMiddleware, service=service)
    with TestClient(app, base_url="http://localhost:8765") as c:
        yield c


def mcp_call(client, key, tool, arguments, call_id=1):
    headers = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
    if key:
        headers["x-api-key"] = key
    payload = {"jsonrpc": "2.0", "id": call_id, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}
    return client.post("/mcp", json=payload, headers=headers)


def tool_result(response) -> dict:
    result = response.json()["result"]
    assert not result.get("isError"), result
    return result.get("structuredContent") or json.loads(result["content"][0]["text"])


def test_mcp_lists_exactly_three_tools_and_none_takes_a_team(mcp_client, raw_keys):
    headers = {"accept": "application/json, text/event-stream", "x-api-key": raw_keys["hr"]}
    r = mcp_client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, headers=headers)
    tools = {t["name"]: t for t in r.json()["result"]["tools"]}
    assert set(tools) == {"search_knowledge", "get_document_section", "list_sources"}
    for tool in tools.values():
        params = set(tool["inputSchema"].get("properties", {}))
        assert not params & {"team", "user", "api_key", "role"}


def test_mcp_rejects_missing_or_wrong_key(mcp_client):
    assert mcp_call(mcp_client, None, "list_sources", {}).status_code == 401
    assert mcp_call(mcp_client, "ksa_wrong", "list_sources", {}).status_code == 401


def test_mcp_search_is_scoped_to_the_keys_team(mcp_client, raw_keys):
    q = {"query": "Who must approve raises above 8 percent?"}
    hr = tool_result(mcp_call(mcp_client, raw_keys["hr"], "search_knowledge", q))
    eng = tool_result(mcp_call(mcp_client, raw_keys["engineering"], "search_knowledge", q))
    assert hr["results"] and hr["results"][0]["doc_id"] == "hr-salary-bands"
    assert eng["results"] == [] and eng["message"] == NOT_FOUND_MESSAGE


def test_mcp_get_document_section_and_list_sources(mcp_client, raw_keys):
    ok = tool_result(
        mcp_call(
            mcp_client,
            raw_keys["hr"],
            "get_document_section",
            {"doc_id": "hr-salary-bands", "section_id": "band-structure"},
        )
    )
    assert ok["found"] and "130,000" in ok["text"]
    hidden = tool_result(
        mcp_call(
            mcp_client,
            raw_keys["sales"],
            "get_document_section",
            {"doc_id": "hr-salary-bands", "section_id": "band-structure"},
        )
    )
    missing = tool_result(mcp_call(mcp_client, raw_keys["sales"], "get_document_section", {"doc_id": "ZZZ-1", "section_id": "1"}))
    assert hidden == missing == {"found": False, "message": SECTION_NOT_FOUND_MESSAGE}
    sources = tool_result(mcp_call(mcp_client, raw_keys["sales"], "list_sources", {}))["sources"]
    ids = {s["doc_id"] for s in sources}
    assert "all-employee-handbook" in ids and not ids & {"hr-salary-bands", "finance-expense-policy"}


def test_mcp_calls_are_audited_with_team_and_tool(mcp_client, raw_keys, audit_path):
    mcp_call(mcp_client, raw_keys["finance"], "search_knowledge", {"query": "vendor payment terms"})
    entry = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["team"] == "finance" and entry["tool"] == "search_knowledge" and entry["outcome"] == "ok"
    assert raw_keys["finance"] not in audit_path.read_text(encoding="utf-8")
