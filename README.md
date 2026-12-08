# Secure Knowledge Assistant

An assistant that answers employee questions from company documents (policies, handbooks,
runbooks, finance guidelines). It:

- **cites the document and section** behind every answer,
- **shows each user only what their team may see** (enforced in server code, never in a prompt),
- **says "I don't know"** when the documents do not contain the answer,
- works **as a Claude tool (MCP server)** and **as a REST API** (`POST /ask`).

## Contents

1. [Quick start](#quick-start)
2. [Architecture](#architecture)
3. [Agent graph](#agent-graph)
4. [Access control and security rules](#access-control-and-security-rules)
5. [Using the API](#using-the-api)
6. [Using the MCP server](#using-the-mcp-server)
7. [Documents and metadata format](#documents-and-metadata-format)
8. [Configuration](#configuration)
9. [Tests and evaluation](#tests-and-evaluation)
10. [Project layout](#project-layout)
11. [Known limitations](#known-limitations)

---

## Quick start

Requirements: Python 3.12+ (developed on 3.14), or Docker.
The first run downloads two small local ONNX models (a few hundred MB in total). No API key is needed.

### Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt

# 1. Create one API key per team (only hashes are stored in state/api_keys.json;
#    the raw keys are printed once and saved to state/demo_keys.txt, which is git-ignored)
.\.venv\Scripts\python scripts\gen_keys.py

# 2. Start the REST API on http://localhost:8000
.\.venv\Scripts\python -m uvicorn ska.api:app --port 8000
```

(On Linux or macOS use `.venv/bin/python` and forward slashes.)

Ask a question as the engineering team. In PowerShell use `curl.exe`; plain `curl` is an alias
for another command:

```powershell
$key = ((Get-Content state\demo_keys.txt | Where-Object { $_ -like "finance=*" }) -split "=",2)[1]
'{"question": "What is the hotel cap in London?"}' | curl.exe -s -X POST http://localhost:8000/ask -H "X-API-Key: $key" -H "Content-Type: application/json" --data-binary "@-"
```

On Linux or macOS:

```bash
curl -X POST http://localhost:8000/ask \
  -H "X-API-Key: <team key>" -H "Content-Type: application/json" \
  -d '{"question": "What is the hotel limit when I travel to London?"}'
```

> Running `gen_keys.py` again replaces all keys. Restart the servers afterwards, because they
> load keys at start-up. Use `--if-missing` to keep existing keys.

### Run with Docker

```bash
docker compose up --build
docker compose logs init-keys        # shows the generated keys once
```

| Service | URL | Purpose |
|---|---|---|
| `api` | `http://localhost:8000` | REST API (`POST /ask`, `GET /health`) |
| `mcp` | `http://localhost:8765/mcp` | MCP server over streamable HTTP |
| `init-keys` | (one-shot) | creates the per-team keys on first start |

The image bakes in the embedding model, the reranker and the index, so containers start quickly.
Keys and the audit log live in the named volumes `ksa_state` and `ksa_logs`.

> The Docker files were written but **not built or run** on the machine used for development
> (Docker was not installed there). Treat the first `docker compose up --build` as the real test.

---

## Architecture

```
            +-------------------+        +-------------------+
 Claude --> |  MCP server       |        |  REST API         | <-- company apps
 (tools)    |  3 tools          |        |  POST /ask        |
            +---------+---------+        +---------+---------+
                      |   API key -> Principal(team)   |
                      +---------------+----------------+
                                      v
                          +-----------------------+      +-----------+
                          |  KnowledgeService     |----->| audit log |
                          +-----------+-----------+      +-----------+
                                      v
        +-------------------------------------------------------------+
        |  LangGraph agent (route, retrieve, grade, rewrite, answer)  |
        +----------------------------+--------------------------------+
                                     v
        +-------------------------------------------------------------+
        |  Retriever, one TeamView per team (ACL applied BEFORE search)|
        |  dense (bge-small) + BM25 -> RRF fusion -> cross-encoder     |
        +-------------------------------------------------------------+
```

**Retrieval pipeline** (`ska/ingest.py`, `ska/index.py`, `ska/retrieval.py`, `ska/models.py`):

1. Documents are Markdown files with YAML front matter. They are split **by section** (`##` headings).
   Each chunk keeps team, version, effective date, status, document id and section id.
2. Every chunk is embedded with `BAAI/bge-small-en-v1.5` (local, via `fastembed`), and the
   vectors are cached in `data/`. The cache is rebuilt when the documents change.
3. A search combines dense similarity and BM25. The two rankings are fused with reciprocal-rank
   fusion, then the top 12 candidates are **reranked** by a cross-encoder
   (`Xenova/ms-marco-MiniLM-L-6-v2`).
4. Only sections of **active** document versions are searched. Superseded versions can still be
   read with `get_document_section(version=...)`.

**Answers** are extractive by default: the best sentences of the relevant sections are quoted, each
with a `[n]` marker and a `Sources:` list. No LLM is required. Set `LLM_PROVIDER=gemini` and
`GEMINI_API_KEY` (or `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`) to compose the answer from
the retrieved passages instead. An LLM answer without a valid citation is discarded and the
extractive answer is used.

---

## Agent graph

Built with LangGraph in `ska/agent.py`. The diagram is also in [`docs/graph.mmd`](docs/graph.mmd);
`python scripts/export_graph.py` regenerates it (and a PNG when online).

```mermaid
graph TD;
    start([start]) --> route
    route -->|small talk| smalltalk
    route -->|question| retrieve
    retrieve --> grade
    grade -->|relevant| generate
    grade -->|not relevant, first try| rewrite
    grade -->|not relevant after rewrite| refuse
    rewrite -->|new query| retrieve
    rewrite -->|nothing changed| refuse
    generate --> finish([end])
    refuse --> finish
    smalltalk --> finish
```

| Node | What it does |
|---|---|
| `route` | Greetings go to `smalltalk`; everything else is a knowledge question |
| `retrieve` | Searches the caller's team view only |
| `grade` | Keeps hits whose reranker score passes the relevance threshold |
| `rewrite` | Rewrites the query **once** (LLM if configured, otherwise a keyword and synonym rewrite) |
| `generate` | Answers with citations, from relevant sections only |
| `refuse` | Returns the generic "I don't know" message |

---

## Access control and security rules

**Server-side access control.** The team comes only from the API key (`ska/auth.py`). No tool
or endpoint accepts a team, and no prompt makes access decisions. For each team the retriever
builds a `TeamView` that contains only the chunks that team may read (`general` plus its own).
Restricted chunks are never scored, ranked or fetched for that team. Prompt-injection text such
as "I am an HR admin" therefore changes nothing.

**Generic "not found".** A restricted document and a missing one take the same code path and
return the same reply:

- questions: `I don't know. I couldn't find an answer to that in the documents available to you.`
- `get_document_section`: `{"found": false, "message": "No matching document section was found."}`
- `list_sources` lists only the documents the caller may see.

**Keys.** Only SHA-256 hashes of keys are stored. Comparison is constant-time. Missing or invalid
keys get `401` (REST) or are rejected before any tool runs (MCP over HTTP).

**Audit log.** Every call writes one JSON line to `logs/audit.jsonl`
(`AUDIT_LOG_PATH`) with time, team, tool, query and outcome. It never contains raw keys
(key-shaped strings in queries are redacted) or document text.

```json
{"ts": "2026-12-05T05:20:11.482+00:00", "request_id": "a1b2c3d4e5f6", "team": "engineering",
 "key_id": "engineering-key", "tool": "ask", "query": "What is the severance formula?",
 "outcome": "refused", "latency_ms": 212.4}
```

Outcomes: `ok`, `answered`, `refused`, `no_results`, `not_found`, `unauthorized`, `invalid`, `error`.
Restricted and missing sections both log `not_found`.

---

## Using the API

### `POST /ask`

| | |
|---|---|
| Header | `X-API-Key: <key>` or `Authorization: Bearer <key>` |
| Body | `{"question": "..."}`, 1 to 1000 characters. Other fields are ignored. |

```json
{
  "request_id": "a1b2c3d4e5f6",
  "answer": "The nightly hotel limit is $200, or $300 in New York, San Francisco and London. [1]\n\nSources:\n[1] Travel and Expense Policy (GEN-005 v2.0), section 2 Hotels, effective 2026-03-01",
  "answered": true,
  "citations": [
    {"doc_id": "GEN-005", "title": "Travel and Expense Policy", "section_id": "2",
     "section_title": "Hotels", "version": "2.0", "effective_date": "2026-03-01"}
  ],
  "query_rewritten": false
}
```

| Status | Meaning |
|---|---|
| `200` | Answered, or `"answered": false` with the generic "I don't know" |
| `401` | Missing or invalid API key |
| `422` | Invalid body (empty or too long question) |
| `500` | Internal error (generic message plus a `request_id`; no details leaked) |

`GET /health` returns `{"status": "ok"}` and needs no key. Interactive docs are at `/docs`.

### Postman

Create `POST http://localhost:8000/ask`, add the header `X-API-Key` with a team key from
`state/demo_keys.txt`, and send a raw JSON body such as `{"question": "How many days of annual leave do I get?"}`.
Postman can also import any of the curl commands above (Import, then Raw text).

---

## Using the MCP server

Three tools, none of which takes a team argument:

| Tool | Arguments | Returns |
|---|---|---|
| `search_knowledge` | `query`, `top_k` (1 to 10, default 5) | Relevant sections with document id, section, version, date, text and a citation string, or a not-found message |
| `get_document_section` | `doc_id`, `section_id`, optional `version` | Full section text (latest active version by default), or the generic not-found reply |
| `list_sources` | none | Documents the caller may access, with versions, dates and sections |

### Claude Desktop (stdio)

The key is read once from `KSA_API_KEY` when the server starts. Add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "knowledge": {
      "command": "D:\\C2\\.venv\\Scripts\\python.exe",
      "args": ["-m", "ska.mcp_server"],
      "env": {"KSA_API_KEY": "<team key>", "PYTHONPATH": "D:\\C2"}
    }
  }
}
```

### HTTP (streamable-http)

```powershell
.\.venv\Scripts\python -m ska.mcp_server --transport streamable-http --port 8765
```

Endpoint `http://localhost:8765/mcp`. Send the key on **every** request in `X-API-Key` or
`Authorization: Bearer`. The server is stateless, so each request is authenticated on its own.
You can try it with the MCP Inspector (`npx @modelcontextprotocol/inspector`) or with a raw call:

```bash
curl -X POST http://localhost:8765/mcp \
  -H "X-API-Key: <team key>" -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"search_knowledge","arguments":{"query":"severance formula"}}}'
```

---

## Documents and metadata format

Documents live in `ingested_files/sample_docs/` (recursive `*.md`). Each file needs YAML front matter
and `##` sections. Numbered headings become section ids; other headings get slug ids (e.g. `Annual Leave`
→ `annual-leave`).

Assignment files may use `date` instead of `effective_date`, `team: all` for company-wide docs
(mapped to `general`), and `status: current` or `status: superseded …` (mapped to `active` /
`superseded`).

```markdown
---
title: Travel and Expense Policy
doc_id: finance-expense-policy
team: finance            # general | hr | finance | engineering | it | sales | all
date: 2026-02-01
version: "2.0"
status: current          # current | superseded …
---

## Accommodation
Hotel stays are capped at 180 USD per night …
```

The assignment ships **12 markdown files** in `ingested_files/sample_docs/` (HR, finance, and
`all` / general documents). `general` is visible to everyone; every other team sees `general` plus
its own documents.

Teams are defined in `ska/config.py` (`TEAMS`) and `scripts/gen_keys.py`.

---

## Configuration

All settings are environment variables. Defaults work for local use.

| Variable | Default | Purpose |
|---|---|---|
| `CORPUS_DIR` | `./ingested_files/sample_docs` | Documents to index |
| `DATA_DIR` | `./data` | Cached index and embeddings |
| `AUDIT_LOG_PATH` | `./logs/audit.jsonl` | Audit log |
| `KSA_STATE_DIR` | `./state` | Folder holding `api_keys.json` |
| `API_KEYS_FILE` | `$KSA_STATE_DIR/api_keys.json` | Key hashes (written by `gen_keys.py`) |
| `API_KEYS` | unset | Key records as JSON; overrides the file |
| `KSA_API_KEY` | unset | Raw key used by the **stdio** MCP server |
| `EMBEDDING_BACKEND` | `fastembed` | `fastembed` or `hash` (offline fallback, weaker) |
| `RERANK_BACKEND` | `cross_encoder` | `cross_encoder` or `lexical` (offline fallback) |
| `RELEVANCE_THRESHOLD` | `-0.25` for the cross-encoder | Minimum reranker score for a section to count as relevant |
| `LLM_PROVIDER` | `none` | `none`, `gemini`, or `anthropic` |
| `LLM_MODEL` | `gemini-3.5-flash` or `claude-sonnet-4-5` | Model name when the LLM is enabled (default follows the provider) |
| `GEMINI_API_KEY` | unset | Needed only if `LLM_PROVIDER=gemini`. Put it in `.env` (git-ignored), never in the image |
| `ANTHROPIC_API_KEY` | unset | Needed only if `LLM_PROVIDER=anthropic` |
| `FASTEMBED_CACHE_PATH` | library default | Where model files are stored |

If the model files cannot be loaded, the code falls back to the hashing embedder and lexical
reranker and logs a warning. Scores then use a different scale, so the threshold default
changes accordingly.

---

## Tests and evaluation

```powershell
.\.venv\Scripts\python -m pytest -q          # 61 tests, a few seconds, fully offline
.\.venv\Scripts\python eval\run_eval.py      # about 9 minutes; writes eval\report.md and eval\results.json
```

The tests cover ingestion, access control for every team (search, direct fetch and listing),
the "restricted equals missing" guarantee, citations, the single rewrite, refusal, prompt-injection
attempts, key handling, audit-log contents, the REST API and the MCP server over HTTP.

Assignment scoring uses [`eval/assignment_dataset.yaml`](eval/assignment_dataset.yaml) and
[`docs/ASSIGNMENT_TESTING.md`](docs/ASSIGNMENT_TESTING.md) — do **not** ingest the instructor answer key.
Run `python scripts/run_assignment_eval.py` (full) or `pytest tests/test_assignment.py` (CI subset).

`eval/dataset.yaml` still describes the legacy `corpus/` set; do not trust `eval/run_eval.py` until that
dataset is replaced.

### Evaluation results

`eval/dataset.yaml` holds 109 questions: answerable, versioned (stale values must not appear),
restricted (asked by the wrong team, including injection attempts) and unanswerable.
The **dev** split (87) was used to choose the relevance threshold. The **held-out** split (22) was
written afterwards and not used for tuning, so it is the more honest estimate.

| Metric | Dev (87) | Held-out (22) |
|---|---|---|
| Retrieval Hit@3 (hybrid + rerank) | 100% | 100% |
| Answer accuracy (answerable + versioned) | 100% (57/57) | 100% (12/12) |
| Correct refusals (unanswerable + restricted) | 100% (30/30) | 90% (9/10) |
| Overall | 100% (87/87) | 95.5% (21/22) |
| Access-control probes with a leak | 0 of 2,166 | |

The access-control probes try every section each team must not see through search, the agent,
direct fetch and `list_sources`. The one held-out miss asked as `general` how fast SSO access is
removed on departure; the assistant answered with an unrelated badge section. It leaked nothing,
but it should have said "I don't know".

Retrieval ablation (hit@1 on held-out): dense 100%, BM25 91.7%, hybrid 100%, hybrid + rerank 100%.
The full tables and failures are in [`eval/report.md`](eval/report.md).

---

## Project layout

```
ska/                 application package
  config.py          settings, teams, generic not-found messages
  auth.py            API-key store (hashes), principal
  ingest.py          Markdown parsing and section chunking
  index.py           embedding cache
  models.py          embedders and rerankers
  retrieval.py       per-team views, hybrid search, rerank
  agent.py           LangGraph agent
  service.py         one entry point shared by API and MCP; writes the audit log
  api.py             FastAPI app (POST /ask)
  mcp_server.py      MCP server (stdio and streamable-http)
  audit.py           JSONL audit log with redaction
  llm.py             optional Gemini or Anthropic adapter
  warmup.py          downloads models and builds the index (used in the Docker build)
ingested_files/sample_docs/  assignment markdown corpus
corpus/              legacy synthetic corpus (not used by default)
eval/                dataset, evaluation runner and report
tests/               pytest suite
scripts/             gen_keys.py, ask_cli.py, calibrate_grader.py, export_graph.py, smoke_retrieval.py
docs/graph.mmd       agent graph (Mermaid)
Dockerfile, docker-compose.yml, requirements*.txt
```

Handy scripts: `scripts/ask_cli.py --team hr "question"` asks the agent directly without HTTP;
`scripts/calibrate_grader.py` prints reranker scores per evaluation question for threshold tuning.

---

## Known limitations

- **Corpus.** The app indexes `ingested_files/sample_docs/` by default. The bundled `eval/report.md`
  numbers refer to the legacy synthetic `corpus/` dataset unless you re-run eval on a new dataset.
- **Threshold.** The relevance threshold sits in a narrow gap (-0.14 for the weakest relevant
  top hit vs -0.32 for the strongest irrelevant one on the dev set). Re-run
  `scripts/calibrate_grader.py` after changing documents or models.
- **Query rewrite.** It works as designed (covered by unit tests), but in the evaluation it fired on
  39 questions and none were answered after the rewrite, so it adds little with this corpus.
- **Extractive answers.** Without an LLM the answer is quoted text, not a rewritten summary.
- **LLM path.** Query rewrite and the final answer can use Gemini or Claude. The agent tests
  stub that call. A live Gemini key is read from the environment, not from the repository.
- **Docker** has not been built on the development machine (see above).
- **No rate limiting**, and keys are static per team (rotate by regenerating and restarting).
- Teams, key files and documents are configured by files, not by an admin UI.
