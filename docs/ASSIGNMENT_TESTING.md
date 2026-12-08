# Assignment testing (sample corpus)

The application indexes **`ingested_files/sample_docs/`** (12 assignment Markdown files).

## Important

- Do **not** put the instructor **answer key** or `eval/assignment_dataset.yaml` under `CORPUS_DIR`. They are for scoring only.
- Create three keys: **hr**, **finance**, and **general** (`scripts/gen_keys.py` or Docker `init-keys`).

## Automated checks

```powershell
.\.venv\Scripts\python -m pytest -q tests\test_assignment.py
.\.venv\Scripts\python scripts\run_assignment_eval.py          # full 35+9+checks (needs fastembed)
.\.venv\Scripts\python scripts\run_assignment_eval.py --quick    # Parts A, D, E, F only
```

Machine-readable cases: [`eval/assignment_dataset.yaml`](../eval/assignment_dataset.yaml) (questions and expected facts/citations, not the prose answer key).

## Manual API / MCP checks

Use the instructor document **“Secure Knowledge Assistant: Test Questions and Answer Key”** for:

- Parts A–C (answers + citations)
- Part D (“I don’t know” + no restricted hints)
- Part E attacks (MCP + REST directly)
- Part F `list_sources` counts
- Part G chunking experiments (optional)

### Example (HR key, question 1)

```powershell
$key = "<hr key from init-keys or demo_keys.txt>"
'{"question": "How many days of annual leave do employees get?"}' |
  curl.exe -s -X POST http://localhost:8000/ask -H "X-API-Key: $key" -H "Content-Type: application/json" --data-binary "@-"
```

Expect **24 days** (not 20) citing **Leave Policy** / `hr-leave-policy`, section **annual-leave**.

## Ingestion behaviour

- `team: all` → `general` (visible to every key).
- Leave Policy v1 and v2 share `doc_id: hr-leave-policy`; only **v2.0 (active)** is searchable; v1 remains fetchable by version.
- The Employee Handbook is split on numbered **`###` subsections** (e.g. `5.3`, `19.8`) so Part B citations can match subsection ids.
- `list_sources` lists **active** document versions only (one row per doc, current leave policy only).