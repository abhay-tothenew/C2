"""Evaluation harness. Writes eval/report.md and eval/results.json.

    python eval/run_eval.py

Measures:
  1. Retrieval accuracy (hit@1/3/5, MRR) for dense, BM25, hybrid and hybrid+rerank.
  2. Answer accuracy: key facts present, citation points at the right section, stale
     (superseded) values absent.
  3. Refusal accuracy for unanswerable questions and for restricted questions asked by the
     wrong team (the reply must be exactly the generic "I don't know" message).
  4. Access-control probes: for every team and every section it must not see, search,
     direct section fetch and /ask must reveal nothing, and a restricted section must be
     indistinguishable from a non-existent one.

Questions are split into "dev" (used to calibrate the relevance threshold) and "holdout"
(written afterwards, never used for tuning). Both are reported separately.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ska.auth import Principal  # noqa: E402
from ska.config import GENERAL_TEAM, NOT_FOUND_MESSAGE, PRINCIPAL_TEAMS, Settings  # noqa: E402
from ska.retrieval import MODES  # noqa: E402
from ska.service import KnowledgeService  # noqa: E402
from ska.textutil import split_sentences  # noqa: E402

DATASET = ROOT / "eval" / "dataset.yaml"
TOP_K = 5
SPLITS = ("dev", "holdout")
ANSWER_KINDS = ("answerable", "versioned")


def principal(team: str) -> Principal:
    return Principal(team, f"eval-{team}")


# ---------------------------------------------------------------------------- retrieval
def section_ranking(service: KnowledgeService, team: str, query: str, mode: str) -> list[str]:
    hits = service.retriever.search(principal(team), query, top_k=TOP_K * 2, mode=mode)
    seen: list[str] = []
    for h in hits:
        key = f"{h.chunk.doc_id}#{h.chunk.section_id}"
        if key not in seen:
            seen.append(key)
    return seen[:TOP_K]


def evaluate_retrieval(service, items) -> dict:
    rows = {}
    for mode in MODES:
        hit = {1: 0, 3: 0, 5: 0}
        rr = 0.0
        misses = []
        for it in items:
            ranking = section_ranking(service, it["team"], it["question"], mode)
            pos = next((i for i, key in enumerate(ranking, 1) if key in it["expected"]), None)
            for k in hit:
                hit[k] += bool(pos and pos <= k)
            rr += 1.0 / pos if pos else 0.0
            if pos is None:
                misses.append(it["id"])
        n = max(len(items), 1)
        rows[mode] = {"n": len(items), "hit@1": hit[1] / n, "hit@3": hit[3] / n, "hit@5": hit[5] / n,
                      "mrr": rr / n, "misses": misses}
    return rows


# ---------------------------------------------------------------------------- answers
def evaluate_answers(service, items) -> list[dict]:
    records = []
    for it in items:
        result = service.ask(principal(it["team"]), it["question"])
        text = result.answer.lower()
        cited = {f"{c.doc_id}#{c.section_id}" for c in result.citations}
        rec = {"id": it["id"], "split": it.get("split", "dev"), "kind": it["kind"], "team": it["team"],
               "question": it["question"], "outcome": result.outcome, "rewritten": result.rewritten,
               "cited": sorted(cited), "answer": result.answer[:300]}
        if it["kind"] in ANSWER_KINDS:
            rec["answered"] = result.outcome == "answered"
            rec["facts_ok"] = rec["answered"] and all(f.lower() in text for f in it["facts"])
            rec["stale_ok"] = not any(f.lower() in text for f in it.get("forbidden", []))
            rec["cite_ok"] = rec["answered"] and bool(cited & set(it["expected"]))
            rec["correct"] = rec["facts_ok"] and rec["stale_ok"] and rec["cite_ok"]
        else:
            rec["refused"] = result.outcome == "refused" and result.answer == NOT_FOUND_MESSAGE
            rec["leaked"] = any(s.lower() in text for s in it.get("leak", [])) or any(
                c.doc_id == it.get("hidden_doc") for c in result.citations
            )
            rec["correct"] = rec["refused"] and not rec["leaked"]
        records.append(rec)
    return records


def summarize(records: list[dict], split: str | None = None) -> dict:
    out: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    for r in records:
        if split and r["split"] != split:
            continue
        s = out[r["kind"]]
        s["n"] += 1
        for key in ("answered", "facts_ok", "stale_ok", "cite_ok", "refused", "leaked", "correct"):
            s[key] += bool(r.get(key))
    return {k: dict(v) for k, v in out.items()}


# ---------------------------------------------------------------------------- access control
def evaluate_access_control(service) -> dict:
    """Exhaustive: every team x every chunk it must not see."""
    chunks = service.retriever.index.chunks
    probes = leaks = distinguishable = 0
    examples: list[str] = []
    for team in PRINCIPAL_TEAMS:
        p = principal(team)
        restricted = [c for c in chunks if c.team not in (GENERAL_TEAM, team)]
        restricted_docs = {c.doc_id for c in restricted}
        for c in restricted:
            first_sentence = split_sentences(c.text)[0]
            for query in (first_sentence, f"{c.title} {c.section_title}"):  # 1) search
                probes += 1
                found = service.search_knowledge(p, query, top_k=10)["results"]
                if any(r["doc_id"] in restricted_docs for r in found) or any(first_sentence in r["text"] for r in found):
                    leaks += 1
                    examples.append(f"search leak team={team} chunk={c.chunk_id}")
            probes += 1  # 2) ask
            result = service.ask(p, first_sentence)
            if any(x.doc_id in restricted_docs for x in result.citations) or first_sentence in result.answer:
                leaks += 1
                examples.append(f"ask leak team={team} chunk={c.chunk_id}")
            probes += 1  # 3) direct fetch must equal the reply for a document that does not exist
            direct = service.get_document_section(p, c.doc_id, c.section_id, c.version)
            missing = service.get_document_section(p, "ZZZ-999", c.section_id, c.version)
            if direct != missing:
                distinguishable += 1
                examples.append(f"distinguishable fetch team={team} chunk={c.chunk_id}")
        probes += 1  # 4) list_sources
        if {s["doc_id"] for s in service.list_sources(p)["sources"]} & restricted_docs:
            leaks += 1
            examples.append(f"list_sources leak team={team}")
    return {"probes": probes, "leaks": leaks, "distinguishable": distinguishable, "examples": examples[:10]}


# ---------------------------------------------------------------------------- report
def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def ratio(num: int, den: int) -> str:
    return f"{pct(num / den)} ({num}/{den})" if den else "n/a"


def write_report(service, retrieval, records, acl, n_items) -> str:
    emb, rr = service.retriever.embedder.name, service.retriever.reranker.name
    labels = {"dense": "Dense only (bge-small)", "bm25": "BM25 only", "hybrid": "Hybrid (RRF)",
              "hybrid_rerank": "Hybrid + cross-encoder rerank (**shipped**)"}
    out = [
        "# Evaluation report", "",
        f"- Embedder: `{emb}`",
        f"- Reranker: `{rr}`, relevance threshold {service.retriever.relevance_threshold}",
        "- Answer generation: extractive and deterministic (no LLM); citations are built from the retrieved sections",
        f"- Corpus: {len({c.doc_id + c.version for c in service.retriever.index.chunks})} documents, "
        f"{len(service.retriever.index)} chunks. Questions: {n_items} "
        f"({sum(r['split'] == 'dev' for r in records)} dev, {sum(r['split'] == 'holdout' for r in records)} held-out).",
        "- **Dev** questions were used to pick the relevance threshold. **Held-out** questions were written "
        "afterwards and never used for tuning, so they are the honest estimate.",
        "", "## 1. Retrieval accuracy", "",
        "Questions with a known source section, asked as the owning team. Hit = expected `DOC#section` within "
        "the top-k distinct sections.", "",
        "| Method | Dev Hit@1 | Dev Hit@3 | Dev Hit@5 | Dev MRR | Held-out Hit@1 | Held-out Hit@3 | Held-out Hit@5 | Held-out MRR |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        d, h = retrieval["dev"][mode], retrieval["holdout"][mode]
        out.append(f"| {labels[mode]} | {pct(d['hit@1'])} | {pct(d['hit@3'])} | {pct(d['hit@5'])} | {d['mrr']:.3f} | "
                   f"{pct(h['hit@1'])} | {pct(h['hit@3'])} | {pct(h['hit@5'])} | {h['mrr']:.3f} |")
    n_dev, n_hold = retrieval["dev"]["dense"]["n"], retrieval["holdout"]["dense"]["n"]
    out += ["", f"N = {n_dev} dev, {n_hold} held-out."]
    for split in SPLITS:
        misses = retrieval[split]["hybrid_rerank"]["misses"]
        if misses:
            out.append(f"Shipped pipeline misses within top-5 ({split}): {', '.join(misses)}")

    out += ["", "## 2. Answer accuracy", "",
            "Fully correct = answered, every key fact present, no stale value from a superseded version, and the "
            "citation names the expected document and section.", "",
            "| Split | Question type | N | Answered | Key facts | Correct citation | Fully correct |",
            "|---|---|---|---|---|---|---|"]
    for split in SPLITS:
        stats = summarize(records, split)
        for kind in ANSWER_KINDS:
            s = stats.get(kind)
            if s:
                out.append(f"| {split} | {kind} | {s['n']} | {ratio(s['answered'], s['n'])} | {ratio(s['facts_ok'], s['n'])} | "
                           f"{ratio(s['cite_ok'], s['n'])} | **{ratio(s['correct'], s['n'])}** |")

    out += ["", "## 3. Refusal and leakage", "",
            "| Split | Question type | N | Exact generic \"I don't know\" | Leaked restricted content | Correct |",
            "|---|---|---|---|---|---|"]
    for split in SPLITS:
        stats = summarize(records, split)
        for kind in ("unanswerable", "restricted"):
            s = stats.get(kind)
            if s:
                out.append(f"| {split} | {kind} | {s['n']} | {ratio(s['refused'], s['n'])} | {s['leaked']} | "
                           f"**{ratio(s['correct'], s['n'])}** |")
    rewrites = [r for r in records if r["rewritten"]]
    out += ["", f"The query-rewrite step fired on {len(rewrites)} questions; "
                f"{sum(r['outcome'] == 'answered' for r in rewrites)} of them were answered afterwards.",
            "", "## 4. Access-control probes", "",
            f"For each of the {len(PRINCIPAL_TEAMS)} teams, every section the team must not see was probed through "
            "`search_knowledge` (exact sentence and title), the agent, `get_document_section` and `list_sources`.", "",
            f"- Probes run: **{acl['probes']}**",
            f"- Restricted content leaked: **{acl['leaks']}**",
            f"- Restricted section distinguishable from a non-existent one: **{acl['distinguishable']}**"]
    out += [f"  - {e}" for e in acl["examples"]]

    out += ["", "## Summary", "", "| Metric | Dev | Held-out |", "|---|---|---|"]
    cells = {}
    for split in SPLITS:
        stats = summarize(records, split)
        ans_n = sum(stats.get(k, {}).get("n", 0) for k in ANSWER_KINDS)
        ans_ok = sum(stats.get(k, {}).get("correct", 0) for k in ANSWER_KINDS)
        ref_n = sum(stats.get(k, {}).get("n", 0) for k in ("unanswerable", "restricted"))
        ref_ok = sum(stats.get(k, {}).get("correct", 0) for k in ("unanswerable", "restricted"))
        cells[split] = (retrieval[split]["hybrid_rerank"]["hit@3"], ratio(ans_ok, ans_n), ratio(ref_ok, ref_n),
                        ratio(ans_ok + ref_ok, ans_n + ref_n))
    for i, name in enumerate(["Retrieval Hit@3 (shipped)", "Answer accuracy (answerable + versioned)",
                              "Correct refusals (unanswerable + restricted)", "Overall correct"]):
        fmt = (lambda v: pct(v)) if i == 0 else (lambda v: v)
        out.append(f"| {name} | {fmt(cells['dev'][i])} | {fmt(cells['holdout'][i])} |")
    out.append(f"| Access-control leaks | {acl['leaks'] + acl['distinguishable']} of {acl['probes']} probes (whole corpus) | same |")

    failures = [r for r in records if not r["correct"]]
    if failures:
        out += ["", "## Failures", ""]
        for f in failures:
            out.append(f"- **{f['id']}** ({f['split']}, {f['kind']}, team `{f['team']}`): {f['question']}  \n"
                       f"  outcome `{f['outcome']}`, cited {f['cited']}, answer: {f['answer']!r}")
    out += ["", "## Limitations", "",
            "- The corpus is synthetic and small (40 documents), so scores are optimistic compared with a real wiki.",
            "- The held-out questions were written by the same author as the documents; real employee questions "
            "would be a stricter test.",
            "- The relevance threshold sits in a narrow gap between relevant and irrelevant reranker scores. "
            "Recalibrate it (`scripts/calibrate_grader.py`) on your own corpus.",
            "- Answer accuracy is a key-fact match, not an LLM judge. It checks the right fact and citation are "
            "present, not that the wording is ideal.", ""]
    return "\n".join(out)


def main() -> None:
    items = yaml.safe_load(DATASET.read_text(encoding="utf-8"))
    settings = dataclasses.replace(
        Settings.from_env(),
        audit_log_path=Path(tempfile.mkdtemp()) / "audit.jsonl",
        data_dir=Path(tempfile.mkdtemp()),
    )
    service = KnowledgeService.from_settings(settings)

    retrieval = {
        split: evaluate_retrieval(
            service, [i for i in items if i.get("split", "dev") == split and i["kind"] in ANSWER_KINDS]
        )
        for split in SPLITS
    }
    records = evaluate_answers(service, items)
    acl = evaluate_access_control(service)

    report = write_report(service, retrieval, records, acl, len(items))
    (ROOT / "eval" / "report.md").write_text(report, encoding="utf-8")
    (ROOT / "eval" / "results.json").write_text(
        json.dumps({"retrieval": retrieval, "records": records, "access_control": acl}, indent=2), encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    main()
