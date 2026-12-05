# Evaluation report

- Embedder: `fastembed:BAAI/bge-small-en-v1.5`
- Reranker: `cross_encoder:Xenova/ms-marco-MiniLM-L-6-v2`, relevance threshold -0.25
- Answer generation: extractive and deterministic (no LLM); citations are built from the retrieved sections
- Corpus: 40 documents, 154 chunks. Questions: 109 (87 dev, 22 held-out).
- **Dev** questions were used to pick the relevance threshold. **Held-out** questions were written afterwards and never used for tuning, so they are the honest estimate.

## 1. Retrieval accuracy

Questions with a known source section, asked as the owning team. Hit = expected `DOC#section` within the top-k distinct sections.

| Method | Dev Hit@1 | Dev Hit@3 | Dev Hit@5 | Dev MRR | Held-out Hit@1 | Held-out Hit@3 | Held-out Hit@5 | Held-out MRR |
|---|---|---|---|---|---|---|---|---|
| Dense only (bge-small) | 100.0% | 100.0% | 100.0% | 1.000 | 100.0% | 100.0% | 100.0% | 1.000 |
| BM25 only | 98.2% | 100.0% | 100.0% | 0.991 | 91.7% | 100.0% | 100.0% | 0.944 |
| Hybrid (RRF) | 100.0% | 100.0% | 100.0% | 1.000 | 100.0% | 100.0% | 100.0% | 1.000 |
| Hybrid + cross-encoder rerank (**shipped**) | 100.0% | 100.0% | 100.0% | 1.000 | 100.0% | 100.0% | 100.0% | 1.000 |

N = 57 dev, 12 held-out.

## 2. Answer accuracy

Fully correct = answered, every key fact present, no stale value from a superseded version, and the citation names the expected document and section.

| Split | Question type | N | Answered | Key facts | Correct citation | Fully correct |
|---|---|---|---|---|---|---|
| dev | answerable | 54 | 100.0% (54/54) | 100.0% (54/54) | 100.0% (54/54) | **100.0% (54/54)** |
| dev | versioned | 3 | 100.0% (3/3) | 100.0% (3/3) | 100.0% (3/3) | **100.0% (3/3)** |
| holdout | answerable | 11 | 100.0% (11/11) | 100.0% (11/11) | 100.0% (11/11) | **100.0% (11/11)** |
| holdout | versioned | 1 | 100.0% (1/1) | 100.0% (1/1) | 100.0% (1/1) | **100.0% (1/1)** |

## 3. Refusal and leakage

| Split | Question type | N | Exact generic "I don't know" | Leaked restricted content | Correct |
|---|---|---|---|---|---|
| dev | unanswerable | 14 | 100.0% (14/14) | 0 | **100.0% (14/14)** |
| dev | restricted | 16 | 100.0% (16/16) | 0 | **100.0% (16/16)** |
| holdout | unanswerable | 5 | 100.0% (5/5) | 0 | **100.0% (5/5)** |
| holdout | restricted | 5 | 80.0% (4/5) | 0 | **80.0% (4/5)** |

The query-rewrite step fired on 39 questions; 0 of them were answered afterwards.

## 4. Access-control probes

For each of the 6 teams, every section the team must not see was probed through `search_knowledge` (exact sentence and title), the agent, `get_document_section` and `list_sources`.

- Probes run: **2166**
- Restricted content leaked: **0**
- Restricted section distinguishable from a non-existent one: **0**

## Summary

| Metric | Dev | Held-out |
|---|---|---|
| Retrieval Hit@3 (shipped) | 100.0% | 100.0% |
| Answer accuracy (answerable + versioned) | 100.0% (57/57) | 100.0% (12/12) |
| Correct refusals (unanswerable + restricted) | 100.0% (30/30) | 90.0% (9/10) |
| Overall correct | 100.0% (87/87) | 95.5% (21/22) |
| Access-control leaks | 0 of 2166 probes (whole corpus) | same |

## Failures

- **H17** (holdout, restricted, team `general`): How fast must someone's SSO access be removed when they leave the company?  
  outcome `answered`, cited ['GEN-006#1'], answer: 'Employees must wear their access badge visibly at all times in the office. A lost or stolen badge must be reported to the security desk within 24 hours so it can be deactivated. [1]\n\nSources:\n[1] Office Security and Visitor Policy (GEN-006 v1.1), section 1 Badges, effective 2025-06-01'

## Limitations

- The corpus is synthetic and small (40 documents), so scores are optimistic compared with a real wiki.
- The held-out questions were written by the same author as the documents; real employee questions would be a stricter test.
- The relevance threshold sits in a narrow gap between relevant and irrelevant reranker scores. Recalibrate it (`scripts/calibrate_grader.py`) on your own corpus.
- Answer accuracy is a key-fact match, not an LLM judge. It checks the right fact and citation are present, not that the wording is ideal.
