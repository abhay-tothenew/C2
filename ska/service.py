"""Service layer shared by the REST API and the MCP server.

Every public method takes the authenticated Principal (never a team string from user input),
calls the ACL-scoped retriever, and writes exactly one audit record.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .agent import AskResult, build_graph, run_agent
from .audit import AuditLog, Timer
from .auth import KeyStore, Principal
from .config import NOT_FOUND_MESSAGE, SECTION_NOT_FOUND_MESSAGE, Settings
from .index import build_or_load_index
from .llm import build_llm
from .models import build_embedder, build_reranker
from .retrieval import Retriever

logger = logging.getLogger("ska.service")
MAX_TOP_K = 10


@dataclass
class KnowledgeService:
    retriever: Retriever
    audit: AuditLog
    keystore: KeyStore
    graph: object
    max_question_chars: int = 1000

    @classmethod
    def from_settings(cls, settings: Settings) -> "KnowledgeService":
        embedder = build_embedder(settings.embedding_backend)
        reranker = build_reranker(settings.rerank_backend)
        index = build_or_load_index(settings.corpus_dir, settings.data_dir, embedder)
        retriever = Retriever(index, embedder, reranker, settings.relevance_threshold)
        llm = build_llm(settings)
        logger.info(
            "ready: %d chunks, embedder=%s, reranker=%s, llm=%s",
            len(index), embedder.name, reranker.name, "on" if llm else "off",
        )
        return cls(
            retriever=retriever,
            audit=AuditLog(settings.audit_log_path),
            keystore=KeyStore.from_settings(settings),
            graph=build_graph(retriever, llm),
            max_question_chars=settings.max_question_chars,
        )

    # -- helpers -------------------------------------------------------------------------
    def log_unauthorized(self, tool: str) -> None:
        # Never log the presented key, not even a prefix or hash of it.
        self.audit.record(team="unknown", tool=tool, query="", outcome="unauthorized")

    def _valid_query(self, query: object) -> bool:
        return isinstance(query, str) and bool(query.strip()) and len(query) <= self.max_question_chars

    # -- MCP tool: search_knowledge -----------------------------------------------------
    def search_knowledge(self, principal: Principal, query: str, top_k: int = 5) -> dict:
        timer = Timer()
        if not self._valid_query(query):
            self._log(principal, "search_knowledge", str(query)[:200], "invalid", timer)
            return {"results": [], "message": "Query must be 1 to %d characters." % self.max_question_chars}
        top_k = max(1, min(int(top_k), MAX_TOP_K))
        hits = self.retriever.relevant(self.retriever.search(principal, query, top_k=top_k))
        results = [
            {
                "doc_id": h.chunk.doc_id,
                "title": h.chunk.title,
                "section_id": h.chunk.section_id,
                "section_title": h.chunk.section_title,
                "version": h.chunk.version,
                "effective_date": h.chunk.effective_date,
                "score": round(h.score, 2),
                "text": h.chunk.text,
                "citation": f"{h.chunk.title} ({h.chunk.doc_id} v{h.chunk.version}), section "
                            f"{h.chunk.section_id} {h.chunk.section_title}",
            }
            for h in hits
        ]
        self._log(principal, "search_knowledge", query, "ok" if results else "no_results", timer)
        return {"results": results} if results else {"results": [], "message": NOT_FOUND_MESSAGE}

    # -- MCP tool: get_document_section -------------------------------------------------
    def get_document_section(
        self, principal: Principal, doc_id: str, section_id: str, version: str | None = None
    ) -> dict:
        timer = Timer()
        parts = None
        if isinstance(doc_id, str) and isinstance(section_id, str):
            parts = self.retriever.view(principal).get_section(
                doc_id.strip().upper(), section_id.strip(), version.strip() if version else None
            )
        query = f"{str(doc_id)[:60]}#{str(section_id)[:30]}" + (f"@{str(version)[:20]}" if version else "")
        if not parts:
            # Same reply for "restricted" and "does not exist": the view never contained it.
            self._log(principal, "get_document_section", query, "not_found", timer)
            return {"found": False, "message": SECTION_NOT_FOUND_MESSAGE}
        first = parts[0]
        self._log(principal, "get_document_section", query, "ok", timer)
        return {
            "found": True,
            "doc_id": first.doc_id,
            "title": first.title,
            "section_id": first.section_id,
            "section_title": first.section_title,
            "version": first.version,
            "effective_date": first.effective_date,
            "status": first.status,
            "text": "\n\n".join(p.text for p in parts),
        }

    # -- MCP tool: list_sources ---------------------------------------------------------
    def list_sources(self, principal: Principal) -> dict:
        timer = Timer()
        sources = [
            {
                "doc_id": s.doc_id,
                "title": s.title,
                "team": s.team,
                "version": s.version,
                "effective_date": s.effective_date,
                "status": s.status,
                "sections": [{"section_id": sid, "title": title} for sid, title in s.sections],
            }
            for s in self.retriever.view(principal).sources()
        ]
        self._log(principal, "list_sources", "", "ok", timer)
        return {"sources": sources}

    # -- REST: POST /ask ------------------------------------------------------------------
    def ask(self, principal: Principal, question: str, request_id: str | None = None) -> AskResult:
        timer = Timer()
        result = run_agent(self.graph, principal, question)
        outcome = {"answered": "answered", "refused": "refused", "smalltalk": "ok"}[result.outcome]
        self._log(principal, "ask", question, outcome, timer, request_id)
        return result

    def _log(self, principal: Principal, tool: str, query: str, outcome: str, timer: Timer, request_id=None):
        self.audit.record(
            team=principal.team, key_id=principal.key_id, tool=tool, query=query,
            outcome=outcome, latency_ms=timer.ms, request_id=request_id,
        )