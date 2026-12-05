"""REST API: POST /ask with API-key authentication.

    uvicorn ska.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .auth import Principal, extract_api_key
from .config import Settings
from .service import KnowledgeService

logger = logging.getLogger("ska.api")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class CitationOut(BaseModel):
    doc_id: str
    title: str
    section_id: str
    section_title: str
    version: str
    effective_date: str


class AskResponse(BaseModel):
    request_id: str
    answer: str
    answered: bool
    citations: list[CitationOut]
    query_rewritten: bool


def create_app(service: KnowledgeService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if service is None:
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
            app.state.service = KnowledgeService.from_settings(Settings.from_env())
        else:
            app.state.service = service
        if not len(app.state.service.keystore):
            logger.error("No API keys configured; every request will be rejected. Run scripts/gen_keys.py")
        yield

    app = FastAPI(title="Secure Knowledge Assistant", version="1.0.0", lifespan=lifespan)

    def authenticate(
        request: Request,
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> Principal:
        svc: KnowledgeService = request.app.state.service
        headers = {"x-api-key": x_api_key or "", "authorization": authorization or ""}
        principal = svc.keystore.authenticate(extract_api_key(headers))
        if principal is None:
            svc.log_unauthorized("ask")
            raise HTTPException(status_code=401, detail="Invalid or missing API key",
                                headers={"WWW-Authenticate": "Bearer"})
        return principal

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request, principal: Principal = Depends(authenticate)) -> AskResponse:
        svc: KnowledgeService = request.app.state.service
        request_id = uuid.uuid4().hex[:12]
        result = svc.ask(principal, body.question, request_id)
        return AskResponse(
            request_id=request_id,
            answer=result.answer,
            answered=result.outcome == "answered",
            citations=[CitationOut(**c.to_dict()) for c in result.citations],
            query_rewritten=result.rewritten,
        )

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        request_id = uuid.uuid4().hex[:12]
        logger.error("unhandled error request_id=%s type=%s", request_id, type(exc).__name__)
        svc = getattr(request.app.state, "service", None)
        if svc is not None:
            svc.audit.record(team="unknown", tool=request.url.path.strip("/") or "root",
                             query="", outcome="error", request_id=request_id)
        return JSONResponse({"detail": "Internal error", "request_id": request_id}, status_code=500)

    return app


app = create_app()
