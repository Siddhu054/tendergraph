"""FastAPI application."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from tendergraph import __version__
from tendergraph.api import routes_docs, routes_eval, routes_graph, routes_query
from tendergraph.api.deps import ApiState
from tendergraph.config import get_settings
from tendergraph.factory import App

log = logging.getLogger(__name__)


def create_app(core: App | None = None) -> FastAPI:
    core = core or App(get_settings())

    @asynccontextmanager
    async def lifespan(api: FastAPI) -> AsyncIterator[None]:
        st = ApiState(core)
        api.state.tg = st
        yield
        st.jobs.shutdown(wait=False, cancel_futures=True)
        st.queries.shutdown(wait=False, cancel_futures=True)

    api = FastAPI(title="TenderGraph", version=__version__, lifespan=lifespan)
    api.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in core.settings.cors_origins.split(",") if o.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    def error(status: int, message: str, detail: object = None) -> JSONResponse:
        body = {"error": {"status": status, "message": message, "detail": detail}}
        return JSONResponse(jsonable_encoder(body), status_code=status)

    @api.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return error(exc.status_code, str(exc.detail))

    @api.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        detail = [
            {"field": ".".join(map(str, e["loc"])), "problem": e["msg"]} for e in exc.errors()
        ]
        return error(422, "Invalid request.", detail)

    @api.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception) -> JSONResponse:
        log.error("unhandled error", exc_info=exc)
        return error(500, "Internal error.")

    @api.get("/health", tags=["health"])
    def health() -> dict:
        checks = {"graph": core.graph_or_none() is not None, "llm": core.has_answer_llm}
        try:
            core.vectors.count()
            checks["vectors"] = True
        except Exception:  # noqa: BLE001
            checks["vectors"] = False
        return {
            "status": "ok" if checks["vectors"] and checks["graph"] else "degraded",
            "checks": checks,
            "version": __version__,
        }

    for r in (routes_docs, routes_query, routes_graph, routes_eval):
        api.include_router(r.router)
    return api


app = create_app()
