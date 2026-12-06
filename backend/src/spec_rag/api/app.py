"""App factory: builds the pipeline once per process, wires routes, CORS and error mapping."""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from spec_rag.api.routes import router
from spec_rag.container import UPSTREAM_ERRORS, IndexNotBuiltError, build_pipeline
from spec_rag.pipeline import RAGPipeline

log = logging.getLogger(__name__)

FRONTEND_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


def create_app(
    pipeline: RAGPipeline | None = None, *, build: Callable[[], RAGPipeline] = build_pipeline
) -> FastAPI:
    """FastAPI app; an injected pipeline (tests) skips `build`, which otherwise runs at startup."""
    app = FastAPI(
        title="3GPP 5G RAG",
        description="Answers from TS 23.501 V18.12.0 and TS 24.501 V18.14.0, with citations.",
        lifespan=_lifespan(build),
    )
    app.state.pipeline = pipeline
    app.state.not_ready_detail = None
    app.add_middleware(
        CORSMiddleware,
        allow_origins=FRONTEND_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.add_exception_handler(IndexNotBuiltError, _index_not_built)
    for error in UPSTREAM_ERRORS:
        app.add_exception_handler(error, _upstream_failed)
    app.include_router(router)
    return app


def _lifespan(
    build: Callable[[], RAGPipeline],
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    """Build the pipeline once at startup unless one was injected."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.pipeline is None:
            try:
                app.state.pipeline = build()
            except IndexNotBuiltError as exc:  # start anyway: /api/health reports not_ready
                log.warning("pipeline not built: %s", exc)
                app.state.not_ready_detail = str(exc)
        yield

    return lifespan


async def _index_not_built(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": str(exc)}
    )


async def _upstream_failed(request: Request, exc: Exception) -> JSONResponse:
    """502 without the raw message (adapter errors may carry request URLs); logged in full."""
    log.warning("upstream failure on %s: %r", request.url.path, exc)
    detail = (
        f"The model service failed after retries ({type(exc).__name__}); "
        "it may be rate-limited, try again in a minute."
    )
    return JSONResponse(status_code=status.HTTP_502_BAD_GATEWAY, content={"detail": detail})
