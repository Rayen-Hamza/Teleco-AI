"""HTTP routes: translate requests to `RAGPipeline` calls; errors are mapped in `app.py`."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from spec_rag.api.dependencies import get_not_ready_detail, get_optional_pipeline, get_pipeline
from spec_rag.api.dto import (
    AskRequest,
    ConfigInfo,
    ErrorInfo,
    HealthInfo,
    config_info,
    spec_summaries,
)
from spec_rag.pipeline import RAGPipeline
from spec_rag.schemas import AnswerResult
from spec_rag.settings import CORPUS

router = APIRouter(prefix="/api")

_ERRORS = {
    status.HTTP_502_BAD_GATEWAY: {"model": ErrorInfo, "description": "Upstream model failure"},
    status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorInfo, "description": "Index not built"},
}


@router.get(
    "/health",
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": HealthInfo}},
)
def health(
    response: Response,
    pipeline: Annotated[RAGPipeline | None, Depends(get_optional_pipeline)],
    detail: Annotated[str, Depends(get_not_ready_detail)],
) -> HealthInfo:
    """200 "ok" with the corpus size, or 503 "not_ready" with the startup error."""
    specs = spec_summaries(CORPUS)
    if pipeline is None:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthInfo(status="not_ready", chunks=0, specs=specs, detail=detail)
    return HealthInfo(status="ok", chunks=pipeline.chunk_count, specs=specs)


@router.get("/config")
def config() -> ConfigInfo:
    """Default config and the allowed values of every field, for the settings panel."""
    return config_info()


@router.post("/ask", responses=_ERRORS)
def ask(body: AskRequest, pipeline: Annotated[RAGPipeline, Depends(get_pipeline)]) -> AnswerResult:
    """Answer with citations; hits are returned in final order (never re-sorted)."""
    return pipeline.answer(body.question, body.config)
