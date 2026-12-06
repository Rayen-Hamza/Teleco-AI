"""FastAPI dependencies: the pipeline the lifespan built, read from `app.state`."""

from fastapi import Request

from spec_rag.container import IndexNotBuiltError
from spec_rag.pipeline import RAGPipeline


def get_optional_pipeline(request: Request) -> RAGPipeline | None:
    """The built pipeline, or None when startup could not build it."""
    return request.app.state.pipeline


def get_not_ready_detail(request: Request) -> str:
    """Why the pipeline is missing (the startup error message)."""
    return request.app.state.not_ready_detail or "the pipeline has not been built"


def get_pipeline(request: Request) -> RAGPipeline:
    """The built pipeline; IndexNotBuiltError (→ 503) when there is none."""
    pipeline = get_optional_pipeline(request)
    if pipeline is None:
        raise IndexNotBuiltError(get_not_ready_detail(request))
    return pipeline
