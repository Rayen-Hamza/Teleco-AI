"""FastAPI adapter: TestClient on a fake pipeline injected through `create_app`; no network."""

from collections.abc import Iterator
from typing import get_args

import httpx
import openai
import pytest
from fakes import make_chunk
from fastapi.testclient import TestClient
from pydantic import Field
from pydantic.fields import FieldInfo

from spec_rag.api.app import create_app
from spec_rag.api.dto import field_options
from spec_rag.clients.retry import TransientError
from spec_rag.container import IndexNotBuiltError
from spec_rag.pipeline import RAGPipeline
from spec_rag.schemas import (
    AnswerResult,
    Hit,
    PipelineConfig,
    PromptName,
    RetrievalResult,
    RouterName,
    SearchMode,
)

QUESTION = "What does cause #9 mean in 5GMM?"
ANSWER = "Cause #9 means UE identity cannot be derived by the network. [TS 24.501 §A.1]"
# Scores deliberately not sorted: hits alternate specs after routing, the API must keep the order.
HITS = [
    Hit(chunk=make_chunk("24.501:A.1:0", "cause 9"), score=0.4, rank=1, stage="rerank"),
    Hit(chunk=make_chunk("23.501:5.3.2:0", "registration"), score=0.9, rank=2, stage="rerank"),
]


class FakePipeline:
    """Stands in for RAGPipeline: records the calls, answers or raises a scripted error."""

    def __init__(self, error: Exception | None = None, chunk_count: int = 42) -> None:
        self.error = error
        self.chunk_count = chunk_count
        self.calls: list[tuple[str, PipelineConfig]] = []

    def answer(self, question: str, cfg: PipelineConfig | None = None) -> AnswerResult:
        cfg = cfg or PipelineConfig()
        self.calls.append((question, cfg))
        if self.error:
            raise self.error
        return AnswerResult(
            question=question,
            answer=ANSWER,
            refused=False,
            citations=["24.501:A.1"],
            invalid_citations=[],
            route=["24.501", "23.501"],
            sub_queries=[question],
            hits=HITS,
            config=cfg,
        )

    def retrieve(self, question: str, cfg: PipelineConfig | None = None) -> RetrievalResult:
        raise AssertionError("the API only answers")


def _never_build() -> RAGPipeline:
    raise AssertionError("an injected pipeline must not be rebuilt")


@pytest.fixture
def fake() -> FakePipeline:
    return FakePipeline()


@pytest.fixture
def client(fake: FakePipeline) -> Iterator[TestClient]:
    with TestClient(create_app(fake, build=_never_build)) as c:  # type: ignore[arg-type]
        yield c


def _not_built() -> RAGPipeline:
    raise IndexNotBuiltError("no chunks in data/processed; run `spec-rag build-corpus`")


# --- health -------------------------------------------------------------------------------


def test_health_ok_reports_chunk_count_and_specs(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["chunks"] == 42
    assert body["detail"] is None
    assert [(s["spec"], s["version"], s["release"]) for s in body["specs"]] == [
        ("23.501", "18.12.0", "Rel-18"),
        ("24.501", "18.14.0", "Rel-18"),
    ]
    assert all(s["title"] for s in body["specs"])


def test_app_starts_without_index_and_health_is_503_not_ready() -> None:
    with TestClient(create_app(build=_not_built)) as c:
        response = c.get("/api/health")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["chunks"] == 0
    assert "build-corpus" in body["detail"]
    assert len(body["specs"]) == 2


def test_ask_without_index_is_503_with_the_startup_message() -> None:
    with TestClient(create_app(build=_not_built)) as c:
        response = c.post("/api/ask", json={"question": QUESTION})
    assert response.status_code == 503
    assert "build-corpus" in response.json()["detail"]


def test_lifespan_builds_the_pipeline_once_per_app() -> None:
    builds: list[FakePipeline] = []

    def build() -> FakePipeline:
        builds.append(FakePipeline(chunk_count=7))
        return builds[-1]

    with TestClient(create_app(build=build)) as c:  # type: ignore[arg-type]
        assert c.get("/api/health").json()["chunks"] == 7
        c.post("/api/ask", json={"question": QUESTION})
        c.post("/api/ask", json={"question": QUESTION})
    assert len(builds) == 1
    assert len(builds[0].calls) == 2


# --- config -------------------------------------------------------------------------------


def test_config_defaults_are_the_pipeline_defaults(client: TestClient) -> None:
    body = client.get("/api/config").json()
    assert PipelineConfig.model_validate(body["defaults"]) == PipelineConfig()
    assert body["defaults"]["max_per_section"] is None


def test_config_describes_every_pipeline_config_field(client: TestClient) -> None:
    options = client.get("/api/config").json()["options"]
    assert set(options) == set(PipelineConfig.model_fields)


@pytest.mark.parametrize(
    ("field", "literal"),
    [("search", SearchMode), ("router", RouterName), ("prompt", PromptName)],
)
def test_config_choices_match_the_literals(client: TestClient, field: str, literal: object) -> None:
    option = client.get("/api/config").json()["options"][field]
    assert option["kind"] == "choice"
    assert option["choices"] == list(get_args(literal))
    assert option["nullable"] is False


def test_config_bools_and_int_bounds(client: TestClient) -> None:
    options = client.get("/api/config").json()["options"]
    for name in ("rerank", "decompose", "expand_parents"):
        assert options[name]["kind"] == "bool"
    assert (options["k"]["min"], options["k"]["max"]) == (1, 20)
    assert (options["candidates"]["min"], options["candidates"]["max"]) == (5, 100)
    cap = options["max_per_section"]
    assert (cap["kind"], cap["min"], cap["max"], cap["nullable"]) == ("int", 1, None, True)


def test_unsupported_config_field_type_fails_loudly() -> None:
    field: FieldInfo = Field(0.5)
    field.annotation = float
    with pytest.raises(TypeError, match="unsupported"):
        field_options(field)


# --- ask ----------------------------------------------------------------------------------


def test_ask_returns_the_answer_result_with_hits_in_pipeline_order(
    client: TestClient, fake: FakePipeline
) -> None:
    response = client.post("/api/ask", json={"question": QUESTION})
    assert response.status_code == 200
    result = AnswerResult.model_validate(response.json())
    assert result.answer == ANSWER
    assert result.citations == ["24.501:A.1"]
    assert [h.chunk.chunk_id for h in result.hits] == ["24.501:A.1:0", "23.501:5.3.2:0"]
    assert result.config == PipelineConfig()
    assert fake.calls == [(QUESTION, PipelineConfig())]


def test_ask_honours_a_partial_config_and_echoes_it(client: TestClient, fake: FakePipeline) -> None:
    payload = {"question": QUESTION, "config": {"rerank": False, "router": "none"}}
    body = client.post("/api/ask", json=payload).json()
    expected = PipelineConfig(rerank=False, router="none")
    assert fake.calls[0][1] == expected
    assert body["config"] == expected.model_dump()


def test_ask_passes_every_config_field(client: TestClient, fake: FakePipeline) -> None:
    cfg = PipelineConfig(
        search="bm25",
        rerank=False,
        router="llm",
        decompose=True,
        expand_parents=True,
        prompt="paper",
        k=3,
        candidates=10,
        max_per_section=2,
    )
    client.post("/api/ask", json={"question": QUESTION, "config": cfg.model_dump()})
    assert fake.calls[0][1] == cfg


def test_ask_strips_the_question(client: TestClient, fake: FakePipeline) -> None:
    client.post("/api/ask", json={"question": f"  {QUESTION}\n"})
    assert fake.calls[0][0] == QUESTION


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 1001},
        {"question": QUESTION, "config": {"router": "magic"}},
        {"question": QUESTION, "config": {"k": 0}},
        {"question": QUESTION, "config": {"max_per_section": 0}},
    ],
)
def test_invalid_requests_are_422_and_never_reach_the_pipeline(
    client: TestClient, fake: FakePipeline, payload: dict
) -> None:
    assert client.post("/api/ask", json=payload).status_code == 422
    assert fake.calls == []


@pytest.mark.parametrize(
    "error",
    [
        TransientError("gemini: HTTP 429 key=secret"),
        openai.APIConnectionError(request=httpx.Request("POST", "https://llm.example/v1")),
        httpx.ConnectError("https://api.example/accounts/secret-id"),
    ],
)
def test_upstream_failures_are_502_without_leaking_the_raw_message(error: Exception) -> None:
    with TestClient(create_app(FakePipeline(error=error), build=_never_build)) as c:  # type: ignore[arg-type]
        response = c.post("/api/ask", json={"question": QUESTION})
    assert response.status_code == 502
    detail = response.json()["detail"]
    assert type(error).__name__ in detail
    assert "secret" not in detail


# --- HTTP plumbing ------------------------------------------------------------------------


def test_cors_allows_the_vite_dev_server_only(client: TestClient) -> None:
    def preflight(origin: str) -> httpx.Response:
        headers = {"Origin": origin, "Access-Control-Request-Method": "POST"}
        return client.options("/api/ask", headers=headers)

    for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
        assert preflight(origin).headers["access-control-allow-origin"] == origin
    assert "access-control-allow-origin" not in preflight("http://evil.example").headers


def test_openapi_documents_the_three_endpoints(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert set(paths) == {"/api/health", "/api/config", "/api/ask"}
    assert "502" in paths["/api/ask"]["post"]["responses"]
