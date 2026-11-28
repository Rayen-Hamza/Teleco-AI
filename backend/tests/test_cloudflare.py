"""Cloudflare adapters against httpx.MockTransport (no network)."""

import json
from collections.abc import Callable

import httpx
import pytest

from spec_rag.clients.cloudflare import CloudflareEmbedder, CloudflareReranker, _CloudflareHttp

Handler = Callable[[httpx.Request], httpx.Response]


class Recorder:
    """MockTransport handler that records requests and answers from a list of responses."""

    def __init__(self, respond: Handler) -> None:
        self.respond = respond
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.respond(request)

    def http(self) -> _CloudflareHttp:
        return _CloudflareHttp("acc", "tok", httpx.Client(transport=httpx.MockTransport(self)))


def ok(result: dict) -> httpx.Response:
    return httpx.Response(200, json={"success": True, "result": result})


def echo_embeddings(request: httpx.Request) -> httpx.Response:
    texts = json.loads(request.content)["text"]
    return ok({"shape": [len(texts), 1], "data": [[float(t.split()[-1])] for t in texts]})


def test_embedder_batches_and_keeps_order() -> None:
    recorder = Recorder(echo_embeddings)
    embedder = CloudflareEmbedder(recorder.http(), "@cf/baai/bge-m3", batch_size=50)
    texts = [f"text {i}" for i in range(120)]
    vectors = embedder.embed(texts)
    assert [len(json.loads(r.content)["text"]) for r in recorder.requests] == [50, 50, 20]
    assert vectors == [[float(i)] for i in range(120)]
    request = recorder.requests[0]
    assert (
        str(request.url)
        == "https://api.cloudflare.com/client/v4/accounts/acc/ai/run/@cf/baai/bge-m3"
    )
    assert request.headers["authorization"] == "Bearer tok"


def test_embedder_reads_response_shape() -> None:
    recorder = Recorder(lambda _: ok({"response": [[0.5, 0.25]]}))
    assert CloudflareEmbedder(recorder.http(), "m").embed(["x"]) == [[0.5, 0.25]]


def test_embedder_empty_input_makes_no_request() -> None:
    recorder = Recorder(echo_embeddings)
    assert CloudflareEmbedder(recorder.http(), "m").embed([]) == []
    assert recorder.requests == []


def test_reranker_maps_ids_back_to_input_order() -> None:
    recorder = Recorder(
        lambda _: ok(
            {
                "response": [
                    {"id": 2, "score": 0.9},
                    {"id": 0, "score": 0.5},
                    {"id": 1, "score": 0.1},
                ]
            }
        )
    )
    reranker = CloudflareReranker(recorder.http(), "rr", max_chars=5)
    assert reranker.score("q", ["a", "b", "long text"]) == [0.5, 0.1, 0.9]
    body = json.loads(recorder.requests[0].content)
    assert body == {
        "query": "q",
        "contexts": [{"text": "a"}, {"text": "b"}, {"text": "long "}],
        "top_k": 3,
    }


def test_reranker_empty_input_makes_no_request() -> None:
    recorder = Recorder(lambda _: ok({"response": []}))
    assert CloudflareReranker(recorder.http(), "rr").score("q", []) == []
    assert recorder.requests == []


def test_429_is_retried() -> None:
    responses = iter([httpx.Response(429, text="slow down"), ok({"data": [[1.0]]})])
    recorder = Recorder(lambda _: next(responses))
    assert CloudflareEmbedder(recorder.http(), "m").embed(["x"]) == [[1.0]]
    assert len(recorder.requests) == 2


def test_400_fails_immediately_with_body() -> None:
    recorder = Recorder(lambda _: httpx.Response(400, text="bad input"))
    with pytest.raises(RuntimeError, match="bad input"):
        CloudflareEmbedder(recorder.http(), "m").embed(["x"])
    assert len(recorder.requests) == 1
