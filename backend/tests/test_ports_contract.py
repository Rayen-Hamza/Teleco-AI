"""Port contracts, run against every implementation of each port (LSP).

The real adapters run on httpx.MockTransport servers backed by the fakes, so every
implementation must return exactly what the fake returns.
"""

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import openai
import pytest
from fakes import FakeChatModel, FakeEmbedder, FakeReranker

from spec_rag.clients.cache import DiskCache
from spec_rag.clients.cached import CachedChatModel, CachedEmbedder, CachedReranker
from spec_rag.clients.cloudflare import CloudflareEmbedder, CloudflareReranker, _CloudflareHttp
from spec_rag.clients.openai_chat import OpenAIChatModel
from spec_rag.ports import ChatModel, Embedder, Reranker

TEXTS = ["UE identity", "QoS flow", "cause #9", "UE identity"]
REPLIES = {"cause": "a reply"}


def cloudflare_server(request: httpx.Request) -> httpx.Response:
    """Workers AI stand-in: embeddings from FakeEmbedder, rerank scores from FakeReranker."""
    body = json.loads(request.content)
    if "text" in body:
        result: dict = {"data": FakeEmbedder().embed(body["text"])}
    else:
        texts = [context["text"] for context in body["contexts"]]
        scores = FakeReranker().score(body["query"], texts)
        result = {"response": [{"id": i, "score": s} for i, s in reversed(list(enumerate(scores)))]}
    return httpx.Response(200, json={"success": True, "result": result})


def chat_server(request: httpx.Request) -> httpx.Response:
    """OpenAI-compatible stand-in replying like FakeChatModel."""
    reply = FakeChatModel(REPLIES).complete(json.loads(request.content)["messages"])
    message = {"role": "assistant", "content": reply}
    choice = {"index": 0, "finish_reason": "stop", "message": message}
    return httpx.Response(
        200,
        json={
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "fake",
            "choices": [choice],
        },
    )


def cloudflare_http() -> _CloudflareHttp:
    return _CloudflareHttp(
        "acc", "tok", httpx.Client(transport=httpx.MockTransport(cloudflare_server))
    )


def openai_chat() -> OpenAIChatModel:
    http = httpx.Client(transport=httpx.MockTransport(chat_server))
    client = openai.OpenAI(
        api_key="k", base_url="https://llm.test/v1/", max_retries=0, http_client=http
    )
    return OpenAIChatModel("unused", "unused", "fake", client=client)


EMBEDDERS: dict[str, Callable[[Path], Embedder]] = {
    "fake": lambda _: FakeEmbedder(),
    "cached-fake": lambda tmp: CachedEmbedder(FakeEmbedder(), DiskCache(tmp, "e"), "fake"),
    "cloudflare": lambda _: CloudflareEmbedder(cloudflare_http(), "m", batch_size=3),
    "cached-cloudflare": lambda tmp: CachedEmbedder(
        CloudflareEmbedder(cloudflare_http(), "m", batch_size=3), DiskCache(tmp, "e"), "m"
    ),
}
RERANKERS: dict[str, Callable[[Path], Reranker]] = {
    "fake": lambda _: FakeReranker(),
    "cached-fake": lambda tmp: CachedReranker(FakeReranker(), DiskCache(tmp, "r"), "fake"),
    "cloudflare": lambda _: CloudflareReranker(cloudflare_http(), "m"),
    "cached-cloudflare": lambda tmp: CachedReranker(
        CloudflareReranker(cloudflare_http(), "m"), DiskCache(tmp, "r"), "m"
    ),
}
CHAT_MODELS: dict[str, Callable[[Path], ChatModel]] = {
    "fake": lambda _: FakeChatModel(REPLIES),
    "cached-fake": lambda tmp: CachedChatModel(FakeChatModel(REPLIES), DiskCache(tmp, "c")),
    "openai": lambda _: openai_chat(),
    "cached-openai": lambda tmp: CachedChatModel(openai_chat(), DiskCache(tmp, "c")),
}


@pytest.fixture(params=EMBEDDERS)
def embedder(request: pytest.FixtureRequest, tmp_path: Path) -> Embedder:
    return EMBEDDERS[request.param](tmp_path)


@pytest.fixture(params=RERANKERS)
def reranker(request: pytest.FixtureRequest, tmp_path: Path) -> Reranker:
    return RERANKERS[request.param](tmp_path)


@pytest.fixture(params=CHAT_MODELS)
def chat_model(request: pytest.FixtureRequest, tmp_path: Path) -> ChatModel:
    return CHAT_MODELS[request.param](tmp_path)


def test_embedder_one_vector_per_text_in_order(embedder: Embedder) -> None:
    vectors = embedder.embed(TEXTS)
    assert len(vectors) == len(TEXTS)
    assert vectors == [embedder.embed([text])[0] for text in TEXTS]
    assert vectors == FakeEmbedder().embed(TEXTS)
    assert embedder.embed(TEXTS) == vectors


def test_embedder_empty_input(embedder: Embedder) -> None:
    assert embedder.embed([]) == []


def test_reranker_one_score_per_text_in_order(reranker: Reranker) -> None:
    scores = reranker.score("UE identity", TEXTS)
    assert scores == [reranker.score("UE identity", [text])[0] for text in TEXTS]
    assert scores == FakeReranker().score("UE identity", TEXTS)
    assert scores[0] > scores[1]
    assert reranker.score("UE identity", TEXTS) == scores


def test_reranker_empty_input(reranker: Reranker) -> None:
    assert reranker.score("UE identity", []) == []


def test_chat_model_replies_deterministically(chat_model: ChatModel) -> None:
    messages = [{"role": "user", "content": "What is cause #9?"}]
    assert chat_model.model_id == "fake"
    assert chat_model.complete(messages) == "a reply"
    assert chat_model.complete(messages) == "a reply"
    assert chat_model.complete([{"role": "user", "content": "Say OK"}]) == "OK"
