"""OpenAIChatModel against an OpenAI client on httpx.MockTransport (no network)."""

import json
from collections.abc import Iterator

import httpx
import openai
import pytest

from spec_rag.clients.openai_chat import OpenAIChatModel


def completion(content: str | None) -> httpx.Response:
    message = {"role": "assistant", "content": content}
    choice = {"index": 0, "finish_reason": "stop", "message": message}
    body = {"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [choice]}
    return httpx.Response(200, json=body)


def model_with(
    responses: Iterator[httpx.Response], requests: list[httpx.Request]
) -> OpenAIChatModel:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return next(responses)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = openai.OpenAI(
        api_key="k", base_url="https://llm.test/v1/", max_retries=0, http_client=http
    )
    return OpenAIChatModel("unused", "unused", "gemini-x", client=client)


def test_sends_model_messages_and_temperature() -> None:
    requests: list[httpx.Request] = []
    model = model_with(iter([completion("OK")]), requests)
    assert model.model_id == "gemini-x"
    assert model.complete([{"role": "user", "content": "Say OK"}]) == "OK"
    body = json.loads(requests[0].content)
    assert body == {
        "model": "gemini-x",
        "messages": [{"role": "user", "content": "Say OK"}],
        "temperature": 0.0,
    }


@pytest.mark.parametrize("status", [429, 503])
def test_rate_limit_and_server_errors_are_retried(status: int) -> None:
    requests: list[httpx.Request] = []
    model = model_with(iter([httpx.Response(status, json={}), completion("OK")]), requests)
    assert model.complete([{"role": "user", "content": "hi"}]) == "OK"
    assert len(requests) == 2


def test_client_errors_fail_immediately() -> None:
    requests: list[httpx.Request] = []
    model = model_with(iter([httpx.Response(400, json={"error": {"message": "bad"}})]), requests)
    with pytest.raises(openai.BadRequestError):
        model.complete([{"role": "user", "content": "hi"}])
    assert len(requests) == 1


def test_empty_reply_raises() -> None:
    model = model_with(iter([completion(None)]), [])
    with pytest.raises(RuntimeError, match="empty reply"):
        model.complete([{"role": "user", "content": "hi"}])
