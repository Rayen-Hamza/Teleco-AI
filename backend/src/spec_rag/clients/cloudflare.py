"""Cloudflare Workers AI adapters: bge-m3 embeddings and bge-reranker-base scores."""

import logging
from collections.abc import Sequence

import httpx

from spec_rag.clients.retry import TransientError, retry_transient

log = logging.getLogger(__name__)

_API = "https://api.cloudflare.com/client/v4/accounts"


class _CloudflareHttp:
    """Minimal Workers AI client shared by the adapters (composition, not inheritance)."""

    def __init__(self, account_id: str, api_token: str, http: httpx.Client | None = None) -> None:
        self._url = f"{_API}/{account_id}/ai/run"
        self._headers = {"Authorization": f"Bearer {api_token}"}
        self._http = http or httpx.Client(timeout=60.0)
        self._logged: set[str] = set()

    def run(self, model: str, payload: dict) -> dict:
        """POST /ai/run/{model} and return its 'result', retrying 429/5xx/timeouts.

        Any other HTTP error raises RuntimeError with the response body.
        """
        return retry_transient(lambda: self._post(model, payload))

    def _post(self, model: str, payload: dict) -> dict:
        try:
            response = self._http.post(f"{self._url}/{model}", json=payload, headers=self._headers)
        except httpx.TransportError as exc:
            raise TransientError(f"{model}: {exc!r}") from exc
        if response.status_code == 429 or response.status_code >= 500:
            raise TransientError(f"{model}: HTTP {response.status_code}")
        if response.is_error:
            raise RuntimeError(f"{model}: HTTP {response.status_code}: {response.text}")
        if model not in self._logged:
            self._logged.add(model)
            log.debug("first raw response from %s: %.500s", model, response.text)
        return response.json()["result"]


class CloudflareEmbedder:
    """Embedder over Workers AI, sending `batch_size` texts per request."""

    def __init__(self, http: _CloudflareHttp, model: str, batch_size: int = 50) -> None:
        self._http = http
        self._model = model
        self._batch_size = batch_size

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text, in input order; [] -> [] with no request."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            result = self._http.run(self._model, {"text": batch})
            vectors.extend(result["data"] if "data" in result else result["response"])
        return vectors


class CloudflareReranker:
    """Reranker over Workers AI; texts are truncated to `max_chars`.

    2000 chars is about 525 tokens of 3GPP prose (3.8 chars/token), so it is a safety net for
    oversized inputs; it cannot bound tokens exactly (dense tables run near 2.3 chars/token).
    """

    def __init__(self, http: _CloudflareHttp, model: str, max_chars: int = 2000) -> None:
        self._http = http
        self._model = model
        self._max_chars = max_chars

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return one score per text, in input order; [] -> [] with no request."""
        if not texts:
            return []
        truncated = sum(len(text) > self._max_chars for text in texts)
        if truncated:
            log.info(
                "reranker: truncated %d/%d texts to %d chars",
                truncated,
                len(texts),
                self._max_chars,
            )
        payload = {
            "query": query,
            "contexts": [{"text": text[: self._max_chars]} for text in texts],
            "top_k": len(texts),
        }
        result = self._http.run(self._model, payload)
        by_id = {item["id"]: item["score"] for item in result["response"]}
        return [by_id[i] for i in range(len(texts))]
