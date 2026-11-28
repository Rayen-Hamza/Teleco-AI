"""ChatModel adapter for OpenAI-compatible endpoints (Gemini and Groq)."""

from collections.abc import Sequence

import openai

from spec_rag.clients.retry import TransientError, retry_transient
from spec_rag.ports import Message


class OpenAIChatModel:
    """Chat completions over any OpenAI-compatible API; retries are ours, not the SDK's."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        client: openai.OpenAI | None = None,
    ) -> None:
        self._client = client or openai.OpenAI(base_url=base_url, api_key=api_key, max_retries=0)
        self._model = model
        self._temperature = temperature

    @property
    def model_id(self) -> str:
        """The model name sent to the API."""
        return self._model

    def complete(self, messages: Sequence[Message]) -> str:
        """Return the assistant reply; transient failures are retried."""
        return retry_transient(lambda: self._create(messages))

    def _create(self, messages: Sequence[Message]) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self._model, messages=list(messages), temperature=self._temperature
            )
        except (openai.RateLimitError, openai.APIConnectionError) as exc:
            raise TransientError(f"{self._model}: {exc}") from exc
        except openai.APIStatusError as exc:
            if exc.status_code >= 500:
                raise TransientError(f"{self._model}: HTTP {exc.status_code}") from exc
            raise
        content = response.choices[0].message.content
        if content is None:
            raise RuntimeError(f"{self._model}: empty reply ({response.choices[0].finish_reason})")
        return content
