"""Query rewriters: turn a question into the search queries to run (Strategy)."""

from typing import Protocol

from spec_rag.llm_json import parse_json_reply
from spec_rag.ports import ChatModel
from spec_rag.prompts import DECOMPOSE_PROMPT


class QueryRewriter(Protocol):
    """Rewrites a question into one or more search queries."""

    def rewrite(self, question: str) -> list[str]:
        """Return a non-empty list: the question itself or standalone sub-queries."""
        ...


class IdentityRewriter:
    """No rewriting."""

    def rewrite(self, question: str) -> list[str]:
        """Return [question]."""
        return [question]


class LLMDecomposer:
    """Asks the chat model to split a question into at most `max_sub` standalone sub-queries."""

    def __init__(self, chat: ChatModel, max_sub: int = 3) -> None:
        if max_sub < 1:
            raise ValueError("max_sub must be >= 1")
        self._chat = chat
        self._max_sub = max_sub

    def rewrite(self, question: str) -> list[str]:
        """Return the model's sub-queries (stripped, deduped, truncated), or [question]."""
        reply = self._chat.complete(
            [
                {"role": "system", "content": DECOMPOSE_PROMPT},
                {"role": "user", "content": question},
            ]
        )
        try:
            sub_queries = _parse_sub_queries(reply)
        except ValueError:
            return [question]
        return _clean(sub_queries)[: self._max_sub] or [question]


def _parse_sub_queries(reply: str) -> list[object]:
    """Parse `{"sub_queries": [...]}` (or a bare JSON list); ValueError otherwise."""
    data = parse_json_reply(reply)
    items = data.get("sub_queries") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError(f"expected a 'sub_queries' list, got {reply!r}")
    return items


def _clean(items: list[object]) -> list[str]:
    """Keep non-empty strings, stripped, deduped case-insensitively, in order."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if not isinstance(item, str) or not (text := item.strip()):
            continue
        if (key := text.casefold()) not in seen:
            seen.add(key)
            out.append(text)
    return out
