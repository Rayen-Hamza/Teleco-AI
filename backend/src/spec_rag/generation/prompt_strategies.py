"""Prompt strategies (Strategy): how messages are built and how the reply is post-processed."""

import re
from typing import Protocol

from spec_rag.ports import Message
from spec_rag.prompts import PAPER_PROMPT, STRICT_SYSTEM


class PromptStrategy(Protocol):
    """Turns (question, context) into chat messages and the raw reply into the answer."""

    def build_messages(self, question: str, context: str) -> list[Message]:
        """Return the messages sent to the chat model."""
        ...

    def extract_answer(self, raw: str) -> str:
        """Return the answer shown to the user from the model's raw reply."""
        ...


class StrictPrompt:
    """Default: grounding/citation/refusal rules as system message, context + question as user."""

    def build_messages(self, question: str, context: str) -> list[Message]:
        """System rules, then the context and the question."""
        return [
            {"role": "system", "content": STRICT_SYSTEM},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]

    def extract_answer(self, raw: str) -> str:
        """The reply itself, stripped."""
        return raw.strip()


_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_DOCS_RE = re.compile(r"<docs>(.*?)</docs>", re.DOTALL | re.IGNORECASE)


class PaperPrompt:
    """Ablation: the TelcoAI paper prompt (one user message, <answer>/<docs> tags)."""

    def build_messages(self, question: str, context: str) -> list[Message]:
        """The paper template filled with the question and the context."""
        content = PAPER_PROMPT.format(question=question, context=context)
        return [{"role": "user", "content": content}]

    def extract_answer(self, raw: str) -> str:
        """The <answer> body, plus the <docs> labels as a sources line; the full text if untagged.

        The paper prompt asks for the used doc names in <docs>, not inline; keeping them as a
        "Sources:" line lets the same citation parser score both prompts.
        """
        answer = _ANSWER_RE.search(raw)
        if answer is None:
            return raw.strip()
        docs = _DOCS_RE.search(raw)
        sources = docs[1].strip() if docs else ""
        return f"{answer[1].strip()}\n\nSources: {sources}" if sources else answer[1].strip()
