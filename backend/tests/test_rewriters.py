"""Query rewriters: identity, LLM decomposition, and the QueryRewriter contract."""

import json
from collections.abc import Callable

import pytest
from fakes import FakeChatModel

from spec_rag.prompts import DECOMPOSE_PROMPT
from spec_rag.retrieval.rewriters import IdentityRewriter, LLMDecomposer, QueryRewriter

Q = "Describe the registration procedure and the NAS messages exchanged between the UE and the AMF."


def _reply(*sub_queries: object) -> str:
    return json.dumps({"sub_queries": list(sub_queries)})


def test_identity_rewriter() -> None:
    assert IdentityRewriter().rewrite(Q) == [Q]


def test_decomposer_returns_sub_queries_and_sends_prompt() -> None:
    chat = FakeChatModel(
        default=_reply("What is the registration procedure?", "Which NAS messages?")
    )
    assert LLMDecomposer(chat).rewrite(Q) == [
        "What is the registration procedure?",
        "Which NAS messages?",
    ]
    assert chat.calls[0] == [
        {"role": "system", "content": DECOMPOSE_PROMPT},
        {"role": "user", "content": Q},
    ]


def test_decomposer_accepts_fenced_json() -> None:
    chat = FakeChatModel(default="```json\n" + _reply("a?", "b?") + "\n```")
    assert LLMDecomposer(chat).rewrite(Q) == ["a?", "b?"]


def test_decomposer_truncates_to_max_sub() -> None:
    chat = FakeChatModel(default=_reply("q1", "q2", "q3", "q4", "q5"))
    assert LLMDecomposer(chat).rewrite(Q) == ["q1", "q2", "q3"]
    assert LLMDecomposer(chat, max_sub=2).rewrite(Q) == ["q1", "q2"]


def test_decomposer_strips_and_dedupes_case_insensitively() -> None:
    chat = FakeChatModel(default=_reply("  What is X? ", "what is x?", "", 3, None, "What is Y?"))
    assert LLMDecomposer(chat).rewrite(Q) == ["What is X?", "What is Y?"]


def test_decomposer_dedupes_before_truncating() -> None:
    chat = FakeChatModel(default=_reply("a", "A", "a ", "b", "c", "d"))
    assert LLMDecomposer(chat).rewrite(Q) == ["a", "b", "c"]


def test_decomposer_accepts_bare_list() -> None:
    assert LLMDecomposer(FakeChatModel(default='["a?", "b?"]')).rewrite(Q) == ["a?", "b?"]


@pytest.mark.parametrize(
    "reply",
    [
        "garbage",
        "",
        '{"sub_queries": []}',
        '{"sub_queries": ["", "   "]}',
        '{"sub_queries": "one string"}',
        '{"queries": ["a"]}',
        "42",
    ],
)
def test_decomposer_falls_back_to_question(reply: str) -> None:
    assert LLMDecomposer(FakeChatModel(default=reply)).rewrite(Q) == [Q]


def test_decomposer_rejects_bad_max_sub() -> None:
    with pytest.raises(ValueError):
        LLMDecomposer(FakeChatModel(), max_sub=0)


# --- Contract: every QueryRewriter -------------------------------------------------------------

REWRITERS: dict[str, Callable[[], QueryRewriter]] = {
    "identity": IdentityRewriter,
    "llm": lambda: LLMDecomposer(FakeChatModel(default=_reply("q1", "q2", "q3", "q4"))),
    "llm-simple": lambda: LLMDecomposer(FakeChatModel(default=_reply(Q))),
    "llm-garbage": lambda: LLMDecomposer(FakeChatModel(default="garbage")),
}


@pytest.mark.parametrize("name", REWRITERS)
@pytest.mark.parametrize("question", [Q, "What does 5GMM cause #9 mean?"])
def test_rewriter_contract(name: str, question: str) -> None:
    queries = REWRITERS[name]().rewrite(question)
    assert isinstance(queries, list) and 1 <= len(queries) <= 3
    assert all(isinstance(q, str) and q.strip() for q in queries)
    assert len({q.casefold() for q in queries}) == len(queries)
