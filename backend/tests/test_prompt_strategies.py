"""Prompt strategies: message shapes and answer extraction."""

import pytest

from spec_rag.generation.prompt_strategies import PaperPrompt, PromptStrategy, StrictPrompt
from spec_rag.prompts import PAPER_PROMPT, STRICT_SYSTEM
from spec_rag.schemas import REFUSAL

QUESTION = "What does cause #9 mean in 5GMM?"
CONTEXT = "[TS 24.501 §A.1] Causes related to UE identification\nA > A.1\n\nCause #9 ..."


@pytest.mark.parametrize("strategy", [StrictPrompt(), PaperPrompt()], ids=["strict", "paper"])
def test_every_strategy_sends_the_question_and_the_context(strategy: PromptStrategy) -> None:
    messages = strategy.build_messages(QUESTION, CONTEXT)
    assert all(set(m) == {"role", "content"} for m in messages)
    assert messages[-1]["role"] == "user"
    assert QUESTION in messages[-1]["content"]
    assert CONTEXT in messages[-1]["content"]


def test_strict_prompt_puts_the_rules_in_the_system_message() -> None:
    system, user = StrictPrompt().build_messages(QUESTION, CONTEXT)
    assert system == {"role": "system", "content": STRICT_SYSTEM}
    assert user["content"] == f"Context:\n{CONTEXT}\n\nQuestion: {QUESTION}"


def test_strict_system_states_the_brief_rules() -> None:
    assert REFUSAL in STRICT_SYSTEM
    assert "English" in STRICT_SYSTEM
    assert "[TS 24.501 §5.5.1.2.4]" in STRICT_SYSTEM


def test_strict_prompt_extract_strips() -> None:
    assert StrictPrompt().extract_answer("  X [TS 24.501 §A.1]\n") == "X [TS 24.501 §A.1]"


def test_paper_prompt_is_one_user_message_from_the_template() -> None:
    [message] = PaperPrompt().build_messages(QUESTION, CONTEXT)
    assert message == {
        "role": "user",
        "content": PAPER_PROMPT.format(question=QUESTION, context=CONTEXT),
    }
    assert f"<question> {QUESTION} </question>" in message["content"]


def test_paper_prompt_extracts_the_answer_tag() -> None:
    raw = "Step 1: read.\n<answer>\n Cause #9 means X. \n</answer>"
    assert PaperPrompt().extract_answer(raw) == "Cause #9 means X."


def test_paper_prompt_keeps_the_docs_as_a_sources_line() -> None:
    raw = "think...<answer>Cause #9 means X.</answer>\n<docs>[TS 24.501 §A.1]</docs>"
    assert PaperPrompt().extract_answer(raw) == "Cause #9 means X.\n\nSources: [TS 24.501 §A.1]"


def test_paper_prompt_ignores_empty_docs() -> None:
    assert PaperPrompt().extract_answer("<answer>X</answer><docs> </docs>") == "X"


def test_paper_prompt_without_tags_returns_the_full_text() -> None:
    assert PaperPrompt().extract_answer("  Cause #9 means X.  ") == "Cause #9 means X."
