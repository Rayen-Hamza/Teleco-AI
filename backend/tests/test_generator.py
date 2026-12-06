"""Generator: refusal short-circuit, prompt selection by key, citation post-processing."""

from fakes import FakeChatModel, make_chunk

from spec_rag.generation.context import build_context
from spec_rag.generation.generator import Generator
from spec_rag.generation.prompt_strategies import PaperPrompt, StrictPrompt
from spec_rag.ports import Message
from spec_rag.prompts import STRICT_SYSTEM
from spec_rag.schemas import REFUSAL, Hit, PipelineConfig

QUESTION = "What does cause #9 mean in 5GMM?"
HITS = [
    Hit(
        chunk=make_chunk("24.501:A.1:0", "Cause #9 UE identity", title="Causes"),
        score=0.9,
        rank=1,
        stage="rerank",
    ),
    Hit(
        chunk=make_chunk("23.501:5.3.2:0", "Registration", title="Reg"),
        score=0.5,
        rank=2,
        stage="rerank",
    ),
]


def generator(reply: str) -> tuple[Generator, FakeChatModel]:
    chat = FakeChatModel(default=reply)
    return Generator(chat, {"strict": StrictPrompt(), "paper": PaperPrompt()}), chat


def test_build_context_joins_labelled_blocks_in_rank_order() -> None:
    context = build_context(HITS)
    first, second = context.split("\n\n---\n\n")
    assert first == "[TS 24.501 §A.1] Causes\nA.1 Causes\n\nCause #9 UE identity"
    assert second.startswith("[TS 23.501 §5.3.2] Reg\n")


def test_no_hits_refuses_without_calling_the_model() -> None:
    gen, chat = generator("should not be used")
    result = gen.generate(QUESTION, [], PipelineConfig())
    assert result.answer == REFUSAL
    assert result.refused
    assert result.citations == [] and result.invalid_citations == []
    assert chat.calls == []


def test_answer_citations_are_parsed_and_validated() -> None:
    reply = (
        "Cause #9 means X. [TS 24.501 §A.1]\nIt relates to registration [TS 23.501 §5.3.2]. "
        "See also [TS 24.501 §A] and [TS 38.331 §5.5.2]."
    )
    result = generator(reply)[0].generate(QUESTION, HITS, PipelineConfig())
    assert result.answer == reply
    assert not result.refused
    assert result.citations == ["24.501:A.1", "23.501:5.3.2", "24.501:A", "38.331:5.5.2"]
    assert result.invalid_citations == ["24.501:A", "38.331:5.5.2"]


def test_strict_prompt_is_the_default_and_carries_the_context() -> None:
    gen, chat = generator("X [TS 24.501 §A.1]")
    gen.generate(QUESTION, HITS, PipelineConfig())
    [messages] = chat.calls
    assert messages[0] == {"role": "system", "content": STRICT_SYSTEM}
    assert build_context(HITS) in messages[1]["content"]


def test_prompt_is_picked_by_key_and_its_extraction_applies() -> None:
    gen, chat = generator(
        "reasoning <answer>Cause #9 means X.</answer><docs>[TS 24.501 §A.1]</docs>"
    )
    result = gen.generate(QUESTION, HITS, PipelineConfig(prompt="paper"))
    [messages] = chat.calls
    assert [m["role"] for m in messages] == ["user"]
    assert result.answer == "Cause #9 means X.\n\nSources: [TS 24.501 §A.1]"
    assert result.citations == ["24.501:A.1"] and result.invalid_citations == []


class RecordingPrompt:
    """A third strategy: the generator must use any registered key without code changes (OCP)."""

    def __init__(self) -> None:
        self.questions: list[str] = []

    def build_messages(self, question: str, context: str) -> list[Message]:
        self.questions.append(question)
        return [{"role": "user", "content": question}]

    def extract_answer(self, raw: str) -> str:
        return raw.upper()


def test_generator_dispatches_through_the_registry_only() -> None:
    prompt = RecordingPrompt()
    gen = Generator(FakeChatModel(default="x [TS 24.501 §A.1]"), {"strict": prompt})
    result = gen.generate(QUESTION, HITS, PipelineConfig())
    assert prompt.questions == [QUESTION]
    assert result.answer == "X [TS 24.501 §A.1]"


def test_uncited_refusal_reply_is_normalised_to_the_exact_sentence() -> None:
    result = generator("i could not find this information in the documents")[0].generate(
        QUESTION, HITS, PipelineConfig()
    )
    assert result.answer == REFUSAL
    assert result.refused
    assert result.citations == []


def test_partial_answer_with_citations_is_not_a_refusal() -> None:
    reply = f"Cause #9 means X. [TS 24.501 §A.1] For the timer part: {REFUSAL}"
    result = generator(reply)[0].generate(QUESTION, HITS, PipelineConfig())
    assert not result.refused
    assert result.answer == reply
    assert result.citations == ["24.501:A.1"]
