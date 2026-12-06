"""Generator: prompt strategy → chat model → answer with validated citations."""

from collections.abc import Mapping, Sequence

from spec_rag.generation.citations import invalid_citations, is_refusal, parse_citations
from spec_rag.generation.context import build_context
from spec_rag.generation.prompt_strategies import PromptStrategy
from spec_rag.ports import ChatModel
from spec_rag.schemas import REFUSAL, GenerationResult, Hit, PipelineConfig, PromptName


class Generator:
    """Builds the prompt chosen by `cfg.prompt`, asks the chat model, post-processes the reply."""

    def __init__(self, chat: ChatModel, prompts: Mapping[PromptName, PromptStrategy]) -> None:
        self._chat = chat
        self._prompts = prompts

    def generate(self, question: str, hits: Sequence[Hit], cfg: PipelineConfig) -> GenerationResult:
        """Answer from the hits only; no hits means the refusal without any model call."""
        if not hits:
            return _refusal()
        strategy = self._prompts[cfg.prompt]
        raw = self._chat.complete(strategy.build_messages(question, build_context(hits)))
        answer = strategy.extract_answer(raw)
        citations = parse_citations(answer)
        if is_refusal(answer) and not citations:
            return _refusal()
        return GenerationResult(
            answer=answer,
            refused=False,
            citations=citations,
            invalid_citations=invalid_citations(citations, hits),
        )


def _refusal() -> GenerationResult:
    """The exact refusal sentence (an uncited refusal reply is normalised to it)."""
    return GenerationResult(answer=REFUSAL, refused=True, citations=[], invalid_citations=[])
