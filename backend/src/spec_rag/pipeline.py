"""RAGPipeline (Facade): the single entry point the CLI, the API and the evaluation use."""

from collections.abc import Sized

from spec_rag.generation.generator import Generator
from spec_rag.retrieval.retriever import Retriever
from spec_rag.schemas import AnswerResult, PipelineConfig, RetrievalResult


class IndexNotBuiltError(RuntimeError):
    """The processed corpus or the vector index is missing; run build-corpus / index first."""


class RAGPipeline:
    """Retrieval then grounded generation; both collaborators are injected (no settings here)."""

    def __init__(self, retriever: Retriever, generator: Generator, chunks: Sized = ()) -> None:
        self._retriever = retriever
        self._generator = generator
        self._chunks = chunks

    @property
    def chunk_count(self) -> int:
        """Number of chunks in the searched corpus (read-only, for health reporting)."""
        return len(self._chunks)

    def retrieve(self, question: str, cfg: PipelineConfig | None = None) -> RetrievalResult:
        """Return the hits, route and sub-queries for the question."""
        return self._retriever.retrieve(question, cfg or PipelineConfig())

    def answer(self, question: str, cfg: PipelineConfig | None = None) -> AnswerResult:
        """Retrieve, then answer from the hits only, with validated citations."""
        cfg = cfg or PipelineConfig()
        retrieval = self._retriever.retrieve(question, cfg)
        generation = self._generator.generate(question, retrieval.hits, cfg)
        return AnswerResult(
            question=question,
            answer=generation.answer,
            refused=generation.refused,
            citations=generation.citations,
            invalid_citations=generation.invalid_citations,
            route=retrieval.route,
            sub_queries=retrieval.sub_queries,
            hits=retrieval.hits,
            config=cfg,
        )
