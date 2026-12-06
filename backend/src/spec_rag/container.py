"""Composition root: the only module that knows the concrete adapters and reads Settings."""

from collections.abc import Mapping
from typing import Any, Literal, get_args

import httpx
import openai

from spec_rag.clients.cache import DiskCache
from spec_rag.clients.cached import CachedChatModel, CachedEmbedder, CachedReranker
from spec_rag.clients.cloudflare import CloudflareEmbedder, CloudflareReranker, _CloudflareHttp
from spec_rag.clients.openai_chat import OpenAIChatModel
from spec_rag.clients.retry import TransientError
from spec_rag.generation.generator import Generator
from spec_rag.generation.prompt_strategies import PaperPrompt, PromptStrategy, StrictPrompt
from spec_rag.indexing.bm25_index import BM25Index
from spec_rag.indexing.builder import IndexBuilder
from spec_rag.indexing.chroma_index import ChromaIndex
from spec_rag.indexing.chunk_store import ChunkStore
from spec_rag.ingestion.repository import CorpusRepository
from spec_rag.pipeline import IndexNotBuiltError, RAGPipeline
from spec_rag.ports import ChatModel, Embedder, Reranker
from spec_rag.retrieval.retriever import Retriever
from spec_rag.retrieval.rewriters import IdentityRewriter, LLMDecomposer
from spec_rag.retrieval.routers import KeywordRouter, LLMRouter, NoRouter, Router
from spec_rag.retrieval.sources import CandidateSource, DenseSource, LexicalSource
from spec_rag.schemas import PromptName, RouterName, SearchMode
from spec_rag.settings import Settings, get_settings

__all__ = ["UPSTREAM_ERRORS", "IndexNotBuiltError", "build_pipeline", "check_registry"]

# Failures of the remote model services the adapters call, after their retries are spent.
UPSTREAM_ERRORS: tuple[type[Exception], ...] = (TransientError, openai.APIError, httpx.HTTPError)


def _cloudflare_http(s: Settings) -> _CloudflareHttp:
    return _CloudflareHttp(s.cf_account_id, s.cf_api_token)


def build_embedder(s: Settings) -> Embedder:
    """Cached Cloudflare embedder."""
    inner = CloudflareEmbedder(_cloudflare_http(s), s.embed_model)
    return CachedEmbedder(inner, DiskCache(s.cache_dir, f"embed/{s.embed_model}"), s.embed_model)


def build_reranker(s: Settings) -> Reranker:
    """Cached Cloudflare reranker."""
    inner = CloudflareReranker(_cloudflare_http(s), s.rerank_model)
    return CachedReranker(inner, DiskCache(s.cache_dir, f"rerank/{s.rerank_model}"), s.rerank_model)


def build_chat_model(s: Settings, role: Literal["generator", "judge"]) -> ChatModel:
    """Cached chat model: Gemini (`llm_*` settings) as generator, Groq (`judge_*`) as judge."""
    endpoints = {
        "generator": (s.llm_base_url, s.llm_api_key, s.llm_model),
        "judge": (s.judge_base_url, s.judge_api_key, s.judge_model),
    }
    base_url, api_key, model = endpoints[role]
    inner = OpenAIChatModel(base_url, api_key, model)
    return CachedChatModel(inner, DiskCache(s.cache_dir, f"chat/{model}"))


def build_chunk_store(s: Settings) -> ChunkStore:
    """Chunk store loaded from the processed chunks.jsonl."""
    return ChunkStore(CorpusRepository(s.processed_dir).load_chunks())


def build_vector_index(s: Settings) -> ChromaIndex:
    """Persistent Chroma index under the index directory."""
    return ChromaIndex(s.index_dir / "chroma")


def build_lexical_index(store: ChunkStore) -> BM25Index:
    """In-memory BM25 index over every chunk of the store."""
    return BM25Index(store.all())


def build_index_builder(s: Settings) -> IndexBuilder:
    """Index builder syncing the Chroma index with the chunks through the cached embedder."""
    return IndexBuilder(build_chunk_store(s), build_embedder(s), build_vector_index(s))


def check_registry(name: str, registry: Mapping[Any, object], literal: Any) -> None:
    """Fail fast if the registry's keys differ from the values of its config `Literal`."""
    expected, actual = set(get_args(literal)), set(registry)
    if expected != actual:
        raise ValueError(
            f"{name} registry does not match its Literal: "
            f"missing {sorted(expected - actual)}, unexpected {sorted(actual - expected, key=str)}"
        )


def _load_store(s: Settings) -> ChunkStore:
    hint = "run `spec-rag build-corpus`"
    try:
        store = build_chunk_store(s)
    except FileNotFoundError as exc:
        raise IndexNotBuiltError(f"no processed corpus ({exc}); {hint}") from exc
    if not len(store):
        raise IndexNotBuiltError(f"no chunks in {s.processed_dir}; {hint}")
    return store


def _sources(s: Settings, store: ChunkStore) -> dict[SearchMode, tuple[CandidateSource, ...]]:
    """Search-mode registry; "hybrid" is just both sources (fused by RRF in the retriever)."""
    vectors = build_vector_index(s)
    if not vectors.ids():
        raise IndexNotBuiltError(f"empty vector index in {s.index_dir}; run `spec-rag index`")
    dense = DenseSource(build_embedder(s), vectors)
    lexical = LexicalSource(build_lexical_index(store))
    return {"hybrid": (dense, lexical), "dense": (dense,), "bm25": (lexical,)}


def build_pipeline(s: Settings | None = None) -> RAGPipeline:
    """Assemble adapters + strategy registries; IndexNotBuiltError if chunks/index are missing.

    Builds the BM25 index (~2.4 s): call it once per process.
    """
    s = s or get_settings()
    store = _load_store(s)
    sources = _sources(s, store)
    chat = build_chat_model(s, "generator")  # also drives the LLM router and the decomposer
    routers: dict[RouterName, Router] = {
        "keyword": KeywordRouter(),
        "llm": LLMRouter(chat),
        "none": NoRouter(),
    }
    prompts: dict[PromptName, PromptStrategy] = {"strict": StrictPrompt(), "paper": PaperPrompt()}
    check_registry("search", sources, SearchMode)
    check_registry("router", routers, RouterName)
    check_registry("prompt", prompts, PromptName)
    retriever = Retriever(
        store=store,
        sources=sources,
        routers=routers,
        rewriters={False: IdentityRewriter(), True: LLMDecomposer(chat)},
        reranker=build_reranker(s),
    )
    return RAGPipeline(retriever, Generator(chat, prompts), chunks=store)
