"""Composition root: the only module that knows the concrete adapters and reads Settings."""

from typing import Literal

from spec_rag.clients.cache import DiskCache
from spec_rag.clients.cached import CachedChatModel, CachedEmbedder, CachedReranker
from spec_rag.clients.cloudflare import CloudflareEmbedder, CloudflareReranker, _CloudflareHttp
from spec_rag.clients.openai_chat import OpenAIChatModel
from spec_rag.indexing.bm25_index import BM25Index
from spec_rag.indexing.builder import IndexBuilder
from spec_rag.indexing.chroma_index import ChromaIndex
from spec_rag.indexing.chunk_store import ChunkStore
from spec_rag.ingestion.repository import CorpusRepository
from spec_rag.ports import ChatModel, Embedder, Reranker
from spec_rag.settings import Settings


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
