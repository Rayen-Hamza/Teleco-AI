from pathlib import Path

from fakes import FakeChatModel, FakeEmbedder, FakeReranker

from spec_rag.clients.cache import DiskCache
from spec_rag.clients.cached import CachedChatModel, CachedEmbedder, CachedReranker


def test_embedder_second_call_makes_no_inner_call(tmp_path: Path) -> None:
    inner = FakeEmbedder()
    cached = CachedEmbedder(inner, DiskCache(tmp_path, "embed/m"), "m")
    first = cached.embed(["a", "b", "c"])
    assert cached.embed(["a", "b", "c"]) == first
    assert inner.calls == [["a", "b", "c"]]


def test_embedder_sends_only_misses_and_keeps_order(tmp_path: Path) -> None:
    inner = FakeEmbedder()
    cached = CachedEmbedder(inner, DiskCache(tmp_path, "embed/m"), "m")
    cached.embed(["b", "d"])
    vectors = cached.embed(["a", "b", "c", "d", "e"])
    assert inner.calls[-1] == ["a", "c", "e"]
    assert vectors == FakeEmbedder().embed(["a", "b", "c", "d", "e"])


def test_embedder_cache_is_per_model(tmp_path: Path) -> None:
    inner = FakeEmbedder()
    cache = DiskCache(tmp_path, "embed/shared")
    CachedEmbedder(inner, cache, "m1").embed(["a"])
    CachedEmbedder(inner, cache, "m2").embed(["a"])
    assert len(inner.calls) == 2


def test_reranker_caches_per_query_and_texts(tmp_path: Path) -> None:
    inner = FakeReranker()
    cached = CachedReranker(inner, DiskCache(tmp_path, "rerank/m"), "m")
    first = cached.score("q x", ["x", "y"])
    assert cached.score("q x", ["x", "y"]) == first
    cached.score("q x", ["y", "x"])
    cached.score("other", ["x", "y"])
    assert len(inner.calls) == 3


def test_chat_model_caches_per_messages(tmp_path: Path) -> None:
    inner = FakeChatModel({"hello": "hi"}, model_id="m")
    cached = CachedChatModel(inner, DiskCache(tmp_path, "chat/m"))
    messages = [{"role": "user", "content": "hello"}]
    assert cached.complete(messages) == "hi"
    assert cached.complete(messages) == "hi"
    assert cached.complete([{"role": "system", "content": "hello"}]) == "hi"
    assert len(inner.calls) == 2
    assert cached.model_id == "m"


def test_chat_cache_survives_a_new_instance(tmp_path: Path) -> None:
    messages = [{"role": "user", "content": "hello"}]
    CachedChatModel(FakeChatModel(default="first"), DiskCache(tmp_path, "chat/m")).complete(
        messages
    )
    inner = FakeChatModel(default="second")
    assert CachedChatModel(inner, DiskCache(tmp_path, "chat/m")).complete(messages) == "first"
    assert inner.calls == []
