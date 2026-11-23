from pathlib import Path

from spec_rag.clients.cache import DiskCache


def test_set_get_round_trip(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path, "embed")
    key = DiskCache.make_key("model", "text")
    value = {"vector": [0.1, 0.2], "note": "§5.5.1"}
    assert cache.get(key) is None
    cache.set(key, value)
    assert cache.get(key) == value
    shard = tmp_path / "embed" / key[:2]
    assert [p.name for p in shard.iterdir()] == [f"{key}.json"]  # no temp file left behind


def test_make_key_stable_and_sensitive() -> None:
    key = DiskCache.make_key("model", {"b": 2, "a": 1}, 3)
    assert key == DiskCache.make_key("model", {"a": 1, "b": 2}, 3)
    assert key != DiskCache.make_key("other", {"a": 1, "b": 2}, 3)
    assert key != DiskCache.make_key("model", {"a": 1, "b": 9}, 3)
    assert key != DiskCache.make_key("model", {"a": 1, "b": 2}, 4)
