import hashlib
import io
import zipfile
from pathlib import Path

import httpx
import pytest

from spec_rag.ingestion.download import download_spec, extract_docx, sha256_file
from spec_rag.schemas import SpecInfo

INFO = SpecInfo(
    spec="23.501",
    title="System architecture for the 5G System (5GS); Stage 2",
    version="18.12.0",
    release="Rel-18",
    code="23501-ic0",
    url="https://example.test/archive/23_series/23.501/23501-ic0.zip",
)


def make_zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(b"3gpp")
    assert sha256_file(path) == hashlib.sha256(b"3gpp").hexdigest()


def test_extract_docx_keeps_only_docx_sorted(tmp_path: Path) -> None:
    zip_path = tmp_path / "spec.zip"
    zip_path.write_bytes(make_zip({"b.docx": b"B", "readme.txt": b"x", "dir/a.docx": b"A"}))
    paths = extract_docx(zip_path, tmp_path / "out")
    assert [p.name for p in paths] == ["a.docx", "b.docx"]
    assert paths[0].read_bytes() == b"A"
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["a.docx", "b.docx"]


def test_extract_docx_raises_without_docx(tmp_path: Path) -> None:
    zip_path = tmp_path / "spec.zip"
    zip_path.write_bytes(make_zip({"spec.doc": b"old"}))
    with pytest.raises(ValueError, match="no .docx"):
        extract_docx(zip_path, tmp_path / "out")


def test_download_spec_writes_zip_then_skips(tmp_path: Path) -> None:
    payload = make_zip({"23501-ic0.docx": b"docx"})
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=payload)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    paths = download_spec(INFO, tmp_path, http=http)
    assert (tmp_path / "23501-ic0.zip").read_bytes() == payload
    assert paths == [tmp_path / "23501-ic0" / "23501-ic0.docx"]
    assert download_spec(INFO, tmp_path, http=http) == paths
    assert calls == [INFO.url]


def test_download_spec_404_lists_available_versions(tmp_path: Path) -> None:
    listing = '<a href="/x/23501-ia0.zip">23501-ia0.zip</a> <a href="/x/23501-ib0.zip">b</a>'

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".zip"):
            return httpx.Response(404)
        return httpx.Response(200, text=listing)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(FileNotFoundError, match=r"\['23501-ia0', '23501-ib0'\]"):
        download_spec(INFO, tmp_path, http=http)
    assert not (tmp_path / "23501-ic0.zip").exists()
