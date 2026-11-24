"""Download a 3GPP spec zip and extract its docx parts.

This module holds the one documented network exception outside `clients/` (ARCHITECTURE §4.1
rule 3): a one-off, offline download of the corpus zips from the 3GPP FTP archive.
"""

import hashlib
import logging
import os
import re
import zipfile
from contextlib import nullcontext
from pathlib import Path

import httpx

from spec_rag.schemas import SpecInfo

log = logging.getLogger(__name__)


def download_spec(
    info: SpecInfo, raw_dir: Path, *, force: bool = False, http: httpx.Client | None = None
) -> list[Path]:
    """Download info.url to raw_dir/<code>.zip (skip if present) and extract its .docx parts to
    raw_dir/<code>/; return the docx paths sorted by name."""
    zip_path = raw_dir / f"{info.code}.zip"
    if zip_path.exists() and not force:
        log.info("skipped download of %s (already present)", zip_path.name)
    else:
        with nullcontext(http) if http else _new_client() as client:
            _fetch(client, info, zip_path)
    return extract_docx(zip_path, raw_dir / info.code)


def extract_docx(zip_path: Path, out_dir: Path) -> list[Path]:
    """Extract only *.docx members, sorted by name; raise if the zip holds no .docx."""
    with zipfile.ZipFile(zip_path) as archive:
        members = sorted(
            (m for m in archive.namelist() if m.lower().endswith(".docx")),
            key=lambda m: Path(m).name,
        )
        if not members:
            raise ValueError(
                f"{zip_path.name} holds no .docx part (.doc is not supported): {archive.namelist()}"
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = [out_dir / Path(m).name for m in members]
        for member, path in zip(members, paths, strict=True):
            path.write_bytes(archive.read(member))
    return paths


def sha256_file(path: Path) -> str:
    """Return the hex sha256 digest of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _new_client() -> httpx.Client:
    return httpx.Client(follow_redirects=True, timeout=120)


def _fetch(client: httpx.Client, info: SpecInfo, zip_path: Path) -> None:
    """Stream info.url to zip_path atomically; a 404 raises with the versions that do exist."""
    log.info("downloading %s", info.url)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_suffix(".zip.part")
    with client.stream("GET", info.url) as response:
        if response.status_code == 404:
            raise FileNotFoundError(
                f"{info.url} not found; available: {_available_codes(client, info)}"
            )
        response.raise_for_status()
        with tmp.open("wb") as f:
            for block in response.iter_bytes():
                f.write(block)
    os.replace(tmp, zip_path)


def _available_codes(client: httpx.Client, info: SpecInfo) -> list[str]:
    """List the zips of the same spec in the archive directory, to report a missing version."""
    listing = client.get(info.url.rsplit("/", 1)[0] + "/").text
    prefix = re.escape(info.code.split("-")[0])
    return sorted(set(re.findall(rf"({prefix}-\w+)\.zip", listing)))
