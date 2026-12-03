"""Command-line entry point: `spec-rag <command>` (argument parsing + printing only)."""

import logging
import time
from typing import Annotated

import typer

from spec_rag.container import build_index_builder
from spec_rag.ingestion.build import acquire_corpus, build_corpus
from spec_rag.ingestion.repository import CorpusRepository
from spec_rag.settings import CORPUS, get_settings

app = typer.Typer(help="RAG chatbot over 3GPP TS 23.501 and TS 24.501.", no_args_is_help=True)


@app.command()
def download(
    force: Annotated[bool, typer.Option(help="Re-download and re-convert.")] = False,
) -> None:
    """Download the spec zips, extract the docx files and convert them to markdown."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = get_settings()
    for spec in acquire_corpus(CORPUS, s.raw_dir, s.md_dir, force=force):
        typer.echo(
            f"TS {spec.info.spec} V{spec.info.version} | zip sha256 {spec.zip_sha256} | "
            f"docx {', '.join(spec.docx_names)} | md {spec.md_path.stat().st_size / 1e6:.1f} MB"
        )


@app.command("build-corpus")
def build_corpus_command() -> None:
    """Parse the markdown into sections, chunk them and save the processed corpus."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = get_settings()
    stats = build_corpus(CORPUS, s.md_dir, CorpusRepository(s.processed_dir))
    for st in stats.per_spec:
        typer.echo(
            f"TS {st.spec} V{st.version}: {st.sections} sections -> {st.chunks} chunks "
            f"from {st.chunked_sections} sections | words mean {st.mean_words:.0f} "
            f"max {st.max_words} | {st.multi_chunk_sections} multi-chunk sections"
        )
    typer.echo(
        f"chunk words {stats.chunk_words} vs section words {stats.section_words} "
        f"(+{stats.overlap_pct:.1f}% from overlap); saved to {s.processed_dir}"
    )


@app.command()
def index(
    rebuild: Annotated[bool, typer.Option(help="Delete every stored vector first.")] = False,
) -> None:
    """Embed the missing chunks and sync the vector index (cached: re-runs cost no API calls)."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # request URLs carry the account id
    start = time.perf_counter()
    report = build_index_builder(get_settings()).sync(rebuild=rebuild)
    typer.echo(f"{report} in {time.perf_counter() - start:.1f} s")


@app.command()
def ask(question: Annotated[str, typer.Argument(help="Question in English.")]) -> None:
    """Answer one question from the command line."""
    typer.echo("not implemented (T08)")


@app.command()
def serve() -> None:
    """Start the FastAPI server."""
    typer.echo("not implemented (T09)")
