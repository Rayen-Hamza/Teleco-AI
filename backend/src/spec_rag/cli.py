"""Command-line entry point: `spec-rag <command>` (argument parsing + printing only)."""

import logging
import time
from typing import Annotated

import typer
import uvicorn

from spec_rag.container import IndexNotBuiltError, build_index_builder, build_pipeline
from spec_rag.ingestion.build import acquire_corpus, build_corpus
from spec_rag.ingestion.repository import CorpusRepository
from spec_rag.schemas import Hit, PipelineConfig, PromptName, RouterName, SearchMode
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


def _print_hits(hits: list[Hit]) -> None:
    """Hits in final order (scores only decrease within a spec, so never re-sort them)."""
    for hit in hits:
        title = hit.chunk.title[:60]
        typer.echo(
            f"  {hit.rank:>2}  {hit.chunk.label:<22} {title:<60} {hit.score:>8.4f}  {hit.stage}"
        )


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Question in English.")],
    search: Annotated[SearchMode, typer.Option(help="Candidate sources.")] = "hybrid",
    rerank: Annotated[bool, typer.Option(help="Cross-encoder reranking.")] = True,
    router: Annotated[RouterName, typer.Option(help="Spec router.")] = "keyword",
    decompose: Annotated[bool, typer.Option(help="LLM query decomposition.")] = False,
    parents: Annotated[bool, typer.Option(help="Add parent-section chunks.")] = False,
    prompt: Annotated[PromptName, typer.Option(help="Answer prompt.")] = "strict",
    k: Annotated[int, typer.Option("-k", help="Passages given to the LLM.")] = 6,
    candidates: Annotated[int, typer.Option(help="Pool size before rerank.")] = 30,
    max_per_section: Annotated[
        int | None, typer.Option(help="Max chunks per section in the top k (0 = no cap).")
    ] = 0,
    retrieve_only: Annotated[bool, typer.Option(help="Skip generation.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the JSON result.")] = False,
) -> None:
    """Answer one question from the command line."""
    cfg = PipelineConfig.model_validate(
        {
            "search": search,
            "rerank": rerank,
            "router": router,
            "decompose": decompose,
            "expand_parents": parents,
            "prompt": prompt,
            "k": k,
            "candidates": candidates,
            "max_per_section": max_per_section or None,
        }
    )
    try:
        pipeline = build_pipeline()
    except IndexNotBuiltError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    start = time.perf_counter()
    result = pipeline.retrieve(question, cfg) if retrieve_only else pipeline.answer(question, cfg)
    elapsed = time.perf_counter() - start
    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return
    typer.echo(f"route: {result.route or 'all specs'} | sub-queries: {result.sub_queries}")
    _print_hits(result.hits)
    if not retrieve_only:
        typer.echo(f"\n{result.answer}\n")
        typer.echo(f"citations: {result.citations} | refused: {result.refused}")
        if result.invalid_citations:
            typer.echo(f"INVALID citations: {result.invalid_citations}")
    typer.echo(f"({elapsed:.1f} s)", err=True)


@app.command()
def serve(
    port: Annotated[int, typer.Option(help="Port on 127.0.0.1.")] = 8000,
    reload: Annotated[bool, typer.Option(help="Restart on code changes (dev).")] = False,
) -> None:
    """Start the FastAPI server (docs at /docs); the pipeline is built once at startup."""
    uvicorn.run(
        "spec_rag.api.app:create_app", factory=True, host="127.0.0.1", port=port, reload=reload
    )
