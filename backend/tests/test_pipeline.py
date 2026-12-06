"""RAGPipeline end to end on fakes only (no container, no adapters: DIP), plus import rules."""

import ast
from collections.abc import Sequence
from pathlib import Path

import pytest
from fakes import FakeChatModel, FakeReranker, FakeSource, make_chunk

from spec_rag.generation.generator import Generator
from spec_rag.generation.prompt_strategies import PaperPrompt, StrictPrompt
from spec_rag.indexing.chunk_store import ChunkStore
from spec_rag.pipeline import RAGPipeline
from spec_rag.retrieval.retriever import Retriever
from spec_rag.retrieval.rewriters import IdentityRewriter
from spec_rag.retrieval.routers import KeywordRouter, NoRouter
from spec_rag.schemas import REFUSAL, Chunk, PipelineConfig

CHUNKS = [
    make_chunk("24.501:A.1:0", "cause 9 ue identity cannot be derived by the network", parent="A"),
    make_chunk("24.501:9.11.3.2:0", "5gmm cause information element"),
    make_chunk("23.501:5.3.2:0", "registration management"),
]
QUESTION = "What does cause #9 mean in 5GMM?"
REPLY = "Cause #9 means UE identity cannot be derived by the network. [TS 24.501 §A.1]"


class Rig:
    """A pipeline built by hand from fakes, the way container.py builds the real one."""

    def __init__(self, dense_ids: list[str], chunks: Sequence[Chunk] = ()) -> None:
        self.chat = FakeChatModel(default=REPLY)
        source = FakeSource("dense", dense_ids)
        retriever = Retriever(
            store=ChunkStore(CHUNKS),
            sources={"hybrid": (source,), "dense": (source,), "bm25": (source,)},
            routers={"keyword": KeywordRouter(), "llm": NoRouter(), "none": NoRouter()},
            rewriters={False: IdentityRewriter(), True: IdentityRewriter()},
            reranker=FakeReranker(),
        )
        generator = Generator(self.chat, {"strict": StrictPrompt(), "paper": PaperPrompt()})
        self.pipeline = RAGPipeline(retriever, generator, chunks=chunks)


def test_answer_runs_retrieval_then_generation() -> None:
    rig = Rig(["24.501:9.11.3.2:0", "24.501:A.1:0", "23.501:5.3.2:0"])
    cfg = PipelineConfig(k=2, rerank=False, router="keyword")  # hits keep the source order
    result = rig.pipeline.answer(QUESTION, cfg)
    assert result.question == QUESTION
    assert result.answer == REPLY
    assert not result.refused
    assert result.citations == ["24.501:A.1"]
    assert result.invalid_citations == []
    assert result.route == ["24.501"]
    assert result.sub_queries == [QUESTION]
    assert [h.chunk.chunk_id for h in result.hits] == ["24.501:9.11.3.2:0", "24.501:A.1:0"]
    assert result.config == cfg
    assert len(rig.chat.calls) == 1


def test_retrieve_matches_the_hits_answer_uses_and_skips_the_model() -> None:
    rig = Rig(["24.501:A.1:0", "23.501:5.3.2:0"])
    retrieval = rig.pipeline.retrieve(QUESTION)
    assert retrieval.hits == rig.pipeline.answer(QUESTION).hits
    assert len(rig.chat.calls) == 1  # only the answer() call


def test_default_config_is_used_when_none_is_given() -> None:
    result = Rig(["24.501:A.1:0"]).pipeline.answer(QUESTION)
    assert result.config == PipelineConfig()


def test_no_hits_gives_the_exact_refusal_without_a_model_call() -> None:
    rig = Rig([])
    result = rig.pipeline.answer("Which RRC message carries the NR measurement configuration?")
    assert result.answer == REFUSAL
    assert result.refused
    assert result.hits == []
    assert rig.chat.calls == []


def test_invalid_citation_surfaces_in_the_answer_result() -> None:
    rig = Rig(["24.501:A.1:0"])
    rig.chat.default = "X. [TS 24.501 §A.1] Y. [TS 24.501 §5.5.1.2.4]"
    result = rig.pipeline.answer(QUESTION)
    assert result.citations == ["24.501:A.1", "24.501:5.5.1.2.4"]
    assert result.invalid_citations == ["24.501:5.5.1.2.4"]


# --- Architecture rules (ARCHITECTURE §3.1, §4.1) ----------------------------------------------

SRC = Path(__file__).parents[1] / "src" / "spec_rag"
CORE = sorted((SRC / "generation").glob("*.py")) + [SRC / "pipeline.py"]
ALLOWED = {"spec_rag.ports", "spec_rag.schemas", "spec_rag.prompts", "spec_rag.llm_json"}


def _spec_rag_imports(path: Path) -> list[str]:
    modules = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("spec_rag"):
            modules.append(node.module)
        if isinstance(node, ast.Import):
            modules.extend(a.name for a in node.names if a.name.startswith("spec_rag"))
    return modules


@pytest.mark.parametrize("path", CORE, ids=lambda p: p.name)
def test_generation_and_pipeline_import_no_adapters(path: Path) -> None:
    own = ("spec_rag.generation.", "spec_rag.retrieval.") if path.name == "pipeline.py" else ()
    own += ("spec_rag.generation.",)
    for module in _spec_rag_imports(path):
        assert module in ALLOWED or module.startswith(own), f"{path.name} imports {module}"


@pytest.mark.parametrize("path", sorted((SRC / "generation").glob("*.py")), ids=lambda p: p.name)
def test_generation_never_imports_retrieval(path: Path) -> None:
    assert not any(m.startswith("spec_rag.retrieval") for m in _spec_rag_imports(path))


@pytest.mark.parametrize("path", CORE, ids=lambda p: p.name)
def test_core_never_compares_the_prompt_name(path: Path) -> None:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Compare):
            for side in (node.left, *node.comparators):
                assert not (isinstance(side, ast.Attribute) and side.attr == "prompt")


def test_chunk_count_delegates_to_the_injected_corpus() -> None:
    assert Rig([]).pipeline.chunk_count == 0  # none injected
    assert Rig([], chunks=CHUNKS).pipeline.chunk_count == 3
