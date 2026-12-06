"""Shared pydantic contracts (ARCHITECTURE §6.1)."""

from typing import Literal

from pydantic import BaseModel, Field

REFUSAL = "I could not find this information in the documents."
Spec = Literal["23.501", "24.501"]
SPECS: tuple[Spec, ...] = ("23.501", "24.501")
# Strategy names: the keys of the registries in container.py (one source of truth).
SearchMode = Literal["hybrid", "dense", "bm25"]
RouterName = Literal["keyword", "llm", "none"]
PromptName = Literal["strict", "paper"]


class SpecInfo(BaseModel):
    """One document of the corpus: identity, version and download URL."""

    spec: Spec  # "23.501"
    title: str  # "System architecture for the 5G System (5GS); Stage 2"
    version: str  # "18.12.0"
    release: str  # "Rel-18"
    code: str  # "23501-ic0"  (3GPP file code)
    url: str  # full FTP URL of the zip


class Section(BaseModel):
    """A numbered clause (or annex) of a spec with its breadcrumb and body text."""

    spec: Spec
    version: str
    release: str
    section: str  # "5.5.1.2.4" | "A" | "A.2"
    title: str  # "Initial registration initiation"
    path: list[str]  # ["5 Elementary procedures …", "5.5 …", …, "5.5.1.2.4 Initial …"]
    parent: str | None  # "5.5.1.2" (section number of the parent) or None for top level
    text: str  # body text WITHOUT the heading line

    @property
    def section_id(self) -> str:
        """Global id, e.g. "24.501:5.5.1.2.4"."""
        return f"{self.spec}:{self.section}"


class Chunk(BaseModel):
    """A retrievable piece of one section, carrying all of the section's metadata."""

    chunk_id: str  # "24.501:5.5.1.2.4:0"
    section_id: str  # "24.501:5.5.1.2.4"
    spec: Spec
    version: str
    release: str
    section: str
    title: str
    path: list[str]
    parent: str | None
    text: str

    @property
    def label(self) -> str:
        """Citation label shown to the LLM, e.g. "[TS 24.501 §5.5.1.2.4]"."""
        return f"[TS {self.spec} §{self.section}]"

    @property
    def embed_text(self) -> str:
        """Text sent to the embedder: label, title, breadcrumb, body."""
        return f"{self.label} {self.title}\n{' > '.join(self.path)}\n\n{self.text}"


class PipelineConfig(BaseModel):
    """Every switchable component; drives the CLI, API, UI toggles and eval configs."""

    search: SearchMode = "hybrid"
    rerank: bool = True
    router: RouterName = "llm"  # best in T12 (R@5 0.802 vs 0.753); falls back to keyword
    decompose: bool = False
    expand_parents: bool = False
    prompt: PromptName = "strict"
    k: int = Field(6, ge=1, le=20)  # passages given to the LLM
    candidates: int = Field(30, ge=5, le=100)  # pool size before rerank
    max_per_section: int | None = Field(None, ge=1)  # chunks per section in top k; None: no cap


class Hit(BaseModel):
    """A chunk in a ranking, with the stage that produced its score."""

    chunk: Chunk
    score: float
    rank: int  # 1-based, final order
    stage: Literal["dense", "bm25", "fused", "rerank", "parent"]


class RetrievalResult(BaseModel):
    """Final hits plus how the question was routed and rewritten."""

    hits: list[Hit]
    route: list[Spec] | None  # None when router == "none" (unfiltered)
    sub_queries: list[str]


class GenerationResult(BaseModel):
    """An answer with its parsed and validated citations."""

    answer: str
    refused: bool
    citations: list[str]  # normalised section ids ("24.501:5.5.1.2.4"), first-appearance order
    invalid_citations: list[str]  # cited but not present in the provided passages


class AnswerResult(BaseModel):
    """Everything one question produced end to end (API/eval payload)."""

    question: str
    answer: str
    refused: bool
    citations: list[str]
    invalid_citations: list[str]
    route: list[Spec] | None
    sub_queries: list[str]
    hits: list[Hit]
    config: PipelineConfig


def section_matches(retrieved: str, gold: str) -> bool:
    """True if section id `retrieved` equals `gold` or is a descendant of it (same spec)."""
    r_spec, _, r_section = retrieved.partition(":")
    g_spec, _, g_section = gold.partition(":")
    return r_spec == g_spec and (r_section == g_section or r_section.startswith(g_section + "."))
