"""Named pipeline configurations for the ablations: one dict entry per experiment (data, OCP)."""

from spec_rag.schemas import PipelineConfig

# The default pipeline (LLM router since T12); the generation configs start from it.
FULL = PipelineConfig()

RETRIEVAL_K = 10  # hits per question for the retrieval metrics (recall@1..10, MRR@10)
# The retrieval grid was measured with the keyword router as its "route" setting; pinning it keeps
# results/retrieval.md reproducible after the default router became "llm".
_RETRIEVAL_BASE = FULL.model_copy(update={"router": "keyword", "k": RETRIEVAL_K})


def _retrieval(**changes: object) -> PipelineConfig:
    """A retrieval config: the keyword-routed full pipeline with `changes`, k = RETRIEVAL_K."""
    return _RETRIEVAL_BASE.model_copy(update=changes)


# search × rerank × router grid of the brief, plus the extra rows (names in EXTRA).
RETRIEVAL_CONFIGS: dict[str, PipelineConfig] = {
    "bm25": _retrieval(search="bm25", rerank=False, router="none"),
    "dense": _retrieval(search="dense", rerank=False, router="none"),
    "dense+route": _retrieval(search="dense", rerank=False),
    "dense+rerank": _retrieval(search="dense", router="none"),
    "dense+rerank+route": _retrieval(search="dense"),
    "hybrid": _retrieval(rerank=False, router="none"),
    "hybrid+route": _retrieval(rerank=False),
    "hybrid+rerank": _retrieval(router="none"),
    "full": _retrieval(),
    "full+llm_router": _retrieval(router="llm"),
    "full+decompose": _retrieval(decompose=True),
    "full+parents": _retrieval(expand_parents=True),
    "full+cap1": _retrieval(max_per_section=1),
    "full+cap1+decompose": _retrieval(max_per_section=1, decompose=True),
}

# The configs the brief requires to compare against `full`: (name, component removed).
MINUS_ONE: dict[str, str] = {
    "dense+rerank+route": "hybrid search",
    "hybrid+route": "reranker",
    "hybrid+rerank": "routing",
}

GENERATION_CONFIGS: dict[str, PipelineConfig] = {}  # filled by T13

# Non-required configs (retrieval and generation): run after the required ones, skippable.
EXTRA = {
    "full+llm_router",
    "full+decompose",
    "full+parents",
    "full+cap1",
    "full+cap1+decompose",
    "paper_prompt",
    "decompose",
    "cap1",
}
