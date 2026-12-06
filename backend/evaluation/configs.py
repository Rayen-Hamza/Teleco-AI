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

GENERATION_K = 6  # passages given to the generator (the PipelineConfig default)


def _generation(**changes: object) -> PipelineConfig:
    """A generation config: the default (LLM-routed) pipeline with `changes`, k = GENERATION_K."""
    return FULL.model_copy(update={"k": GENERATION_K, **changes})


# Required rows first (full and one component removed each), then the extras (names in EXTRA).
GENERATION_CONFIGS: dict[str, PipelineConfig] = {
    "full": _generation(),
    "no_hybrid": _generation(search="dense"),
    "no_rerank": _generation(rerank=False),
    "no_routing": _generation(router="none"),
    "paper_prompt": _generation(prompt="paper"),
    "decompose": _generation(decompose=True),
    "cap1": _generation(max_per_section=1),
}

# The generation configs the brief requires to compare against `full`: (name, component removed).
GENERATION_MINUS_ONE: dict[str, str] = {
    "no_hybrid": "hybrid search",
    "no_rerank": "reranker",
    "no_routing": "routing",
}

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


def describe(cfg: PipelineConfig) -> dict[str, str]:
    """The ablation columns of a config (report tables)."""
    extra = [
        flag
        for flag, on in [
            ("decompose", cfg.decompose),
            ("parents", cfg.expand_parents),
            (f"cap {cfg.max_per_section}", cfg.max_per_section is not None),
            (f"{cfg.prompt} prompt", cfg.prompt != FULL.prompt),
        ]
        if on
    ]
    return {
        "search": cfg.search,
        "rerank": "✓" if cfg.rerank else "✗",
        "router": cfg.router,
        "extra": ", ".join(extra),
    }
