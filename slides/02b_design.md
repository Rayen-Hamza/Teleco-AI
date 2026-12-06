# 02b · Design and code quality (Conception et qualité du code)

Source material for one "code quality" slide (the brief grades "Qualité du code: structure,
lisibilité, reproductibilité"). Every excerpt below is copied from the code; file paths are
relative to `backend/src/spec_rag/` unless they start with `backend/` or `frontend/`.

**The one-sentence claim:** *every ablation in our results is a config flag, not a code
branch, because each variation point is a Strategy chosen by key from a registry, behind ports
that the tests replace with fakes.*

---

## 1. SOLID, with one concrete example each

### S: Single responsibility

Each class has one reason to change. The HTTP adapter only speaks HTTP; caching is a separate
decorator; `Retriever` only sequences stages; `Generator` only builds the prompt and
post-processes; `api/routes.py` only translates HTTP.

`generation/generator.py`:
```python
def generate(self, question: str, hits: Sequence[Hit], cfg: PipelineConfig) -> GenerationResult:
    """Answer from the hits only; no hits means the refusal without any model call."""
    if not hits:
        return _refusal()
    strategy = self._prompts[cfg.prompt]
    raw = self._chat.complete(strategy.build_messages(question, build_context(hits)))
```
The generator does not know the provider, the cache, the retry policy or the prompt text.

### O: Open/closed

Every variation point of `PipelineConfig` is a strategy looked up by key; the core has no
`if cfg.router == "llm"` branch.

`retrieval/retriever.py`:
```python
def _rewrite(self, question: str, cfg: PipelineConfig) -> list[str]:
    return self._rewriters[cfg.decompose].rewrite(question)

def _route(self, question: str, cfg: PipelineConfig) -> list[Spec] | None:
    return self._routers[cfg.router].route(question)
```

### L: Liskov substitution

Every implementation of a port honours the same contract (order, empty input, determinism), so
fakes, cached decorators and real adapters are interchangeable. One parametrised test suite
runs against all of them.

`backend/tests/test_ports_contract.py`:
```python
EMBEDDERS: dict[str, Callable[[Path], Embedder]] = {
    "fake": lambda _: FakeEmbedder(),
    "cached-fake": lambda tmp: CachedEmbedder(FakeEmbedder(), DiskCache(tmp, "e"), "fake"),
    "cloudflare": lambda _: CloudflareEmbedder(cloudflare_http(), "m", batch_size=3),
    ...
@pytest.fixture(params=EMBEDDERS)
def embedder(request: pytest.FixtureRequest, tmp_path: Path) -> Embedder:
```
(The "cloudflare" entries run against an `httpx.MockTransport`, not the network.) Same idea for
the indexes in `backend/tests/test_index_contract.py` and the candidate sources in
`backend/tests/test_sources.py`. Also: `NoRouter` returns `None`, `IdentityRewriter` returns
`[question]`, so "off" is just another strategy.

### I: Interface segregation

Five tiny ports, one or two methods each; no "god client".

`ports.py`:
```python
class Reranker(Protocol):
    """Scores (query, text) pairs with a cross-encoder."""

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return one score per text, in input order; higher = better."""
```
(`Embedder.embed`, `Reranker.score`, `ChatModel.complete`, `VectorIndex.search/upsert/ids/delete`,
`LexicalIndex.search`.)

### D: Dependency inversion

The core depends on the ports; concrete classes are injected through constructors.
`pipeline.py` takes its collaborators, it never builds them:
```python
class RAGPipeline:
    """Retrieval then grounded generation; both collaborators are injected (no settings here)."""

    def __init__(self, retriever: Retriever, generator: Generator, chunks: Sized = ()) -> None:
        self._retriever = retriever
        self._generator = generator
```
Rule: `retrieval/`, `generation/`, `pipeline.py` never import `clients/` or `indexing/`.

---

## 2. Patterns (ARCHITECTURE §3.2), with the code that applies them

| Pattern | Where (real code) | What it buys us |
|---|---|---|
| **Ports & Adapters** | `ports.py` ↔ `clients/cloudflare.py`, `clients/openai_chat.py`, `indexing/chroma_index.py`, `indexing/bm25_index.py` | Swap Cloudflare / Gemini / Chroma without touching the core; fakes in tests |
| **Composition root / DI** | `container.py` (`build_pipeline`, `build_embedder`, `build_reranker`, `build_chat_model`); constructor injection everywhere | One module knows the concrete classes and reads the settings |
| **Strategy** | Routers `KeywordRouter` / `LLMRouter` / `NoRouter` (`retrieval/routers.py`); rewriters `IdentityRewriter` / `LLMDecomposer` (`retrieval/rewriters.py`); sources `DenseSource` / `LexicalSource` (`retrieval/sources.py`); prompts `StrictPrompt` / `PaperPrompt` (`generation/prompt_strategies.py`) | Each ablation flag selects a strategy per request |
| **Registry** | Plain dicts keyed by the config `Literal`s in `container.py`, checked by `check_registry` | Config value → implementation, no `if/elif` chains; a typo fails at startup |
| **Decorator** | `CachedEmbedder`, `CachedReranker`, `CachedChatModel` (`clients/cached.py`) over `DiskCache` (`clients/cache.py`) | Caching is orthogonal to HTTP and works for any provider; reruns cost nothing |
| **Repository** | `CorpusRepository` (`ingestion/repository.py`: `save_sections`, `load_chunks` …), `ChunkStore` (`indexing/chunk_store.py`: `get`, `many`, `parent_of`, `all`) | Persistence and lookup behind intention-revealing methods |
| **Facade** | `RAGPipeline` (`pipeline.py`: `retrieve`, `answer`) | The CLI, the API and the evaluation share one entry point |
| **Template method (as a function)** | `run_experiment` (`backend/evaluation/runner.py`), used by `run_retrieval.py` and `run_generation.py` | One resumable configs × items loop; each script injects only its per-item `task` |
| **Adapter (frontend)** | `AskApi` interface with `HttpAskApi` and `MockAskApi` (`frontend/src/api/`), chosen in `api/index.ts` | The UI runs on the live backend or on offline fixtures (`VITE_MOCK=1`) |

### Strategy + Registry: the composition root

`container.py::build_pipeline`:
```python
chat = build_chat_model(s, "generator")  # also drives the LLM router and the decomposer
routers: dict[RouterName, Router] = {
    "keyword": KeywordRouter(),
    "llm": LLMRouter(chat),
    "none": NoRouter(),
}
prompts: dict[PromptName, PromptStrategy] = {"strict": StrictPrompt(), "paper": PaperPrompt()}
check_registry("search", sources, SearchMode)
check_registry("router", routers, RouterName)
check_registry("prompt", prompts, PromptName)
```
and the search-mode registry (`container.py::_sources`), where "hybrid" is simply both sources:
```python
return {"hybrid": (dense, lexical), "dense": (dense,), "bm25": (lexical,)}
```

### Decorator: caching any port

`clients/cached.py`:
```python
class CachedChatModel:
    """ChatModel decorator caching each reply by (model_id, messages)."""

    def complete(self, messages: Sequence[Message]) -> str:
        key = DiskCache.make_key(self.model_id, list(messages))
        reply = self._cache.get(key)
        if reply is None:
            reply = self._inner.complete(messages)
            self._cache.set(key, reply)
        return reply
```
Effect we rely on for the demo: the five demo questions answer with invalid API keys, entirely
from `data/cache/` (checked on 6 Dec).

### Template method: the shared evaluation loop

`backend/evaluation/runner.py`:
```python
def run_experiment(configs, items, task, out_dir, *, record_type, force=False):
    """Resumable loop over configs × items; appends records to out_dir/<config>.jsonl.

    (config, item id) pairs already in the file are skipped; `force` deletes the file first.
    """
```
`run_retrieval.py` calls it with a `retrieval_task(pipeline)`, `run_generation.py` with an
answer task; the resume logic, the file format and the config selection are written once.

### Adapter (frontend)

`frontend/src/api/index.ts`:
```ts
// The single composition point: components and hooks receive `api`, never an implementation.
export const isMock = import.meta.env.VITE_MOCK === "1";
export const api: AskApi = isMock ? new MockAskApi() : new HttpAskApi();
```

---

## 3. "Adding a new router takes one class and one registry line"

Example: a hypothetical `EmbeddingRouter` that picks the spec by similarity to two spec
descriptions.

1. **One class** in `retrieval/routers.py`, satisfying the existing `Router` protocol:
   ```python
   class Router(Protocol):
       def route(self, question: str) -> list[Spec] | None: ...
   ```
2. **One registry line** in `container.py`: `"embedding": EmbeddingRouter(build_embedder(s)),`
3. **One `Literal` value** in `schemas.py`: `RouterName = Literal["keyword", "llm", "none", "embedding"]`.

Nothing else changes: not `Retriever`, not `Generator`, not the API. `check_registry` refuses
to start if step 2 and step 3 disagree. The API's `GET /api/config` lists the allowed values,
and the UI builds its settings panel from that endpoint, so the new router appears in the
demo's ⚙ panel without frontend changes. The evaluation picks it up as one more named
`PipelineConfig` in `backend/evaluation/configs.py`.

That is exactly how the LLM router became the default on 6 Dec: a change of the default value
of `PipelineConfig.router`, measured first in T12 (`full+llm_router` row), no core change.

---

## 4. The core is tested with fakes, no network

- `backend/tests/fakes.py` implements every port in memory: `FakeEmbedder`, `FakeReranker`,
  `FakeChatModel`, `FakeVectorIndex`, `FakeLexicalIndex`, `FakeSource`, plus `make_chunk`.
- The pipeline, the retriever, the generator, the API (FastAPI `TestClient` with a fake
  pipeline) and the evaluation runners are tested against those fakes.
- Each port has a **contract test** run against every implementation (fake, cached fake, real
  adapter on a mock HTTP transport, cached real adapter).
- Pure functions (`rrf`, `round_robin`, `tokenize`, `parse_citations`, `invalid_citations`, the
  parser, the chunker, the metrics) are unit-tested directly.
- **489 tests**, no network (`uv run pytest`); `ruff check` and `ruff format --check` clean
  (README §9). Frontend: `bun run build` (type-check) and `bun run lint` (oxlint).

**Speaker notes (≈30 s):** "Every test runs offline in seconds. A fake chat model returns a
canned reply, a fake index returns fixed rankings, and the same contract tests run on the fakes
and on the real adapters, so we know they are interchangeable."

---

## 5. Over-engineering guardrails (where we deliberately did *not* abstract)

From ARCHITECTURE §3.3; worth one line on the slide, because it shows judgement:

- **Interfaces only at real variation points or external boundaries.** Pure algorithms stay
  plain functions: `rrf`, `round_robin`, `cap_per_group`, `tokenize`, `parse_citations`,
  `is_refusal`, the metrics, `section_matches`, the parser, the chunker.
- **No port for ingestion:** download, convert, parse and chunk have one implementation each.
- **No abstract base classes with a single implementation;** no inheritance chains, only
  `Protocol` conformance; composition over inheritance.
- **No plugin system or dynamic imports:** registries are plain dicts in `container.py`.
- **No frameworks in the runtime path:** no LangChain (it only appears inside the RAGAS judge),
  no agent framework, no FAISS, no local torch.
- **Small units:** functions ≤ ~30 lines, classes ≤ ~150 lines (the largest core file,
  `retrieval/routers.py`, is 156 lines including the keyword rules as data); immutable
  contracts (pydantic models, frozen dataclasses).
- **Not built (YAGNI):** a section-level dedup/MMR stage was considered in T07 and not
  implemented; `max_per_section` was added as a flag instead and stays off by default.

**Suggested visual:** left half, the registry snippet (`{"keyword": …, "llm": …, "none": …}`)
with an arrow to the UI chip "Routing · llm / keyword / none" and to the results row
`no_routing`; right half, three icons: "489 offline tests", "1 composition root",
"no `if/elif` on a strategy name in the core". (Be precise if asked: the only config branches
left in the core are the two on/off switches `cfg.rerank` and `cfg.expand_parents`; every
multi-valued choice is a registry lookup.)
