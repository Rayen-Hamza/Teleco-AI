# 3GPP 5G RAG Chatbot

A retrieval-augmented chatbot that answers English questions on 5G architecture, procedures,
NAS messages and mechanisms, using only **3GPP TS 23.501 V18.12.0** and **TS 24.501 V18.14.0**
(Release 18). Every answer cites the spec and section it comes from (`[TS 24.501 §5.5.1.2.4]`).
When the documents do not hold the answer, the bot replies with exactly
*I could not find this information in the documents.*

INSAT RT5 mini-project, *Futurs réseaux mobiles*, 2026/2027.

**Headline results** (default pipeline; details in [results/REPORT.md](results/REPORT.md)):

| | |
|---|---|
| Retrieval recall@5 / MRR@10 (27 in-corpus questions) | **0.802 / 0.677** |
| Invalid citations (210 answers, 7 configs, 379 citations) | **0** |
| Exact refusal on out-of-corpus questions | **3/3** |
| RAGAS faithfulness / factual correctness F1 / context recall | **0.938 / 0.506 / 0.600** |

## Contents

1. [Corpus](#1-corpus)
2. [Architecture](#2-architecture)
3. [Design choices](#3-design-choices)
4. [Prerequisites](#4-prerequisites)
5. [Install and run](#5-install-and-run)
6. [Demo app](#6-demo-app)
7. [Evaluation](#7-evaluation)
8. [Results](#8-results)
9. [Tests and code quality](#9-tests-and-code-quality)
10. [Limitations and perspectives](#10-limitations-and-perspectives)
11. [Project structure](#11-project-structure)
12. [References](#12-references)

## 1. Corpus

| Spec | Title | Stage | Version | Release | Date | 3GPP file |
|---|---|---|---|---|---|---|
| TS 23.501 | System architecture for the 5G System (5GS) | 2 | **18.12.0** | Rel-18 | 2025-12 | [`23501-ic0.zip`](https://www.3gpp.org/ftp/Specs/archive/23_series/23.501/23501-ic0.zip) |
| TS 24.501 | Non-Access-Stratum (NAS) protocol for 5G System (5GS) | 3 | **18.14.0** | Rel-18 | 2026-09 | [`24501-ie0.zip`](https://www.3gpp.org/ftp/Specs/archive/24_series/24.501/24501-ie0.zip) |

- **Source:** the official 3GPP FTP archive (downloaded 2026-12-05). In the file code, `i` = 18
  (major version) and the second letter is the minor version (`c` = 12, `e` = 14). The cover
  page of each converted document is checked for `V18.12.0` / `V18.14.0` and `Release 18`.
- **Why these two:** TS 23.501 (Stage 2) explains *what* the 5G system does and *why*: network
  functions, reference points, mobility, sessions, QoS, slicing. TS 24.501 (Stage 3) specifies
  *exactly how* the UE and the network signal it over NAS: 5GMM/5GSM messages, IEs, timers,
  cause codes. Together they support cross-spec questions such as "registration: concept in
  23.501 §5.3.2, NAS procedure in 24.501 §5.5.1.2".
- **Processing:** docx → markdown with pandoc 3.9 (bundled by `pypandoc-binary`), then a
  heading-based parser and a structural chunker. Result: **2,449 sections** (1,079 + 1,370) and
  **7,595 chunks** (2,849 + 4,746) of at most 200 words. Every chunk carries its spec, version,
  release, section number, title and breadcrumb path. The foreword, the table of contents, the
  change-history annex and images are left out (figure captions are kept).

## 2. Architecture

### 2.1 Pipeline

```mermaid
flowchart LR
    subgraph offline["Offline (CLI)"]
        D["download<br/>3GPP zips → docx → markdown"] --> B["build-corpus<br/>parse sections → chunks"]
        B --> I["index<br/>bge-m3 embeddings → ChromaDB"]
    end
    subgraph online["Online (RAGPipeline.answer)"]
        Q([question]) --> RW["rewrite<br/>identity · LLM decomposer"]
        RW --> RT["route<br/>LLM · keyword · none"]
        RT --> S1["dense search<br/>ChromaDB, spec filter"]
        RT --> S2["BM25 search<br/>3GPP-aware tokens"]
        S1 --> F["RRF fusion<br/>k = 60, 30 candidates"]
        S2 --> F
        F --> RR["rerank<br/>bge-reranker-base"]
        RR --> BAL["balance specs<br/>top 6 passages"]
        BAL --> G["generate<br/>Gemini, strict prompt"]
        G --> C["check citations<br/>refusal detection"]
        C --> A([answer + citations + sources])
    end
    I -.-> S1
```

1. **Rewrite** (optional): the question as is, or split into sub-queries by the LLM.
2. **Route:** pick the spec(s) the question needs. The default LLM router asks Gemini once per
   question (cached) and falls back to the keyword router on an unusable reply. Routing turns
   into a ChromaDB/BM25 metadata filter.
3. **Search:** dense (bge-m3 via Cloudflare Workers AI, ChromaDB cosine) and BM25 (with a
   tokenizer that keeps `cause #9`, `T3510`, `5.5.1.2` intact), per sub-query and per spec.
4. **Fuse** the rankings with Reciprocal Rank Fusion (k = 60) into 30 candidates.
5. **Rerank** with the `bge-reranker-base` cross-encoder.
6. **Balance:** when two specs are routed, interleave them so neither fills the top k alone;
   keep the top 6.
7. **Generate:** Gemini at temperature 0 reads the 6 passages, each labelled
   `[TS 24.501 §5.5.1.2.4]`, and must cite those labels or answer with the exact refusal.
8. **Check:** parse the citations, flag any label that was not among the passages, detect the
   refusal. The API returns the answer, citations, route and passages (the sources).

### 2.2 Ports and adapters

The core (retrieval, generation, pipeline) depends only on small interfaces (**ports**, Python
`Protocol`s). The concrete technologies are **adapters** that implement them, and only one module,
the composition root `container.py`, creates and wires them.

```mermaid
flowchart TB
    subgraph drivers["Driving side"]
        CLI["cli.py (typer)"]
        API["api/ (FastAPI)"]
        EVAL["evaluation/"]
    end
    subgraph core["Core: retrieval/ · generation/ · pipeline.py"]
        P["RAGPipeline (facade)"] --> RET["Retriever"]
        P --> GEN["Generator"]
    end
    subgraph ports["ports.py"]
        E["Embedder"]
        R["Reranker"]
        CM["ChatModel"]
        VI["VectorIndex"]
        LI["LexicalIndex"]
    end
    subgraph adapters["Adapters: clients/ · indexing/"]
        CF["CloudflareEmbedder<br/>CloudflareReranker"]
        OA["OpenAIChatModel<br/>(Gemini, Groq)"]
        CH["ChromaIndex"]
        BM["BM25Index"]
        CA["Cached* decorators<br/>+ DiskCache"]
    end
    CLI & API & EVAL --> P
    RET --> E & R & CM & VI & LI
    GEN --> CM
    CF -.implements.-> E & R
    OA -.implements.-> CM
    CH -.implements.-> VI
    BM -.implements.-> LI
    CA -.wraps.-> CF & OA
    ROOT["container.py<br/>composition root"] -.builds.-> P & CF & OA & CH & BM & CA
```

Dependency rule: `retrieval/`, `generation/` and `pipeline.py` import only `ports`, `schemas` and
`prompts`, never `clients/` or `indexing/`. Network I/O happens only in `clients/` (plus the
one-off zip download), always behind a cached decorator and a retry helper.

### 2.3 Design principles, with the code that applies them

| Principle / pattern | Where | What it buys |
|---|---|---|
| **Single responsibility** | `CloudflareEmbedder` only speaks HTTP; `CachedEmbedder` only caches; `Retriever` only orders the stages; `Generator` only builds the prompt and post-processes; `api/routes.py` only translates HTTP | Each class has one reason to change |
| **Open/closed + Strategy + Registry** | `KeywordRouter` / `LLMRouter` / `NoRouter` (`retrieval/routers.py`), `IdentityRewriter` / `LLMDecomposer` (`retrieval/rewriters.py`), `DenseSource` / `LexicalSource` (`retrieval/sources.py`), `StrictPrompt` / `PaperPrompt` (`generation/prompt_strategies.py`), chosen by key from dicts built in `container.py` | Every ablation flag of `PipelineConfig` (`search`, `rerank`, `router`, `decompose`, `prompt`, …) selects a strategy at run time per request, with no `if/elif` in the core; a new router is one class and one registry line |
| **Liskov + contract tests** | `tests/test_ports_contract.py`, `tests/test_index_contract.py` run one test suite against every implementation of a port | Fakes, cached decorators and real adapters are interchangeable |
| **Interface segregation** | `ports.py`: `Embedder.embed`, `Reranker.score`, `ChatModel.complete`, `VectorIndex.search/upsert/ids/delete`, `LexicalIndex.search` | No "god client" |
| **Dependency inversion + Composition root** | `container.py` (`build_pipeline`, `build_embedder`, …); constructor injection everywhere | The core is tested with `tests/fakes.py` (`FakeEmbedder`, `FakeChatModel`, …), no network |
| **Decorator** | `CachedEmbedder`, `CachedReranker`, `CachedChatModel` (`clients/cached.py`) over `DiskCache` | Every remote call is cached on disk: reruns and evaluations cost nothing |
| **Repository** | `CorpusRepository` (`ingestion/repository.py`), `ChunkStore` (`indexing/chunk_store.py`) | Persistence and lookup behind intention-revealing methods |
| **Facade** | `RAGPipeline` (`pipeline.py`: `retrieve`, `answer`) | The CLI, the API and the evaluation share one entry point |
| **Template method (as a function)** | `run_experiment` (`evaluation/runner.py`) | The retrieval and generation evaluations share one resumable configs × items loop |
| **Adapter (frontend)** | `AskApi` with `HttpAskApi` / `MockAskApi` (`frontend/src/api/`) | The UI runs against the live backend or offline fixtures |

Pure algorithms stay plain functions (`rrf`, `parse_citations`, the parser, the chunker, the
metrics): interfaces exist only at real variation points and external boundaries.

## 3. Design choices

| Concern | Choice | Reason |
|---|---|---|
| Corpus source | Official 3GPP FTP zips `23501-ic0`, `24501-ie0` | The exact versions the brief requires (public preprocessed corpora only have V18.3.0 / V18.4.0) |
| docx → markdown | pandoc via `pypandoc-binary` | Bundles pandoc (nothing to install system-wide); ATX headings give the section numbers that citations need |
| Chunking | One chunk per section; sections over 200 words split on paragraph boundaries with one paragraph of overlap; split tables repeat their caption and header rows | A section stays the citation unit; at ~1.6 bge-m3 tokens per word, 200 words keep 99.7 % of chunks within the reranker's 512-token window |
| Embeddings | `@cf/baai/bge-m3` on Cloudflare Workers AI | No local GPU. bge-m3 is the cheapest Cloudflare embedding model per token (1,075 neurons per million tokens, vs 1,841 for `bge-small-en-v1.5` and 6,058 for `bge-base-en-v1.5`), so the ~2M-token corpus fits the free tier with quota left for queries and reranking. **Deviation from the brief:** §3.3 asks for an English embedding model; bge-m3 is multilingual. It is strong on English retrieval and is the embedding paper the brief cites (Chen et al., 2024), so we kept it deliberately |
| Vector DB | ChromaDB `PersistentClient`, cosine, our own vectors | A real persistent vector DB; its `where={"spec": …}` metadata filter implements routing |
| Lexical search | `rank_bm25` (BM25Okapi) with a 3GPP-aware tokenizer, rebuilt from `chunks.jsonl` at startup | Exact matching for `cause #9`, `T3510`, `5.5.1.2`; ~7.6k chunks build in under 2 s, so nothing to persist |
| Fusion | Reciprocal Rank Fusion, k = 60 | Needs no score normalisation between BM25 and cosine; robust and one line |
| Reranker | `@cf/baai/bge-reranker-base` (Cloudflare) | Cross-encoder from the same provider, a few neurons per query |
| Routing | **LLM router** (default), keyword rules (fallback and ablation), none | Measured in T12: the LLM router gets 23/27 routes exact vs 13/27 for the keyword rules and lifts recall@5 from 0.753 to 0.802, for one cached Gemini call per question |
| Generator | Gemini Flash-Lite (`gemini-3.5-flash-lite`) through Google's OpenAI-compatible endpoint, temperature 0 | Free tier, good enough for grounded QA; deterministic; every call disk-cached |
| Prompt | Strict prompt: answer only from the passages, cite their labels, otherwise the exact refusal sentence | The brief's refusal sentence is checked verbatim; the alternative paper prompt never produced it (0/3) |
| Judge | RAGAS with `gemini-3.1-flash-lite`; Groq `openai/gpt-oss-120b` as a cross-check | Free tiers; a non-Gemini judge checks the Gemini judge's bias on the same answers |
| API / UI | FastAPI (app factory, lifespan-built pipeline, `Depends` injection); React + Vite + TypeScript, plain CSS | Typed, auto-docs at `/docs`; the requested stack without a UI kit |
| Tooling | `uv`, Python 3.11, `ruff`, `pytest`, `typer` | Reproducible installs, one command per step |

Deliberately **not** used: local torch / sentence-transformers, FAISS, LangChain in the runtime
path (it only appears inside the RAGAS judge), any agent framework.

## 4. Prerequisites

- **Python 3.11** and **[uv](https://docs.astral.sh/uv/)** (installs the right Python if needed).
- **Node 22+** with **bun** or **npm**, for the frontend.
- **API keys**, all on free tiers:

  | Service | Used for | Where to get it | `.env` variables |
  |---|---|---|---|
  | Cloudflare Workers AI | embeddings (bge-m3), reranker | [dash.cloudflare.com](https://dash.cloudflare.com/) → AI → Workers AI (account id + API token with Workers AI permission) | `CF_ACCOUNT_ID`, `CF_API_TOKEN` |
  | Google AI Studio (Gemini) | generator, LLM router, decomposer, RAGAS judge | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | `LLM_API_KEY` (and `LLM_MODEL`, check the id in AI Studio) |
  | Groq | cross-check judge (evaluation only) | [console.groq.com/keys](https://console.groq.com/keys) | `JUDGE_API_KEY` |

Copy the template at the repository root and fill in the keys (`.env` is gitignored):

```powershell
Copy-Item .env.example .env
```

## 5. Install and run

All backend commands run from `backend/`. Every remote call is cached under `data/cache/`, so a
second run of any step makes no API call. `data/` is gitignored and created on the fly.

```powershell
cd backend
uv sync --group eval
```

| Step | Command | What it does / expected output |
|---|---|---|
| 1. Download | `uv run spec-rag download` | Fetches both zips from the 3GPP FTP, extracts the docx, converts to `data/md/<code>.md`, checks the version on the cover page. Prints one line per spec with the zip sha256. Skips files already present (`--force` to redo) |
| 2. Build the corpus | `uv run spec-rag build-corpus` | Parses and chunks into `data/processed/sections.jsonl` and `chunks.jsonl`: `TS 23.501 V18.12.0: 1079 sections -> 2849 chunks …`, `TS 24.501 V18.14.0: 1370 sections -> 4746 chunks …` |
| 3. Index | `uv run spec-rag index` | Embeds the missing chunks with bge-m3 (Cloudflare) and upserts them into ChromaDB (`data/index/`). The first run sends the whole corpus to Cloudflare; reruns embed nothing |
| 4. Ask | `uv run spec-rag ask "What does cause #9 mean in 5GMM?"` | Prints the route, the 6 ranked passages, the answer with citations, and the elapsed time |
| 5. Serve | `uv run spec-rag serve` | FastAPI on <http://127.0.0.1:8000>, interactive docs at <http://127.0.0.1:8000/docs> (`/api/health`, `/api/config`, `/api/ask`) |

`ask` takes the same switches as the evaluation configs, for instance
`--search dense`, `--no-rerank`, `--router keyword`, `--decompose`, `--prompt paper`,
`--retrieve-only` and `--json`. On a Windows console that is not UTF-8, the `§` of the citations
prints as `�`; run `$env:PYTHONIOENCODING = "utf-8"` first to fix it.

## 6. Demo app

Start the backend, then the frontend in a second terminal:

```powershell
cd backend
uv run spec-rag serve
```

```powershell
cd frontend
bun install
bun run dev
```

(or `npm install` and `npm run dev`). Open <http://localhost:5173>; Vite proxies `/api` to the
API on `127.0.0.1:8000`. Set `VITE_MOCK=1` in `frontend/.env` to run the UI on offline fixtures
without the backend (one cited answer, one refusal, one invalid citation).

![Demo app: the cause #9 answer with its cited source highlighted](assets/ui.png)

**What you see.** The UI follows getdesign.md's DeepSeek design ([frontend/DESIGN.md](frontend/DESIGN.md)):
a frosted glass composer on a pale sky, thin Montserrat headlines, DM Sans text, cobalt only on the
send button and active chips.
- **Answer:** every citation (`[TS 24.501 §A.1]`) becomes a chip; clicking it scrolls to its source
  card and highlights it. A citation that is not among the retrieved passages is shown in red. A
  meta line gives the route, the config, the latency and the sub-queries.
- **Refusal:** the exact sentence "I could not find this information in the documents." in a calm,
  dashed card (try the out-of-corpus RRC example).
- **Sources:** one card per retrieved passage, in the pipeline's final order: rank, spec badge,
  version / Rel-18, a `cited` badge, score and stage, `§section` and title, breadcrumb, text.

**Toggles** (applied to the next question, so ablations can be shown live):

| Chip | Field | Effect |
|---|---|---|
| Rerank | `rerank` | cross-encoder reranking on/off (stage `rerank` vs `fused`) |
| Routing · llm / keyword / none | `router` | which spec(s) are searched; `none` is unfiltered |
| Hybrid / Dense only / BM25 only | `search` | fused dense + BM25, or one retriever |
| Decompose | `decompose` | LLM sub-queries, listed in the meta line |
| ⚙ settings | other fields | parents, prompt (strict/paper), k, candidates, max per section; built from `GET /api/config` |

Frontend structure and details: [frontend/README.md](frontend/README.md).

## 7. Evaluation

**Test set** (`backend/evaluation/testset.jsonl`, 30 English questions, validated by
`uv run python -m evaluation.testset`):

| Type | Count | Example |
|---|---|---|
| Simple, TS 23.501 | 10 | What are the main responsibilities of the AMF in the 5G core network? |
| Simple, TS 24.501 | 10 | What does cause #9 mean in 5GMM? |
| Cross-spec | 7 | Describe the registration procedure and the NAS messages exchanged between the UE and the AMF. |
| Out of corpus | 3 | Which energy-harvesting device types are defined for ambient IoT in 3GPP Release 19? |

Each in-corpus item has gold sections and a reference answer.

**Metrics.**

- **Retrieval** (no LLM): recall@{1, 3, 5, 10} and MRR@10 at section level. A retrieved section
  matches a gold one if it is the same section or a descendant of it in the same spec. Routing
  accuracy = share of exact routes.
- **Citations and refusals** (deterministic): citation validity (cited ⊆ passages given),
  citation accuracy (a gold section validly cited), cross coverage (share of a cross item's gold
  sections cited), exact refusal on out-of-corpus questions, false refusals.
- **Answer quality** (LLM judge, RAGAS): faithfulness (answer claims supported by the passages),
  factual correctness F1 (against the reference answer), context recall.
- **Comparisons:** with and without hybrid search, the reranker and routing (the brief's three),
  plus extra configs: LLM router, query decomposition, parent expansion, one chunk per section,
  paper prompt.

**Rerun** (from `backend/`; every script resumes where it stopped and every call is cached):

```powershell
uv run --group eval python -m evaluation.run_retrieval    # → results/retrieval.md, .csv
uv run --group eval python -m evaluation.run_generation   # → results/generation.md, .csv
uv run --group eval python -m evaluation.judges.ragas_judge --judge gemini-3.1-flash-lite --fill-missing --max-requests 480
uv run --group eval python -m evaluation.judges.compare   # → results/judge_comparison.md, ragas.csv
uv run --group eval python -m evaluation.report           # → results/REPORT.md
```

`--only a,b` reruns selected configs, `--skip-extra` runs only the required ones.

## 8. Results

Full tables and analysis: **[results/REPORT.md](results/REPORT.md)** (generated from the result
files by `evaluation/report.py`). Per-step detail: [retrieval](results/retrieval.md),
[generation](results/generation.md), [judges](results/judge_comparison.md).

**Retrieval** (27 in-corpus items, k = 10; `full` here uses the keyword router, `full+llm_router`
is the default pipeline):

| config | R@1 | R@3 | R@5 | R@10 | MRR | R@5 cross | exact routes |
|---|---|---|---|---|---|---|---|
| bm25 | 0.352 | 0.463 | 0.593 | 0.611 | 0.487 | 0.214 | – |
| dense | 0.315 | 0.568 | 0.735 | 0.765 | 0.549 | 0.333 | – |
| dense+rerank+route (no hybrid) | 0.457 | 0.623 | 0.753 | 0.753 | 0.642 | 0.548 | 13/27 |
| hybrid+route (no rerank) | 0.333 | 0.568 | 0.698 | 0.753 | 0.569 | 0.476 | 13/27 |
| hybrid+rerank (no routing) | 0.457 | 0.660 | 0.735 | 0.778 | 0.677 | 0.333 | – |
| full (keyword router) | 0.457 | 0.642 | 0.753 | 0.790 | 0.639 | 0.548 | 13/27 |
| **full+llm_router (default)** | **0.494** | **0.679** | **0.802** | 0.815 | **0.677** | **0.595** | **23/27** |

**Citations and refusals** (all 30 items, 6 passages):

| config | citation validity | citation accuracy | cross coverage | ooc exact refusal | false refusals |
|---|---|---|---|---|---|
| **full** | 1.000 | 0.778 | 0.476 | 3/3 | 2/27 |
| no_hybrid | 1.000 | 0.778 | 0.548 | 3/3 | 2/27 |
| no_rerank | 1.000 | 0.815 | 0.476 | 3/3 | 1/27 |
| no_routing | 1.000 | 0.778 | 0.333 | 3/3 | 2/27 |
| paper_prompt (extra) | 1.000 | 0.815 | 0.476 | 0/3 | 0/27 |

**RAGAS**, single judge `gemini-3.1-flash-lite`, 27/27 in-corpus items per config:

| config | faithfulness | factual correctness F1 | context recall |
|---|---|---|---|
| **full** | 0.938 | 0.506 | 0.600 |
| no_hybrid | 0.956 | 0.519 | 0.582 |
| no_rerank | 0.948 | 0.529 | 0.596 |

Routing is not in this table: the judges' free quotas ran out before one model could score
`no_routing`, so routing is assessed with the judge-free metrics above (REPORT.md lists the
mixed-judge rows separately, in an appendix).

**Findings.**

1. **No invalid citation:** 0 among 379 citations in 210 answers (7 configs × 30 items).
2. **Exact refusal:** the strict prompt refuses all 3 out-of-corpus questions with the exact
   sentence; the paper prompt refuses them in its own words (0/3).
3. **Faithful answers:** RAGAS faithfulness 0.938–0.956; on `full`, 0.973 over the 25 answered
   items.
4. **The LLM router is the best single change:** recall@5 0.753 → 0.802, exact routes 13/27 →
   23/27. It is the default.
5. **Routing helps cross-spec questions:** +0.214 cross recall@5 (keyword routing, T12) and
   +0.143 cross citation coverage (LLM routing, T13), at equal citation accuracy.
6. **Negative findings:** hybrid search adds +0.000 recall@5 once the reranker is on; the
   reranker helps retrieval (+0.056 recall@5) but barely changes the answers (RAGAS moves by at
   most 0.022); cross-spec questions are the weak spot (recall@5 0.595 vs 0.875 for simple ones);
   the two in-corpus false refusals (S23-06, a 5QI table row; S24-10, a message-content table)
   come from tables that retrieval misses.

## 9. Tests and code quality

```powershell
cd backend
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

489 tests, no network: pure functions are unit-tested, each port has a contract test run against
every implementation, and the pipeline, API and evaluation runners are tested with fakes
(`tests/fakes.py`). The API is tested through FastAPI's `TestClient` with a fake pipeline.

Frontend: `cd frontend; bun run build; bun run lint` (or the `npm run` equivalents).

## 10. Limitations and perspectives

**Limitations**

- **Small test set:** 27 in-corpus questions (7 cross-spec, 3 out-of-corpus); one item moves
  citation accuracy by 0.037, so most config differences are one or two items.
- **LLM judge:** one Gemini judge, from the same family as the Gemini generator; the non-Gemini
  cross-check (Groq `gpt-oss-120b`) covers 17 simple items. The judged ablations of routing,
  `cap1`, decomposition and the paper prompt are incomplete or mixed-judge (free-tier quotas).
- **Tables:** pandoc flattens tables and long tables are split across chunks, so questions on a
  table row (5QI values, message contents) fail; both false refusals come from this.
- **No TS 23.502:** end-to-end call flows are outside the corpus, which limits cross-spec
  procedure questions (the brief's registration example finds neither gold section in the top 5).
- **Gold labels and keyword rules written by the authors:** the test set, gold sections and the
  keyword router's signals are hand-made; the keyword router over-routes 12 of 20 single-spec
  questions to both specs.
- **Embedding model:** bge-m3 is multilingual rather than English-only (deviation explained in
  [Design choices](#3-design-choices)).
- **Cloud dependence:** every model runs on a free-tier API; results replay from the local cache,
  but a fresh run depends on the day's quotas.

**Perspectives**

- Add TS 23.502 (procedures) and TS 33.501 (security), and measure the gain on cross-spec questions.
- Table-aware ingestion: one chunk per table row, with the table caption and header.
- A refusal gate on the reranker score, and a reranker fine-tuned on 3GPP text.
- Multi-release (Rel-17 vs Rel-18) and French questions (bge-m3 is already multilingual).
- A larger test set and a second full judge to tighten the comparisons.

## 11. Project structure

```
├─ README.md · .env.example
├─ backend/
│  ├─ pyproject.toml · uv.lock          package spec_rag, CLI `spec-rag`
│  ├─ src/spec_rag/
│  │  ├─ settings.py · schemas.py · ports.py · prompts.py · container.py · cli.py · pipeline.py
│  │  ├─ clients/       Cloudflare, OpenAI-compatible chat (Gemini/Groq), cache decorators, retry
│  │  ├─ ingestion/     download, convert (pandoc), parser, chunker, repository
│  │  ├─ indexing/      ChromaIndex, BM25Index, ChunkStore, IndexBuilder
│  │  ├─ retrieval/     routers, rewriters, sources, fusion (RRF), expander, Retriever
│  │  ├─ generation/    prompt strategies, context, citations, Generator
│  │  └─ api/           FastAPI app, routes, DTOs
│  ├─ evaluation/       testset, configs, metrics, runner, run_retrieval, run_generation,
│  │                    judges/ (RAGAS), report
│  └─ tests/            pytest, fakes for every port
├─ frontend/            React + Vite + TypeScript demo app
├─ results/             REPORT.md, per-step reports, CSVs, per-item records and judge scores
├─ slides/              presentation material
└─ data/                (gitignored) raw zips, markdown, processed corpus, index, cache
```

## 12. References

- 3GPP TS 23.501 V18.12.0 (Release 18), *System architecture for the 5G System (5GS)*.
  <https://www.3gpp.org/ftp/Specs/archive/23_series/23.501/>
- 3GPP TS 24.501 V18.14.0 (Release 18), *Non-Access-Stratum (NAS) protocol for 5G System (5GS);
  Stage 3*. <https://www.3gpp.org/ftp/Specs/archive/24_series/24.501/>
- Lewis, P. et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*,
  NeurIPS 2020. arXiv:2005.11401
- Robertson, S. and Zaragoza, H. (2009), *The Probabilistic Relevance Framework: BM25 and
  Beyond*, Foundations and Trends in Information Retrieval.
- Chen, J. et al. (2024), *BGE M3-Embedding: Multi-Lingual, Multi-Functionality,
  Multi-Granularity Text Embeddings*. arXiv:2402.03216
- Es, S. et al. (2023), *RAGAS: Automated Evaluation of Retrieval Augmented Generation*.
  arXiv:2309.15217
- Cormack, G. V., Clarke, C. L. A. and Büttcher, S. (2009), *Reciprocal Rank Fusion outperforms
  Condorcet and individual rank learning methods*, SIGIR 2009.
