# 02 · Architecture (Architecture)

Source material for 2–3 slides: the pipeline (offline + online), the hexagonal view, and one
real end-to-end trace. Code paths are relative to `backend/src/spec_rag/`.

---

## 1. Offline pipeline: building the index (Pipeline hors ligne)

Three CLI commands (`uv run spec-rag …`), each idempotent and cached:

| Step | Command | What happens | Output |
|---|---|---|---|
| 1. Download | `download` | Fetch `23501-ic0.zip` and `24501-ie0.zip` from the 3GPP FTP, extract the docx, convert with pandoc 3.9 (`--wrap=none --markdown-headings=atx`), check the cover page for `V18.12.0` / `V18.14.0` / `Release 18` | `data/md/<code>.md` |
| 2. Parse | `build-corpus` | Heading-based markdown parser: one `Section` per numbered heading, with its breadcrumb path and parent; drops the foreword, table of contents, change-history annex and images (keeps figure captions) | 2,449 sections → `sections.jsonl` |
| 3. Chunk | `build-corpus` | One chunk per section; sections over 200 words split on paragraph boundaries with 1 paragraph of overlap; a split table repeats its caption and header rows in every piece | 7,689 chunks → `chunks.jsonl` |
| 4. Index | `index` | Embed each chunk's `embed_text` (label + title + breadcrumb + body) with bge-m3 on Cloudflare Workers AI; upsert into ChromaDB (cosine). BM25 is rebuilt in memory from `chunks.jsonl` at startup (under 2 s) | `data/index/chroma` |

What a chunk looks like to the embedder and to the LLM (`Chunk.embed_text`):

```
[TS 24.501 §A.1] Causes related to UE identification
Annex A (informative): Cause values for 5GS mobility management > A.1 Causes related to UE identification

Cause #3 -- Illegal UE … Cause #6 -- Illegal ME … Cause #9 -- UE identity cannot be derived by the network …
```

The label `[TS 24.501 §A.1]` is the exact string the generator must copy into its citations.

---

## 2. Online pipeline: answering a question (Pipeline en ligne)

`RAGPipeline.answer(question, cfg)` (`pipeline.py`), each stage chosen by a field of
`PipelineConfig`:

| # | Stage | Default | Config flag (ablation) | Code |
|---|---|---|---|---|
| 1 | **Rewrite** the question | identity (question as is) | `decompose` → LLM sub-queries | `retrieval/rewriters.py` |
| 2 | **Route** to spec(s) | LLM router (1 cached Gemini call; keyword fallback) | `router` = `llm` / `keyword` / `none` | `retrieval/routers.py` |
| 3 | **Search** per sub-query × routed spec | dense (bge-m3 → Chroma) **and** BM25 | `search` = `hybrid` / `dense` / `bm25` | `retrieval/sources.py` |
| 4 | **Fuse** the rankings | Reciprocal Rank Fusion, k = 60, keep 30 candidates | `candidates` | `retrieval/fusion.py` |
| 5 | (Expand parents) | off | `expand_parents` | `retrieval/expander.py` |
| 6 | **Rerank** | bge-reranker-base cross-encoder | `rerank` on/off | `retriever.py::_rerank` |
| 7 | (Cap per section) | no cap | `max_per_section` | `fusion.cap_per_group` |
| 8 | **Balance** the routed specs | round-robin between specs | (automatic when routed) | `retriever.py::_balance` |
| 9 | **Generate** | Gemini `gemini-3.5-flash-lite`, temperature 0, strict prompt, top `k` = 6 passages | `prompt` = `strict` / `paper`, `k` | `generation/generator.py` |
| 10 | **Check** | parse citations, flag any label not among the 6 passages, detect the exact refusal | – | `generation/citations.py` |

Result (`AnswerResult`): answer, refused flag, citations, invalid citations, route,
sub-queries, the 6 hits (the "sources" shown in the UI) and the config used.

### Mermaid: offline + online

```mermaid
flowchart LR
    subgraph offline["Offline (CLI)"]
        D["download<br/>3GPP zips → docx → markdown<br/>(pandoc, version check)"] --> P["parse<br/>2,449 sections"]
        P --> CH["chunk<br/>7,689 chunks ≤ 200 words<br/>table-aware"]
        CH --> I["index<br/>bge-m3 (Cloudflare) → ChromaDB"]
        CH --> BM["BM25<br/>rebuilt at startup"]
    end
    subgraph online["Online: RAGPipeline.answer"]
        Q([question]) --> RW["1 rewrite<br/>identity · LLM decomposer"]
        RW --> RT["2 route<br/>LLM · keyword · none"]
        RT --> S1["3a dense search<br/>Chroma, spec filter"]
        RT --> S2["3b BM25 search<br/>3GPP tokenizer"]
        S1 --> F["4 RRF fusion<br/>k = 60 → 30 candidates"]
        S2 --> F
        F --> RR["6 rerank<br/>bge-reranker-base"]
        RR --> BAL["8 balance specs<br/>top 6 passages"]
        BAL --> G["9 generate<br/>Gemini 3.5 Flash-Lite, T = 0<br/>strict prompt"]
        G --> C["10 check citations<br/>refusal detection"]
        C --> A([answer + citations + sources])
    end
    I -.-> S1
    BM -.-> S2
```

**Speaker notes (≈40 s):** "Offline, we download the two official zips, convert them to
markdown, cut them along the section headings and embed every chunk. Online, a question is
routed to the right spec, searched two ways, dense and keyword, fused, reranked, balanced
between the two specs, and the LLM answers from six passages only. The last step checks every
citation in code."

---

## 3. Hexagonal view: ports and adapters (Architecture hexagonale)

The core (retrieval, generation, pipeline) depends only on five small interfaces in `ports.py`
(Python `Protocol`s). Every technology is an adapter that implements one of them; only
`container.py` (the composition root) builds and wires them.

```mermaid
flowchart LR
    subgraph driving["Driving adapters (who calls the core)"]
        CLI["CLI<br/>cli.py (typer)"]
        API["FastAPI<br/>api/routes.py"]
        UI["React UI<br/>frontend/ (AskApi)"]
        EV["Evaluation<br/>evaluation/runner.py"]
    end
    subgraph hex["Core (no network, no settings)"]
        direction TB
        PIPE["RAGPipeline (facade)<br/>pipeline.py"]
        RET["Retriever<br/>routers · rewriters · sources · RRF · balance"]
        GEN["Generator<br/>prompt strategies · citation check"]
        PIPE --> RET
        PIPE --> GEN
    end
    subgraph ports["Ports (ports.py)"]
        E[["Embedder"]]
        R[["Reranker"]]
        CM[["ChatModel"]]
        VI[["VectorIndex"]]
        LI[["LexicalIndex"]]
    end
    subgraph driven["Driven adapters (what the core calls)"]
        CF["Cloudflare Workers AI<br/>CloudflareEmbedder · CloudflareReranker"]
        GM["Gemini / Groq<br/>OpenAIChatModel"]
        CHR["ChromaDB<br/>ChromaIndex"]
        BMI["rank_bm25<br/>BM25Index"]
        DC["Disk cache<br/>Cached* decorators + DiskCache"]
    end
    UI -->|HTTP /api/ask| API
    CLI --> PIPE
    API --> PIPE
    EV --> PIPE
    RET --> E & R & CM & VI & LI
    GEN --> CM
    DC -. wraps .-> CF
    DC -. wraps .-> GM
    CF -. implements .-> E & R
    GM -. implements .-> CM
    CHR -. implements .-> VI
    BMI -. implements .-> LI
    ROOT["container.py<br/>composition root"] -. builds & wires .-> PIPE & CF & GM & CHR & BMI & DC
```

**Dependency rule (checked in review and by tests):** `retrieval/`, `generation/` and
`pipeline.py` import only `ports`, `schemas`, `prompts` and `llm_json`, never `clients/` or
`indexing/`. Network I/O happens only in `clients/` (plus the one-off zip download), always
behind a cache decorator and a retry helper.

**Suggested visual:** a hexagon. Inside: Retriever, Generator, RAGPipeline. On its edge: the
five ports as plugs. Left (driving): CLI, FastAPI ← React, evaluation scripts. Right (driven):
Cloudflare, Gemini/Groq, Chroma, BM25, with the disk cache drawn as a sleeve around the two
cloud adapters. Caption: "Swap any adapter without touching the core; test the core with fakes."

---

## 4. Components ↔ modules

| Component | Module(s) | Key class / function | Ticket |
|---|---|---|---|
| Download + conversion | `ingestion/download.py`, `ingestion/convert.py` | `download_spec`, `docx_to_markdown`, `assert_version` | T01 |
| Parser | `ingestion/parser.py` | `parse_markdown` | T02 |
| Chunker | `ingestion/chunker.py` | `chunk_section`, `chunk_sections` | T03 |
| Corpus persistence | `ingestion/repository.py` | `CorpusRepository` | T02–T03 |
| Ports | `ports.py` | `Embedder`, `Reranker`, `ChatModel`, `VectorIndex`, `LexicalIndex` | T04 |
| Cloud adapters | `clients/cloudflare.py`, `clients/openai_chat.py` | `CloudflareEmbedder`, `CloudflareReranker`, `OpenAIChatModel` | T04 |
| Cache + retry | `clients/cache.py`, `clients/cached.py`, `clients/retry.py` | `DiskCache`, `CachedEmbedder`, `CachedReranker`, `CachedChatModel` | T04 |
| Local indexes | `indexing/chroma_index.py`, `indexing/bm25_index.py`, `indexing/chunk_store.py`, `indexing/builder.py` | `ChromaIndex`, `BM25Index`, `tokenize`, `ChunkStore`, `IndexBuilder` | T05 |
| Query understanding | `retrieval/routers.py`, `retrieval/rewriters.py` | `LLMRouter`, `KeywordRouter`, `NoRouter`, `IdentityRewriter`, `LLMDecomposer` | T06 |
| Retriever | `retrieval/sources.py`, `retrieval/fusion.py`, `retrieval/expander.py`, `retrieval/retriever.py` | `DenseSource`, `LexicalSource`, `rrf`, `round_robin`, `Retriever` | T07 |
| Generation | `generation/prompt_strategies.py`, `generation/context.py`, `generation/citations.py`, `generation/generator.py` | `StrictPrompt`, `PaperPrompt`, `parse_citations`, `invalid_citations`, `Generator` | T08 |
| Facade + wiring | `pipeline.py`, `container.py` | `RAGPipeline`, `build_pipeline`, `check_registry` | T08 |
| API | `api/app.py`, `api/routes.py`, `api/dto.py` | `create_app`, `/api/health`, `/api/config`, `/api/ask` | T09 |
| Demo UI | `frontend/src/` | `AskApi`, `HttpAskApi`, `MockAskApi`, `useAsk`, `SourceCard` | T10 |
| Evaluation | `backend/evaluation/` | `run_experiment`, `run_retrieval`, `run_generation`, `ragas_judge`, `report` | T11–T15 |

---

## 5. Data contracts (simplified, `schemas.py`)

```python
REFUSAL = "I could not find this information in the documents."

class Section:            # one numbered heading of a spec
    spec: "23.501" | "24.501"; version: str; release: str   # "18.14.0", "Rel-18"
    section: str          # "5.5.1.2.4" | "A.1"
    title: str            # "Initial registration initiation"
    path: list[str]       # breadcrumb, root → this heading
    parent: str | None    # "5.5.1.2"
    text: str

class Chunk(Section):     # ≤ 200 words of one section (same metadata)
    chunk_id: str         # "24.501:A.1:0"
    section_id: str       # "24.501:A.1"
    label  -> "[TS 24.501 §A.1]"              # what the LLM must cite
    embed_text -> label + title + breadcrumb + text

class PipelineConfig:     # every ablation is one field
    search = "hybrid" | "dense" | "bm25"; rerank = True; router = "llm" | "keyword" | "none"
    decompose = False; expand_parents = False; prompt = "strict" | "paper"
    k = 6; candidates = 30; max_per_section = None

class AnswerResult:
    question; answer; refused: bool
    citations: list[str]            # "24.501:A.1", in order of appearance
    invalid_citations: list[str]    # cited but not among the passages given
    route: list[Spec] | None; sub_queries: list[str]
    hits: list[Hit]                 # chunk + score + rank + stage ("rerank", "fused", …)
    config: PipelineConfig
```

(Not literal pydantic: `Chunk` does not inherit from `Section` in the code; it carries the same
fields plus the two ids. The real definitions are in `backend/src/spec_rag/schemas.py`.)

---

## 6. End-to-end trace: "What does cause #9 mean in 5GMM?" (Trace de bout en bout)

This is the brief's own example question (test item S24-01). The trace below is the real,
cached output of `uv run spec-rag ask --json "What does cause #9 mean in 5GMM?"` with the
default config. It was re-run on 6 Dec with deliberately invalid API keys and still answered,
which proves every model call came from the disk cache. Scores are from that run; they are
**not** in REPORT.md, so present them as "one live example", not as an evaluation result.

**1. Route.** The LLM router returns `["24.501"]` (the question names 5GMM, a NAS concept),
so both searches are filtered to TS 24.501.

**2. Candidates.** Dense (bge-m3) and BM25 each return 30 hits; RRF fuses them into 30
candidates. Without reranking, the fused top 6 is:

| rank | stage | RRF score | chunk | title |
|---|---|---|---|---|
| 1 | fused | 0.0307 | `24.501:9.11.3.2:0` | 5GMM cause (the IE that *carries* the cause) |
| 2 | fused | 0.0291 | `24.501:9.11.3.109:0` | Extended 5GMM cause |
| 3 | fused | 0.0290 | `24.501:A.4:0` | Causes related to invalid messages |
| 4 | fused | 0.0289 | `24.501:A.1:0` | **Causes related to UE identification** (gold) |
| 5 | fused | 0.0278 | `24.501:A.4:1` | Causes related to invalid messages |
| 6 | fused | 0.0271 | `24.501:9.11.3.2:8` | 5GMM cause |

The BM25 tokenizer keeps `#9` as one token, which is why the gold Annex A.1 is in the pool at
all: in T05, `A.1` was dense rank 11 but BM25 rank 3.

**3. Rerank (default).** The cross-encoder reads (question, passage) pairs and moves the gold
section to the top with a clear margin:

| rank | stage | rerank score | chunk | title |
|---|---|---|---|---|
| 1 | rerank | **0.9615** | `24.501:A.1:0` | Causes related to UE identification |
| 2 | rerank | 0.4899 | `24.501:5.6.1.5:21` | Service request procedure not accepted by the network |
| 3 | rerank | 0.2348 | `24.501:9.11.3.109:0` | Extended 5GMM cause |
| 4 | rerank | 0.1820 | `24.501:9.11.3.2:0` | 5GMM cause |
| 5 | rerank | 0.1797 | `24.501:4.4.4.3:6` | Integrity checking of NAS signalling messages in the AMF |
| 6 | rerank | 0.1162 | `24.501:5.3.1.3:4` | Release of the N1 NAS signalling connection |

**4. Balance.** One spec routed, so nothing to interleave; the top 6 go to the generator.

**5. Answer** (Gemini 3.5 Flash-Lite, temperature 0, strict prompt), verbatim:

> 5GMM cause #9 means "UE identity cannot be derived by the network". [TS 24.501 §A.1, TS 24.501 §4.4.4.3]
>
> This 5GMM cause is sent to the UE when the network cannot derive the UE's identity from the
> 5G-GUTI or 5G-S-TMSI due to reasons such as no matching identity or context in the network,
> or a failure to validate the UE's identity caused by an integrity check failure of the
> received message. [TS 24.501 §A.1]

**6. Check.** Citations `24.501:A.1`, `24.501:4.4.4.3`; both are among the 6 passages →
`invalid_citations = []`; not a refusal. A.1 is the gold section, so this item counts for
citation accuracy.

**Same question with Rerank off** (the demo ablation, also cached): the answer still cites only
`[TS 24.501 §A.1]`, because A.1 is in the fused top 6 at rank 4. The visible difference in the
UI is the source order and the stage badge (`fused` instead of `rerank`). This matches the
negative finding "the reranker barely changes the answers" (REPORT §5, finding 8).

**Latency** (T08 measurement): about 1.8–2.4 s for a first answer (embed + rerank + chat), about
0.1 s for a cached repeat.

**Suggested visual:** a vertical funnel: *30 dense + 30 BM25 → RRF 30 → rerank → top 6 → answer*,
with A.1 highlighted moving from fused rank 4 to rerank rank 1 (score 0.9615), and the answer
bubble with its two chips.

**Speaker notes (≈40 s):** "Here is one real question through the whole pipeline. The router
sends it to TS 24.501. BM25 catches 'cause #9' literally, dense search finds the cause IE, and
fusion puts the right annex at rank 4. The reranker lifts it to rank 1 with a score of 0.96.
The model answers in two sentences, both cited, and the code confirms both citations are
among the six passages it was given."
