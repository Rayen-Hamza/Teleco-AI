# 03 · Technical choices (Choix techniques)

One block per decision of `context/ARCHITECTURE.md` §2, plus the extra choices the deck needs.
Each block: **choice · alternatives considered · reason · evidence**. Result numbers are from
`results/REPORT.md` (section given); design-time measurements are from the ticket reports and
are marked *(design-time, ticket Txx)*.

**Suggested slide layout:** two slides, each a table of 6–8 rows with columns *Concern ·
Choice · Why (one line) · Evidence (one number)*. Keep the three "story" choices for speaker
notes: bge-m3 (deviation from the brief), the LLM router (changed by evidence), the strict
prompt (measured against the paper prompt).

**Summary table (for the slide):**

| Concern | Choice | Key evidence |
|---|---|---|
| Corpus | Official 3GPP zips `23501-ic0`, `24501-ie0` | exact V18.12.0 / V18.14.0, checked on the cover page |
| Conversion | pandoc (`pypandoc-binary`) docx → markdown | ATX headings give the section numbers |
| Parsing | heading-based parser, breadcrumb path | 2,449 sections |
| Chunking | 1 chunk per section, ≤ 200 words, table-aware | 99.7 % of chunks fit the reranker's 512 tokens |
| Embeddings | bge-m3 on Cloudflare Workers AI | cheapest per token; whole corpus on the free tier |
| Vector DB | ChromaDB persistent, cosine | metadata filter = routing |
| Lexical | BM25Okapi + 3GPP tokenizer | keeps `#9`, `T3510`, `5.5.1.2` whole |
| Fusion | RRF, k = 60 | no score normalisation |
| Reranker | bge-reranker-base | +0.056 recall@5, +0.070 MRR (REPORT §2.2) |
| Routing | LLM router (default), keyword fallback | 23/27 vs 13/27 exact routes; recall@5 0.753 → 0.802 |
| Generator | Gemini 3.5 Flash-Lite, T = 0 | free tier, ~1 s per call; 0 invalid citations |
| Prompt | strict prompt with the exact refusal | 3/3 vs 0/3 exact refusals |
| Judge | RAGAS with gemini-3.1-flash-lite; Groq gpt-oss-120b cross-check | F1 means 0.532 vs 0.532 on 17 items |
| Caching | disk cache decorator on every model call | reruns cost 0 calls; demo works offline |
| API / UI | FastAPI + React/Vite/TS, DeepSeek-style design | sources panel, citation chips, live toggles |

---

## 1. Corpus source

- **Choice:** the official 3GPP FTP archive, `23501-ic0.zip` (TS 23.501 V18.12.0) and
  `24501-ie0.zip` (TS 24.501 V18.14.0).
- **Alternatives:** the TSpec-LLM dataset on Hugging Face (`rasoul-nikbakht/TSpec-LLM`, already
  in markdown, used by our earlier Teleco-HIRAG work); copying the specs from the 3GPP portal
  by hand.
- **Reason:** TSpec-LLM only has V18.3.0 / V18.4.0; the brief requires V18.12.0 / V18.14.0
  and asks to "documenter la version retenue". The FTP zips are the normative source.
- **Evidence:** the converter asserts `V18.12.0` / `V18.14.0` and `Release 18` on each cover page
  (`ingestion/convert.py::assert_version`); covers read *3GPP TS 23.501 V18.12.0 (2025-12)* and
  *3GPP TS 24.501 V18.14.0 (2026-09)* *(design-time, T01)*.

## 2. docx → markdown

- **Choice:** pandoc 3.9 through `pypandoc-binary`, `--wrap=none --markdown-headings=atx`.
- **Alternatives:** `python-docx` (walk paragraphs and styles by hand), `docx2txt`, LibreOffice
  → PDF → text.
- **Reason:** `pypandoc-binary` bundles pandoc (nothing to install system-wide); ATX headings
  (`##### 5.5.1.2.4 Initial registration initiation`) give the section numbers citations need;
  same pandoc-markdown family as TSpec-LLM, so the Teleco-HIRAG heading regexes carried over;
  tables survive as grid tables.
- **Evidence:** 1,064 headings in TS 23.501 and 1,343 in TS 24.501 found in the markdown
  *(design-time, T01)*; 2,449 sections after parsing (REPORT §1).

## 3. Parsing

- **Choice:** our own heading-based markdown parser producing flat `Section`s with a breadcrumb
  `path` and a `parent` number.
- **Alternatives:** fixed-size splitting of the raw text (ignores structure); a generic
  markdown/LangChain splitter.
- **Reason:** the section number is the citation unit the brief asks for ("citant la
  spécification et la section"); the breadcrumb gives the embedder and the LLM the context of a
  deep clause (`Annex A > A.1 Causes related to UE identification`).
- **Evidence:** 2,449 sections (1,079 + 1,370), REPORT §1. Quirks handled: double spaces after
  `#`, pandoc attribute suffixes `{#general-32 .H6}`, up to 6 heading levels in 24.501
  *(design-time, T01–T02)*.

## 4. Chunking: structural, 200 words, table-aware

- **Choice:** one chunk per section; a section over **200 words** is split on paragraph
  boundaries with one paragraph of overlap. Since 6 Dec, a split **table repeats its caption and
  header rows** in every piece, and grid-row continuation lines inherit their leading cells.
- **Alternatives:** fixed-size token windows (TelcoAI: 512 tokens, 20 % overlap); 300-word
  chunks (our first plan); LLM-written table descriptions (TelcoAI's multi-modal approach); one
  chunk per table row.
- **Reason:**
  - *Section = citation unit:* a chunk never mixes two clauses, so a cited label is always
    exact.
  - *200, not 300 words:* measured with the bge-m3 tokenizer at about 1.6 tokens per word, **23 %
    of 300-word chunks exceeded 512 tokens**, the window of `bge-reranker-base`, which silently
    truncates and keeps only the start. At 200 words, **99.7 %** of chunks fit (20 chunks,
    0.3 %, are over) *(design-time, T03; T04 found the silent truncation)*.
  - *Table-aware:* after comparing our misses with TelcoAI's table handling, 3 of our 5 simple
    retrieval misses had a table as gold section, and 523 of 864 table chunks had lost their
    header when split *(design-time, T07 "Retrieval fixes after the TelcoAI comparison")*.
    Repeating caption + header was the cheap fix (no LLM call per table).
- **Evidence:** the table fix recovered S24-02 (timer T3510, in the timers table §10.2)
  *(design-time, T07)*. Honest limit: S23-06 (a 5QI table row) and S24-10 (a message-content
  table) are still the two false refusals of `full` (REPORT §3.2, finding 10). Chunk count
  7,689.

## 5. Embeddings: bge-m3 on Cloudflare Workers AI (deviation from the brief)

- **Choice:** `@cf/baai/bge-m3` (1,024-dim, 8k-token window) on Cloudflare Workers AI.
- **Alternatives:** English-only `bge-large-en-v1.5`, `bge-base-en-v1.5`, `bge-small-en-v1.5`
  on Cloudflare; Qwen3-Embedding; a local model on our own GPU (sentence-transformers / torch).
- **Reason:**
  - *No local GPU* usable for ~2.3 M tokens of corpus *(design-time, T03: ≈ 2.29 M bge-m3 tokens)*.
  - *Free-tier budget:* Cloudflare bills in "neurons", 10k per day free. bge-m3 is the
    **cheapest Cloudflare embedding per token: 1,075 neurons per million tokens, vs 1,841 for
    `bge-small-en-v1.5` and 6,058 for `bge-base-en-v1.5`** (README §3); `bge-large-en-v1.5`
    costs about 17× more than bge-m3 and does not fit (ARCHITECTURE §2). bge-m3 leaves the most
    daily quota for queries and reranking.
  - *Quality and the brief:* bge-m3 is strong on English retrieval and is the embedding paper
    the brief itself cites (Chen et al., 2024, arXiv:2402.03216).
  - Qwen3-Embedding and a local GPU model were **not measured**: both would have meant running
    the model ourselves (no GPU) or another provider and quota outside the Cloudflare setup.
    Say so if asked; comparing embedding models is one of the brief's bonuses, listed as a
    perspective.
- **Deviation, stated openly:** brief §3.3 says "embeddings (modèle anglais)". bge-m3 is
  multilingual. This was a deliberate decision on 5 Dec, documented in the README and REPORT §6.
  Side benefit: it is the model the brief's **multilingual bonus** names, so French questions
  are a cheap perspective.
- **Evidence:** full index of 7,689 chunks built on the free tier; a second `index` run with a
  bogus token embeds nothing and makes no call (cache) *(design-time, T05)*. Dense-only recall@5
  0.735 vs BM25-only 0.593 (REPORT §2.1).

## 6. Vector database: ChromaDB

- **Choice:** ChromaDB `PersistentClient`, cosine distance, vectors supplied by us.
- **Alternatives:** FAISS (a library, no persistence or metadata filter out of the box), Qdrant
  (a server to run), pgvector.
- **Reason:** a real persistent vector DB with no server; its metadata filter
  `where={"spec": …}` **is** our routing; we keep control of the embedding calls (and their
  cache) instead of letting the DB call a model.
- **Evidence:** 7,689 vectors in the `specs` collection; `ChromaIndex` passes the same contract
  test as the in-memory fake (`backend/tests/test_index_contract.py`).

## 7. Lexical search: BM25 with a 3GPP-aware tokenizer

- **Choice:** `rank_bm25` (BM25Okapi) over each chunk's `embed_text`, rebuilt in memory from
  `chunks.jsonl` at startup; a tokenizer that keeps `#9`, `t3510`, `n2`, `5.5.1.2` as single
  tokens (and adds the parts of `-` / `/` compounds).
- **Alternatives:** Elasticsearch (TelcoAI's choice; a server), a pickled BM25 index, a default
  whitespace tokenizer (splits `5.5.1.2` and drops `#`).
- **Reason:** exact matching on identifiers that embeddings blur (cause numbers, timers, clause
  numbers); the index builds in about 1.8 s, so nothing to persist *(design-time, T05)*.
- **Evidence:** in the cause #9 trace, the gold annex A.1 was dense rank 11 but BM25 rank 3
  *(design-time, T05)*. But: on the full pipeline BM25 adds +0.000 recall@5 once the reranker is
  on (REPORT §2.2, finding 7); it helps only without the reranker (hybrid 0.753 vs dense 0.735).

## 8. Fusion: Reciprocal Rank Fusion, k = 60

- **Choice:** RRF, `score(id) = Σ 1/(60 + rank)` over all rankings (sources × spec groups ×
  sub-queries), 30 candidates.
- **Alternatives:** a weighted sum of normalised scores (TelcoAI: 0.5 · cosine + 0.5 · BM25;
  also our earlier Teleco-HIRAG retriever).
- **Reason:** BM25 scores (raw Okapi, about 10–14) and cosine similarities (about 0.6) live on
  unrelated scales; a weighted sum needs per-query normalisation and a tuned weight. RRF uses
  ranks only, has no parameter to tune, and fuses any number of lists the same way. k = 60 is the
  value from Cormack et al. (2009).
- **Evidence:** without the reranker, hybrid (RRF) beats either source alone: recall@5 0.753 vs
  0.735 dense and 0.593 BM25; recall@10 0.827, the best of the whole grid (REPORT §2.1).

## 9. Reranker: bge-reranker-base

- **Choice:** `@cf/baai/bge-reranker-base` cross-encoder on Cloudflare, over the 30 fused
  candidates, scored against the original question.
- **Alternatives:** no reranker; an LLM reranker (one chat call per candidate, too costly on the
  free tier); a larger cross-encoder (not on Workers AI).
- **Reason:** a cross-encoder reads question and passage together, which fixes the ordering
  errors of bi-encoders; same provider and cache as the embedder; a few neurons per query.
- **Evidence:** the most useful required retrieval component: **+0.056 recall@5 and +0.070 MRR**
  overall, **+0.137 MRR on simple questions** (REPORT §2.2, finding 6). Negative side: cross MRR
  −0.119, and it barely changes the answers (citation accuracy 0.778 with vs 0.815 without,
  one item; RAGAS moves ≤ 0.022; finding 8). Known limit: it silently truncates inputs over 512
  tokens *(design-time, T04)*, which is why chunks are 200 words.

## 10. Routing: LLM router as default (changed by evidence)

- **Choice:** `LLMRouter`: one cached Gemini call per question returns `{"specs": [...]}`; on an
  unusable reply it falls back to `KeywordRouter` (regex signals). `none` is the ablation.
  The route becomes the Chroma/BM25 spec filter, and a two-spec route is balanced round-robin
  after reranking.
- **Alternatives:** keyword rules only (our first default: no API call); no routing (search
  both specs); an embedding classifier.
- **Reason:** T12 measured both routers on the same 27 in-corpus items and the LLM router won on
  every column; the user switched the default on 6 Dec. The keyword router stays as the
  fallback and as an ablation.
- **Evidence** (REPORT §2.3, finding 4):

  | router | exact routes | exact simple | exact cross | over-routed simple | recall@5 | R@5 cross |
  |---|---|---|---|---|---|---|
  | keyword | 13/27 | 8/20 | 5/7 | 12 | 0.753 | 0.548 |
  | **llm** | **23/27** | **16/20** | **7/7** | 4 | **0.802** | **0.595** |

  The keyword rules over-route: they send 12 of 20 single-spec questions to both specs, and
  balancing then hands half of the top k to the wrong spec. Cost: one cached LLM call.

## 11. Generator: Gemini 3.5 Flash-Lite (the old ids were retired)

- **Choice:** `gemini-3.5-flash-lite` through Google's OpenAI-compatible endpoint, temperature 0,
  every call disk-cached. The same model drives the LLM router and the decomposer.
- **Alternatives:** `gemini-2.5-flash` (the original plan), `gemini-3.5-flash`, a Groq-hosted
  open model, a local LLM.
- **Reason:** free tier, about 1 s per answer, good enough for grounded QA when the prompt is
  strict. The planned `gemini-2.5-flash` id returned 404 "no longer available to new users" on
  6 Dec, and Google's error message named the replacement; `gemini-3.5-flash` worked but took
  21 s for a one-word reply, too slow for about 200 evaluation answers *(design-time, T04)*.
  Temperature 0 + cache = reproducible results.
- **Evidence:** citation validity 1.000 on every config, **0 invalid citations among 379 in 210
  answers**; RAGAS faithfulness 0.938 on `full` (REPORT §1, §3, §4).

## 12. Prompt: the strict prompt (vs the TelcoAI paper prompt)

- **Choice:** a system prompt with five rules: English, every factual sentence ends with the
  exact passage label, never cite a label not in the context, **reply with exactly** *I could not
  find this information in the documents.* when the context lacks the answer, and say which part
  is missing for a partial answer.
- **Alternative:** the TelcoAI answer prompt, kept verbatim as the `paper` strategy (one user
  message, `<answer>` / `<docs>` tags, no fixed refusal sentence).
- **Reason:** the brief checks the refusal sentence verbatim and penalises wrong citations.
- **Evidence** (REPORT §3.1–3.2, finding 2):

  | prompt | ooc exact refusal | citation accuracy | false refusals | mean words | invalid citations |
  |---|---|---|---|---|---|
  | **strict** (`full`) | **3/3** | 0.778 | 2/27 | 177.040 | 0 |
  | paper (`paper_prompt`) | 0/3 | 0.815 | 0/27 | 112.367 | 0 |

  The paper prompt declines out-of-corpus questions in its own words, which fails the brief's
  rule; it is shorter and never refuses in-corpus, so it scores one more item on citation
  accuracy. The strict prompt is the default because the refusal is a hard requirement.

## 13. Judge: RAGAS with a Gemini judge, Groq as a cross-check

- **Planned (ARCHITECTURE §2):** a Groq judge (`openai/gpt-oss-120b`) from another model family,
  to avoid self-preference bias, plus RAGChecker on `full`.
- **What we did:** RAGAS 0.4.4 (faithfulness, factual correctness F1, context recall) with
  `gemini-3.1-flash-lite` at temperature 0 as the main judge, a different model from the
  `gemini-3.5-flash-lite` generator; Groq `openai/gpt-oss-120b` as a cross-check on the same
  answers. **RAGChecker was removed from scope** by the user on 6 Dec (heavy, slow, pinned
  dependencies, about 10–20 calls per question).
- **Reason for the change:** free-tier quotas. Groq allows 200K tokens per day, enough for 17
  items; gemini-3.1-flash-lite allows 500 requests per day *(design-time, T14)*, enough for three
  full configs.
- **Evidence** (REPORT §4.4): on 17 `full` items both judges give factual correctness F1 means
  0.532 vs 0.532 (Pearson 0.869) and context recall 0.694 vs 0.738 (Pearson 0.952); they
  disagree item by item on faithfulness (Pearson −0.110). No sign of the Gemini judge favouring
  the Gemini generator on correctness.
- **Scope rule for the slides:** only `full`, `no_hybrid`, `no_rerank` are single-judge
  (27/27 each). Routing is argued with judge-free metrics (see `05_results.md`).

## 14. Evaluation code

- **Choice:** our own code for retrieval, citation and refusal metrics (deterministic, no LLM);
  RAGAS only for answer quality; one shared resumable runner.
- **Alternatives:** RAGAS or RAGChecker for everything (costly, judge-dependent).
- **Reason:** the brief's metrics (recall@k, MRR, citation accuracy, refusal) are exact checks
  that need no judge; the LLM judge is spent only where judgement is needed.
- **Evidence:** 14 retrieval configs × 27 items, 7 generation configs × 30 answers, all
  reproducible from the stored records (REPORT §2–3).

## 15. Disk caching for reproducibility

- **Choice:** `CachedEmbedder`, `CachedReranker`, `CachedChatModel` decorators over a `DiskCache`
  under `data/cache/`, keyed by model id + inputs; a retry helper with backoff for 429/5xx.
- **Alternatives:** no cache (re-pay every call), an HTTP-level cache, LangChain's cache.
- **Reason:** free-tier quotas (Gemini, Groq, Cloudflare) and reproducibility: a rerun of any
  step, evaluation or demo question makes no API call.
- **Evidence:** a cached repeat answers in about 0.1 s with 0 adapter calls *(design-time, T08)*;
  on 6 Dec the five demo questions answered with deliberately invalid API keys (see
  `07_demo_script.md`). REPORT Appendix B: "a rerun costs nothing".

## 16. API: FastAPI

- **Choice:** FastAPI with an app factory, the pipeline built once in the lifespan, `Depends`
  injection; endpoints `/api/health`, `/api/config`, `/api/ask`; upstream errors mapped to 502.
- **Alternatives:** Flask, Streamlit / Gradio (UI and server in one, less control over the UI).
- **Reason:** typed request/response models shared with the pipeline's pydantic schemas;
  auto-docs at `/docs`; tested with `TestClient` and a fake pipeline.
- **Evidence:** the BM25 build (about 2.4 s) happens once per process, not per request
  *(design-time, T07–T08)*.

## 17. Demo UI: React + Vite + TypeScript, DeepSeek-styled

- **Choice:** React 19 + Vite + TypeScript, plain CSS with design tokens, following getdesign.md's
  **DeepSeek** design (`frontend/DESIGN.md`): a frosted glass composer on a pale sky, thin
  Montserrat headlines, DM Sans text, cobalt only on the send button and active chips.
- **Alternatives:** Streamlit / Gradio (fast but generic, little control over citation chips and
  source cards); a UI kit (Material, shadcn).
- **Reason:** the brief grades "Application fonctionnelle, affichage des sources". The UI makes
  each citation a chip that scrolls to and highlights its source card, shows an invalid citation
  in red, shows the exact refusal in its own card, and exposes the ablations as chips (Rerank,
  Routing, Hybrid/Dense/BM25, Decompose, ⚙ settings built from `/api/config`), so an ablation can
  be shown live. A familiar chat-assistant look lets the audience focus on the answer, not the UI.
  `VITE_MOCK=1` runs it on fixtures without the backend.
- **Evidence:** screenshot `assets/ui.png` (cause #9 with the §A.1 card highlighted); live-checked
  in T10: chips → card highlight, RRC → refusal card, rerank off → `fused` sources, mock mode.

## 18. Tooling

- **Choice:** `uv`, Python 3.11, `ruff`, `pytest`, `typer` CLI; Node 22 with bun or npm.
- **Reason:** reproducible installs (`uv.lock`), one command per step, lint and format in CI-style
  checks.
- **Evidence:** 489 offline tests, ruff clean (README §9).

## 19. Deliberately not used

Local torch / sentence-transformers (no GPU), FAISS (Chroma covers it with persistence and
filters), LangChain in the runtime path (only inside the RAGAS judge), any agent framework
(the pipeline is a fixed sequence of stages; a fixed pipeline is easier to evaluate and ablate).

---

**Speaker notes, the three stories (≈60 s):**

1. *bge-m3:* "The brief asks for an English embedding model. We chose bge-m3, which is
   multilingual, on purpose: on Cloudflare's free tier it is the cheapest model per token, so the
   whole corpus fits with quota left for queries, and it's the embedding paper the brief cites."
2. *LLM router:* "We started with keyword rules for routing. The evaluation showed they send 12 of
   20 single-spec questions to both specs. An LLM router got 23 of 27 routes exactly right
   instead of 13, and recall@5 went from 0.753 to 0.802, so we made it the default."
3. *Strict prompt:* "We kept the TelcoAI prompt as a baseline. It never produced the exact refusal
   sentence: 0 out of 3. Ours: 3 out of 3, and 0 invalid citations in 210 answers."
