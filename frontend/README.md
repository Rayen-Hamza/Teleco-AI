# Demo app

A React 19 + Vite UI over the FastAPI service: ask a question, read the cited answer, and inspect every retrieved passage. The design follows [DESIGN.md](DESIGN.md) (getdesign.md's DeepSeek analysis): a frosted glass composer on a pale sky, thin Montserrat headlines, DM Sans text, and cobalt only on the send button and the active chips.

![Demo app: cause #9 answer with its highlighted source](../assets/ui.png)

## Run it

Start the API (it listens on `127.0.0.1:8000`, and the index must be built):

```powershell
cd backend; uv run spec-rag serve
```

Then, in a second terminal, start the frontend; Vite proxies `/api` to the API:

```powershell
cd frontend; npm install; npm run dev
```

Open http://localhost:5173. For offline work or a fallback demo, run the UI on fixtures with no backend (one cited answer, one refusal, and one invalid citation shown in red):

```powershell
cd frontend; $env:VITE_MOCK = "1"; npm run dev
```

Checks: `npm run build` (type-check + bundle) and `npm run lint` (oxlint).

## What you see

- **Hero:** the corpus versions from `/api/health` (TS 23.501 V18.12.0 · TS 24.501 V18.14.0 · Rel-18 · 7,689 passages) and four example questions: cause #9, the registration cross-spec question, the role of the AMF, and an out-of-corpus RRC question that shows the refusal.
- **Answer:** the citations (`[TS 24.501 §A.1]`) become chips. Clicking a chip scrolls to its source card and highlights it. A citation that is not among the retrieved passages shows red ("Not in retrieved passages"). Under the answer, a meta line shows the route (`TS 24.501`, `TS 23.501 + TS 24.501` or `unrouted`), the config used, the latency and the sub-queries when decomposition is on.
- **Refusal:** the exact sentence "I could not find this information in the documents." appears in a calm, dashed glass card.
- **Sources:** one white card per retrieved passage, in the pipeline's final order. Each card shows the rank, the spec badge, version/Rel-18, a `cited` badge, the score and stage (`rerank`, `fused`, `dense`, `bm25`, `parent`), the `§section` and title, the breadcrumb, and the text (clamped, with "Show more").

## The toggles

The chips in the composer apply to the next question, and each answer keeps the config it was asked with.

| Chip | Field | What it does |
|---|---|---|
| Rerank | `rerank` | On: the cross-encoder reorders the fused candidate pool (stage `rerank`). Off: the RRF order is kept (stage `fused`). |
| Routing · llm / keyword / No routing | `router` | Click to cycle through the strategies. The question is routed to TS 23.501, TS 24.501 or both before searching. With `none` the search is unfiltered (`unrouted`). |
| Hybrid / Dense only / BM25 only | `search` | Click to cycle. Hybrid fuses dense vectors and BM25 with RRF; the other two values are the single-retriever ablations. |
| Decompose | `decompose` | Splits multi-part questions into sub-queries, which the meta line lists. |
| ⚙ (sliders) | the other fields | `expand_parents`, `prompt` (strict/paper), `k`, `candidates` and `max_per_section` (empty = no cap), plus "Reset to defaults". This panel is built from `GET /api/config`, so a new backend field or strategy value appears here without frontend changes. |

## Structure

- `src/api/`: the `AskApi` port with `HttpAskApi` (fetch, `ApiError(status, detail)`) and `MockAskApi` (fixtures). `api/index.ts` picks one from `VITE_MOCK` and is the only composition point.
- `src/hooks/`: `useAsk(api)` holds the messages, latency, retry and the focused source; `useBackend(api)` loads health and config.
- `src/lib/`: pure helpers. `citations.ts` mirrors the backend `CITATION_RE` and splits text into text/chip tokens; `format.ts` holds the config summary, score, latency and route formatting.
- `src/components/`: presentational only (props in, callbacks out): `Hero`, `TopBar`, `Composer`, `SettingChips`, `SettingsPanel`, `ChatPanel`, `MessageBubble`, `CitationChip`, `SourcesPanel` and `SourceCard`.
- `src/styles/design-tokens.css` (exported from DESIGN.md) and `app-tokens.css` (danger red, outlines). Components use `var(--…)` only.
