# 07 · Live demo script, 3 minutes (Démonstration)

**Every question and toggle in this script is already cached.** On 6 Dec they were re-run with
`uv run spec-rag ask --json …`, with **deliberately invalid API keys** (`CF_API_TOKEN` and
`LLM_API_KEY` set to a bogus value): all five answered. So every embedding, rerank, router and
generator call came from `data/cache/`: the demo costs no quota and works even if the Gemini or
Cloudflare quota is gone, or without internet.

**Do not ask any other question, and do not change any other setting, during the demo**
(another wording, another toggle, or `k` = a new cache key = a live API call).

---

## Before the talk (5 minutes, once)

Terminal 1 (backend):
```powershell
cd backend
uv run spec-rag serve
```
Wait for the server to start (the pipeline build takes about 2–3 s: BM25), then check
<http://127.0.0.1:8000/api/health> shows both specs.

Terminal 2 (frontend):
```powershell
cd frontend
bun run dev
```
(or `npm run dev`). Open <http://localhost:5173>. The hero line must read
*TS 23.501 V18.12.0 · TS 24.501 V18.14.0 · Rel-18 · 7,689 passages*.

- Check the composer chips show the **defaults**: Rerank **on**, Routing **llm**, **Hybrid**,
  Decompose **off**, and nothing changed in ⚙ (if in doubt: ⚙ → "Reset to defaults").
- Zoom the browser to 125 % so the room can read the citation chips.
- Optional dry run: click the four hero examples once; each answer should appear in well under
  a second (cached).

---

## The script (≈3:00)

**UI mechanics:** the four example buttons are on the start screen only. After an answer, click
**"+ New chat"** (top bar) to get back to them; the chip settings (Rerank etc.) are kept across
New chat. Clicking an example sends its exact cached wording; if you type instead, paste the
question exactly as written below (a different wording is a new, live question).

| Time | Action (exactly) | What appears | What to say |
|---|---|---|---|
| 0:00–0:15 | Show the empty screen | Hero: versions, "7,689 passages", 4 example questions; the glass composer with its chips | "This is the demo app. It answers only from TS 23.501 V18.12.0 and TS 24.501 V18.14.0, Release 18. The chips under the box are the pipeline's switches: we can turn components off live." |
| 0:15–0:55 | Click the hero example **"What does 5GMM cause #9 mean?"** (asks *What does cause #9 mean in 5GMM?*) | Answer in two sentences: *cause #9 means "UE identity cannot be derived by the network"* with chips `[TS 24.501 §A.1]`, `[TS 24.501 §4.4.4.3]`. Meta line: route **TS 24.501**, config, latency. Sources: 6 cards, #1 is **§A.1 Causes related to UE identification**, stage `rerank`, score 0.96 | "The brief's own example. The router sent it to TS 24.501 only, the NAS spec. Every sentence is cited." **Click the `§A.1` chip** → the page scrolls to the A.1 card and highlights it. "Each chip points to the exact passage the model read: spec, version, section, breadcrumb. The citation is checked in code: a label that wasn't in these six passages would show in red." |
| 0:55–1:25 | **Ablation:** click the **Rerank** chip to turn it **off**, then **+ New chat** and click the same cause #9 example again | Same answer, citing only `[TS 24.501 §A.1]`; meta line says "no rerank"; source cards now show stage `fused`, and the order changes: #1 is **§9.11.3.2 5GMM cause** (the IE that carries the cause), A.1 drops to #4 | "Now without the cross-encoder. Fusion alone still finds Annex A.1, at rank 4 instead of 1, and the answer is the same. That's one of our honest findings: the reranker improves retrieval, +0.07 MRR, but barely changes the answers." **Click Rerank back on.** |
| 1:25–2:10 | **+ New chat** (check Rerank is on), click **"Registration across both specs"** (*Describe the registration procedure and the NAS messages exchanged between the UE and the AMF.*) | Meta: route **TS 23.501 + TS 24.501**. Sources alternate 23.501 / 24.501 (balancing). Bullet answer citing `[TS 23.501 §5.3.3.3.2]` and `[TS 24.501 §4.4.2.5]`, ending with what it **could not find** (the full step-by-step flow) | "The brief's cross-spec example. The router sends it to both specs, and the sources alternate between Stage 2 and Stage 3, so neither spec fills the context alone. But look at the last paragraph: the model says what's missing. The full registration call flow is in TS 23.502, which isn't in our corpus, and this is our weakest category: recall@5 0.595 on cross-spec questions versus 0.875 on simple ones. It answers the part it can and names the rest." |
| 2:10–2:35 | **+ New chat**, click **"Role of the AMF"** (*What are the main responsibilities of the AMF in the 5G core network?*) | Route **TS 23.501**; a list of AMF functions, each ending with `[TS 23.501 §6.2.1]`; card #1 = §6.2.1 AMF | "A Stage 2 question goes to TS 23.501 only. Every bullet is cited to §6.2.1, the AMF clause." (Scroll the sources briefly.) |
| 2:35–3:00 | **+ New chat**, click **"Out of corpus: RRC"** (*Which RRC message carries the NR measurement configuration?*) | The exact sentence **"I could not find this information in the documents."** in a dashed refusal card; the 6 retrieved paging passages are still listed | "RRC is specified in TS 38.331, not in our corpus. The retriever still returns six passages about paging, but the model doesn't stretch them into an answer: it gives the exact refusal sentence the brief asks for. On our test set: 3 out of 3 out-of-corpus questions, and 0 invalid citations in 210 answers." |

**Closing line (if time):** "Everything you saw is a config flag: the same switches drive the
evaluation tables in the next slides."

### Expected results (from the cached runs, for your own check)

| # | Question | Config | Route | Citations | Top source |
|---|---|---|---|---|---|
| 1 | What does cause #9 mean in 5GMM? | default | 24.501 | `24.501:A.1`, `24.501:4.4.4.3` | `24.501:A.1:0`, rerank 0.9615 |
| 2 | What does cause #9 mean in 5GMM? | Rerank off | 24.501 | `24.501:A.1` | `24.501:9.11.3.2:0`, fused 0.0307 (A.1 at #4) |
| 3 | Describe the registration procedure and the NAS messages exchanged between the UE and the AMF. | default | 23.501 + 24.501 | `23.501:5.3.3.3.2`, `24.501:4.4.2.5` | `23.501:5.3.3.1:0` / `24.501:4.4.2.5:0` (interleaved) |
| 4 | What are the main responsibilities of the AMF in the 5G core network? | default | 23.501 | `23.501:6.2.1` | `23.501:6.2.1:1`, rerank 0.9057 |
| 5 | Which RRC message carries the NR measurement configuration? | default | 23.501 | – (refused) | `23.501:5.31.7.2.2.0:1`, rerank 0.0703 |

No invalid citation in any of the five. Answers 1, 3 and 4 are identical to the stored
evaluation answers of `full` for S24-01, X-01 and S23-01 (`results/answers/full.jsonl`).

---

## Fallbacks

**A. The backend fails to start or errors (any cause):** switch the UI to **mock mode**, which
needs no backend and no network:
```powershell
cd frontend
$env:VITE_MOCK = "1"; bun run dev
```
(or `npm run dev`). The mock (`frontend/src/api/mockAskApi.ts`, fixtures in `fixtures.ts`) has
only **two canned answers**: a question mentioning RRC (also "lte", "weather", "capital") gets
the exact refusal; **any other question gets the same cause #9 answer**, with four citations of
which one (`§9.11.3.2`) is deliberately not among the fixture passages and shows **in red**. It
also reacts to the Rerank and Routing chips. So in mock mode, demo only: cause #9 (with the
Rerank toggle), then the RRC example; skip the registration and AMF examples (they would show
the cause #9 answer). Say: "This is the offline mode with fixtures; it shows the same UI,
including what an invalid citation looks like." Do not present mock answers as real pipeline
output.

**B. The API quota is gone:** nothing to do. The five questions above are cached; the server
only needs the local index (`data/index/`, `data/processed/`) and `data/cache/`.

**C. No internet in the room:** same as B: the cached run needs no network. Fonts may fall back
to system fonts; that is cosmetic.

**D. Something unexpected (a slow answer, a different answer):** you probably changed a setting.
⚙ → "Reset to defaults", re-ask the hero example. If it persists, use fallback A.

**E. Last resort:** the screenshot `assets/ui.png` (cause #9 with the §A.1 card highlighted),
and the CLI from the backend terminal:
```powershell
$env:PYTHONIOENCODING = "utf-8"; uv run spec-rag ask "What does cause #9 mean in 5GMM?"
```
(cached; prints the route, the 6 passages and the cited answer).

---

## How the cache was verified (if a grader asks)

From `backend/`, 6 Dec 2026:
```powershell
$env:PYTHONIOENCODING = "utf-8"; $env:CF_API_TOKEN = "bogus"; $env:LLM_API_KEY = "bogus"
uv run spec-rag ask --json "What does cause #9 mean in 5GMM?"
uv run spec-rag ask --json --no-rerank "What does cause #9 mean in 5GMM?"
uv run spec-rag ask --json "Describe the registration procedure and the NAS messages exchanged between the UE and the AMF."
uv run spec-rag ask --json "What are the main responsibilities of the AMF in the 5G core network?"
uv run spec-rag ask --json "Which RRC message carries the NR measurement configuration?"
```
All five returned their full answer with invalid keys, so no call reached Cloudflare or Gemini.
The UI sends the same default config as the CLI (T10 ran these questions live through the UI,
including the Rerank-off cause #9), so the UI requests hit the same cache entries.
