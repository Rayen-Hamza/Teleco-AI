# 06 · Limitations and perspectives (Limites et perspectives)

Source material for one or two slides. Limitations come from `results/REPORT.md` §6 and README
§10, expanded with the concrete failure cases behind them.

---

## 1. Limitations (Limites)

| # | Limitation | Concrete case | Number [REPORT] |
|---|---|---|---|
| L1 | **Tables are retrieved badly.** pandoc flattens the specs' tables into text, and long tables are split across chunks; even with the caption and header repeated, the one row a question needs is often not among the 6 passages | S23-06 asks for the 5QI 1 row: all 6 passages are chunks of §5.7.4, none holds that row → refusal. S24-10 needs the IE table of REGISTRATION REQUEST (§8.2.6.1), never retrieved → refusal | both in-corpus false refusals of `full` (2/27) [§3.2, finding 10] |
| L2 | **Cross-spec questions are the weak spot** | X-01 (the brief's registration example): neither gold section in the top 5; the reranker prefers NAS-security passages; the answer is partial and says so | cross recall@5 0.595 vs 0.875 simple; cross coverage 0.476; context recall 0.343 vs 0.690 [§2.3, §3.1, §4.2] |
| L3 | **No TS 23.502** (procedures) in the corpus | The end-to-end registration call flow (the step-by-step message sequence) is specified there, so X-01 can only get the Stage 2 concept and the Stage 3 NAS messages | X-01 recall@5 0.00 [finding 9] |
| L4 | **Correctness lags faithfulness** | When the passages lack the reference facts, the answer is faithful but incomplete: 5 items score F1 0 (S23-03, S23-06, S24-03, S24-10, X-06), 4 of them with context recall 0 | F1 0.506 vs faithfulness 0.938 [finding 11] |
| L5 | **Small test set** | One item moves citation accuracy by 0.037 and a cross-only metric by 0.143; most config differences are one or two items; no significance test | 27 in-corpus, 7 cross, 3 out-of-corpus [§6] |
| L6 | **One LLM judge, same family as the generator** | Main judge `gemini-3.1-flash-lite`, generator `gemini-3.5-flash-lite`; the Groq cross-check covers only 17 simple `full` items and disagrees item by item on faithfulness | Pearson −0.110 on faithfulness, 0.869 on F1 [§4.4] |
| L7 | **Incomplete judged ablations** | Free-tier quotas stopped the judge before `no_routing`, `cap1`, `decompose`, `paper_prompt` were scored by one model | routing argued judge-free only [§6, App. A] |
| L8 | **Router errors on "registration" questions** | S24-03 (registration type IE) and S24-07 (de-registration) are 24.501-only, but the LLM router still sends them to both specs; balancing then gives half of the top k to TS 23.501 | 4 simple items over-routed by the LLM router; S24-03 recall@5 0.00 [§2.3, §2.4] |
| L9 | **Gold labels by the authors** | Questions, gold sections and reference answers written by one team; the match rule credits descendants of a gold, not parents or siblings | [§6] |
| L10 | **The retrieval grid uses the keyword router** | It was measured before the LLM router became the default; the default appears as the extra row `full+llm_router` | [§2, §6] |
| L11 | **Embedding model deviates from the brief** | bge-m3 is multilingual, not the "modèle anglais" of brief §3.3; kept for cost on the Cloudflare free tier and because the brief cites its paper | [§6] |
| L12 | **Cloud models and free tiers** | Every model call goes to Cloudflare, Gemini or Groq; results replay from the local disk cache, but a fresh run depends on the day's quotas (e.g. Gemini 429s during the decompose runs, retried with backoff) | [§6] |
| L13 | **Single-turn only** | Each question is answered on its own; "and what about its timer?" has no memory of the previous question. Same limitation TelcoAI states for itself | – |
| L14 | **Reranker window** | `bge-reranker-base` silently truncates inputs over 512 tokens and keeps the start; about 0.3 % of chunks are longer and are reranked on their beginning only *(design-time, T03–T04)* | – |

**Suggested visual:** a 2 × 2 grid of "failure cards", each with the question, what was
retrieved, and the outcome: S23-06 (table row → refusal), S24-10 (IE table → refusal), X-01
(cross-spec → partial answer), S24-03 (over-routed → wrong section). Caption: "It fails safe:
refuse or say what's missing, never invent; 0 invalid citations."

**Speaker notes (≈40 s):** "Where does it fail? Tables: both in-corpus refusals are a single
row of a big table. Cross-spec questions: recall drops from 0.875 to 0.595, and the brief's own
registration example needs TS 23.502, which isn't in our corpus. And the evaluation itself is
small: one question is 0.037 of accuracy. What matters is how it fails: it refuses or names the
missing part; it never invents a citation."

---

## 2. Perspectives (Perspectives)

Ordered by expected impact on the measured weak spots; each names the limitation it addresses
and how we would measure it with the existing harness (each is one more config or corpus build,
then the same scripts).

| # | Perspective | Addresses | How we'd measure it |
|---|---|---|---|
| P1 | **Add TS 23.502 (procedures) and TS 33.501 (security)**, the brief's first bonus. One more `SpecInfo` entry in `settings.CORPUS`, one more `Spec` literal, the router prompt extended | L2, L3 (X-01 needs the call flow; several cross items touch NAS security) | Rerun T12/T13 on the 7 cross items: cross recall@5 (0.595 today), cross coverage (0.476 today); add cross items that need 23.502 |
| P2 | **Table-aware ingestion, one chunk per table row**, with the table caption and header in every row chunk (or a structured row store for message/IE tables) | L1 | S23-06 and S24-10 should stop refusing: false refusals 2/27 → target 0/27; F1 on S23-06 / S24-10 |
| P3 | **A refusal gate on the reranker score**: refuse before calling the LLM when the best rerank score is very low | Cost + robustness of the refusal | Live example: the out-of-corpus RRC demo question's best rerank score is 0.0703, vs 0.9615 for cause #9 *(cached demo runs, not in REPORT)*; calibrate the threshold on the 30 items so no in-corpus item is refused |
| P4 | **Fine-tune the reranker on 3GPP text** (pairs from section titles / test-set style questions), or rerank against the sub-queries as well as the question | L2 (the reranker prefers NAS-security passages on X-01; cross MRR −0.119) | Cross MRR and X-01 recall@5 |
| P5 | **Fix the routing of "registration" questions**: a few-shot router prompt with the S24-03 / S24-07 patterns, or route by retrieved-evidence agreement | L8 | Exact routes 23/27 → ?; simple recall@5 |
| P6 | **Multi-release (Rel-17 vs Rel-18)**: index both releases with `release` metadata (already on every chunk), route by release, answer "what changed" | Brief bonus 2 | New items comparing releases |
| P7 | **Multilingual: French questions, English answers.** bge-m3 is already multilingual, so the index needs no change; only the prompt and the test set | Brief bonus 3 (turns L11 into an asset) | Translate the 30 items to French; compare recall@5 FR vs EN |
| P8 | **Compare LLMs (API vs local) and embedding models**: one more `ChatModel` / `Embedder` adapter each, selected in `container.py` | Brief bonus 4; L11 | Same T13/T14 harness per generator; T12 per embedder |
| P9 | **Stronger evaluation**: a larger test set (more cross items), a second complete judge from another family, a significance test (paired bootstrap) | L5, L6, L7 | Confidence intervals on the ablation deltas |
| P10 | **Multi-turn conversation**: keep the dialogue state, rewrite follow-up questions into standalone ones before routing (TelcoAI's stated future work too) | L13 | A small multi-turn test set |
| P11 | **Local fallback models** for quota-free runs (a small local embedder/reranker) | L12 | Same harness, with the cache disabled |

**Suggested visual:** a roadmap arrow with three horizons: *next week* (P2 table rows, P3
refusal gate, P5 router prompt), *next release of the project* (P1 23.502/33.501, P4 reranker
fine-tuning, P9 evaluation), *bonuses* (P6 multi-release, P7 French, P8 model comparison, P10
multi-turn).

**Speaker notes (≈30 s):** "Each perspective targets a measured weak spot, and our harness
already measures it: add TS 23.502 and the cross-spec score is one script away; index table
rows and the two refusals should go away. And because bge-m3 is multilingual, French questions
are almost free."
