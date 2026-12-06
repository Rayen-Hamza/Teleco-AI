# 01 · Context (Contexte)

Source material for the opening slides. Numbers come from `results/REPORT.md` §1, the root
`README.md` §1 and the brief (*Projet-Contrôle_Continu-5G.pdf*).

---

## 1. The problem (Le problème)

**One-line pitch:** a 5G engineer needs an exact, sourced answer from two normative specs that
together run past a thousand pages; a plain LLM answers fluently but can invent details.

- **Size.** The brief: "plus de mille pages pour les deux documents retenus". After conversion:
  **2,449 sections** (1,079 in TS 23.501, 1,370 in TS 24.501). The TS 24.501 markdown alone is
  22.6 MB, mostly large grid tables of message contents.
- **Language.** Written in English, with dense 3GPP vocabulary: `5GMM`, `5GSM`, `T3510`,
  `cause #9`, `S-NSSAI`, `5QI`, IE names, clause numbers such as `5.5.1.2.4`.
- **Normative precision.** A wrong timer value, cause code or IE list is a wrong implementation.
  The answer has to point to the **clause** so it can be checked.
- **Hallucination risk.** The brief says "Utilisés seuls, les grands modèles de langage peuvent
  inventer des détails techniques … inacceptable". The grading also penalises "toute information
  inventée ou toute citation erronée".

**Suggested visual:** a stack of two spec covers (TS 23.501 V18.12.0, TS 24.501 V18.14.0) next
to a chat bubble where an LLM gives a confident but wrong answer, crossed out in red, then the
same question answered with `[TS 24.501 §A.1]`.

**Speaker notes (≈30 s):** "3GPP specs are the reference for 5G, but they are huge, technical
and in English. An LLM alone can make up a timer value or a cause code, and in telecom that is a
bug. Our goal: answers that come only from the specs, always with the clause, and an explicit
'not found' when the specs don't say it."

---

## 2. What RAG is (Le principe du RAG)

Retrieval-Augmented Generation (Lewis et al., 2020, NeurIPS, arXiv:2005.11401): instead of
asking the model to remember, **retrieve** the relevant passages from a document index, then
**generate** an answer conditioned on those passages only.

| Without RAG | With RAG (our system) |
|---|---|
| Answer from the model's parameters | Answer from 6 retrieved spec passages |
| No source | Every factual sentence ends with `[TS 24.501 §x.y.z]` |
| Can't say "I don't know" reliably | Exact refusal sentence when the passages don't hold the answer |
| Version unknown | Pinned to V18.12.0 / V18.14.0, Release 18 |

Why it suits specs: the documents are the ground truth, they change per release (re-index,
no retraining), and every claim can be traced to a clause.

**Suggested visual:** three boxes, *question → retriever (index of spec passages) → LLM
reading the passages → answer + citations*, with a dashed arrow "not in passages → refusal".

---

## 3. The corpus: two complementary specs (Le corpus)

| Spec | Title | Stage | Version | Release | Date | 3GPP file | Sections | Chunks |
|---|---|---|---|---|---|---|---|---|
| TS 23.501 | System architecture for the 5G System (5GS) | 2 | **18.12.0** | Rel-18 | 2025-12 | `23501-ic0.zip` | 1,079 | 2,871 |
| TS 24.501 | Non-Access-Stratum (NAS) protocol for 5GS | 3 | **18.14.0** | Rel-18 | 2026-09 | `24501-ie0.zip` | 1,370 | 4,818 |
| **Total** | | | | | | | **2,449** | **7,689** |


- **File code:** `i` = major version 18; second letter = minor version (`c` = 12, `e` = 14).
  Downloaded from the official 3GPP FTP archive on 2026-12-05. The converter checks the cover
  page for `V18.12.0` / `V18.14.0` and `Release 18`.
- **Why not a ready-made corpus:** the public preprocessed TSpec-LLM dataset only has V18.3.0 /
  V18.4.0; the brief asks for V18.12.0 / V18.14.0.

**Why these two specs are complementary (Stage 2 vs Stage 3):**

| | TS 23.501 (Stage 2) | TS 24.501 (Stage 3) |
|---|---|---|
| Question it answers | *What* the 5G system does and *why* | *Exactly how* the UE and network signal it |
| Content | Network functions (AMF, SMF, UPF…), reference points (N1, N2, N3, N4), mobility, sessions, QoS, slicing | NAS protocol: 5GMM/5GSM messages, information elements, timers, cause codes, state machines |
| Example | Registration management states RM-REGISTERED / RM-DEREGISTERED (§5.3.2) | REGISTRATION REQUEST and the initial registration procedure (§5.5.1.2) |

The brief's cross-spec example, *"Describe the registration procedure and the NAS messages
exchanged between the UE and the AMF"*, needs both: the concept in TS 23.501 §5.3.2 and the
NAS procedure in TS 24.501 §5.5.1.2. That is why our pipeline has a **spec router** and a
**per-spec balancing** step (see `02_architecture.md`).

**Suggested visual:** two columns (Stage 2 = "what & why", Stage 3 = "how, bit by bit"),
connected by a bridge labelled "cross-spec questions (7 of 30 in our test set)".

---

## 4. Objectives (from the brief, §2 and §3)

The brief's objectives, with where each is met:

| Brief objective | How we meet it | Evidence |
|---|---|---|
| Answer in English on architecture, procedures, NAS messages, mechanisms | Strict English prompt; corpus = the two specs | 30-question English test set |
| Ground answers only in the corpus, cite spec + section | Generator sees 6 labelled passages; every citation is checked against them | **0 invalid citations** of 379, in 210 answers (REPORT §3) |
| Explicit refusal when the information is absent | Exact sentence *I could not find this information in the documents.* | **3/3** out-of-corpus questions refused exactly (REPORT §3.2) |
| Evaluate retrieval and generation on a dedicated test set | 30 items (20 simple, 7 cross, 3 out-of-corpus) | recall@k, MRR, citation metrics, RAGAS |
| Compare with/without hybrid search, reranker, routing | Each is a config flag; ablations run on the same items | REPORT §2.2, §3.3, §4.3 |
| Understand the 23.501 ↔ 24.501 articulation | Spec router + per-spec balancing; cross-spec questions | cross recall@5 0.595 (REPORT §2.3) |

The eight work items of brief §3 (corpus, ingestion, indexing, retrieval, generation,
interface, evaluation, presentation) all have a ticket and a result; this deck is item 8.

---

## 5. Related work: TelcoAI (État de l'art)

**Reference:** Ghosh, Liu, Rele, Ravipati (AWS Generative AI Innovation Center) and Aouad
(Bouygues Telecom), *TelcoAI: Advancing 3GPP Technical Specification Search through Agentic
Multi-Modal Retrieval-Augmented Generation*.

**What it does:** section-aware chunking, LLM query planning/decomposition, LLM metadata
extraction (release, series, spec) used as a retrieval filter, hybrid search (weighted sum
0.5 · cosine + 0.5 · BM25), hierarchical (parent) retrieval, reranking of the top 40 down to 5,
and multi-modal fusion (LLM descriptions of diagrams and tables). Generator Claude 3.5 Sonnet v2,
temperature 0.7, 512-token chunks with 20 % overlap. Their reported scores: 87 % recall and 83 %
claim recall on 41 expert questions (RAGChecker), 92 % faithfulness, 93 % accuracy on the
TSpec-LLM multiple-choice benchmark. Their ablation credits section-based chunking with the
largest single gain (recall 0.63 → 0.72).

**What we reused (adapted):**

| TelcoAI idea | Our version |
|---|---|
| Section-aware chunking | One chunk per section; a section is our **citation unit** |
| LLM metadata extraction as a filter | `LLMRouter`: one cached Gemini call returns `{"specs": [...]}`, turned into a Chroma/BM25 `where` filter |
| Query decomposition prompt | `LLMDecomposer` (aspect-aware: one sub-query per spec side); kept as an **optional** flag |
| Hybrid dense + BM25 | Same idea, but fused with **RRF** instead of a weighted sum |
| Hierarchical (parent) retrieval | `expand_parents` flag (an ablation, off by default) |
| Answer prompt | Kept verbatim as the `paper` prompt strategy, an ablation against our strict prompt |
| Table descriptions | We did **not** call an LLM per table; we made the chunker **table-aware** instead (caption + header repeated in every piece of a split table), after comparing our misses with their table handling |

**What we did differently (and why):**

- **Exact refusal and citation checking.** TelcoAI's prompt has no fixed refusal sentence. Our
  measured comparison: the paper prompt refuses **0/3** out-of-corpus questions with the exact
  sentence, the strict prompt **3/3** (REPORT §3.2). Every citation is validated in code.
- **RRF instead of a 0.5/0.5 weighted sum.** BM25 scores (raw Okapi, about 10–14) and cosine
  similarities (about 0.6) live on unrelated scales; RRF uses ranks only, with no weight to tune.
- **Temperature 0 and a disk cache** for reproducible evaluations (TelcoAI uses 0.7).
- **Per-spec balancing** after reranking, so a cross-spec question gets passages from both specs.
- **Ablations as config flags** on the same 30 items, including negative findings.
- **Scale:** 2 specs, free-tier cloud models, a student budget, versus TelcoAI's multi-release,
  multi-spec AWS setup.

**Their own stated limitation, which we share:** TelcoAI is **single-turn only**: it "does not
model multi-turn interactions" and leaves conversational state and iterative search to future
work. Our chatbot is single-turn as well (each question is answered on its own); a
conversational follow-up is listed in `06_limits_perspectives.md`.

**Speaker notes (≈30 s):** "We started from TelcoAI, an AWS / Bouygues Telecom paper on RAG for 3GPP. We kept
its structure-aware chunking, its metadata routing and its decomposition prompt, but we changed
three things the brief cares about: a fixed refusal sentence, checked citations, and
reproducible runs. Like TelcoAI, we are single-turn."
