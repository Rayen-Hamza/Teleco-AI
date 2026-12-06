# Slides: source material

These files are **not slides**. They are the raw material for the presentation the brief asks
for (§3.8: *"contexte, architecture, choix techniques, résultats, limites et perspectives"*):
facts, numbers, reasons, suggested visuals with the exact data to plot, and short speaker notes.
The deck itself is designed separately.

**Source of truth for numbers:** `results/REPORT.md` (generated from the result files). Each
result number in these files names its REPORT section. Numbers that are *not* evaluation
results (design-time measurements, the live demo trace) are marked as such.

## Files

| File | Content |
|---|---|
| [01_context.md](01_context.md) | Problem, RAG, the two specs (Stage 2 vs 3), versions, objectives, related work (TelcoAI) |
| [02_architecture.md](02_architecture.md) | Offline + online pipelines, mermaid diagrams, hexagonal diagram, modules, data contracts, end-to-end trace of cause #9 |
| [02b_design.md](02b_design.md) | SOLID with code excerpts, patterns with code references, "a new router = one class + one line", fakes, guardrails |
| [03_tech_choices.md](03_tech_choices.md) | Every decision: choice · alternatives · reason · evidence |
| [04_dataset.md](04_dataset.md) | Test set composition, construction, examples, section-match rule, limitations |
| [05_results.md](05_results.md) | All result tables, one-sentence takeaways, chart data, best/worst answers |
| [06_limits_perspectives.md](06_limits_perspectives.md) | Limitations with concrete failures, perspectives with how to measure them |
| [07_demo_script.md](07_demo_script.md) | 3-minute live demo on cached questions, with fallbacks |

## Suggested deck order (15 slides, ≈15 min + 3 min demo)

| # | Slide (titre) | Source | Key message / visual |
|---|---|---|---|
| 1 | Title (Chatbot RAG pour les spécifications 3GPP 5G) | 01 §1 | Project name, INSAT RT5, *Futurs réseaux mobiles* 2026/2027; one-line pitch |
| 2 | The problem (Le problème) | 01 §1, §2 | 2,449 sections of normative English; LLMs alone hallucinate → RAG with citations and an explicit refusal |
| 3 | The corpus (Le corpus: TS 23.501 + TS 24.501) | 01 §3 | Stage 2 *what/why* vs Stage 3 *how*; exact versions V18.12.0 / V18.14.0, Rel-18; cross-spec bridge |
| 4 | Objectives and headline results (Objectifs et résultats clés) | 01 §4, 05 §0 | Brief objectives ↔ evidence; four tiles: 0 invalid citations / 379, 3/3 exact refusals, recall@5 0.802, faithfulness 0.938 |
| 5 | Related work (État de l'art: TelcoAI) | 01 §5 | What we reused (section chunking, metadata routing, decomposition) vs changed (exact refusal, checked citations, RRF, T = 0); both single-turn |
| 6 | Architecture: the pipeline (Architecture: le pipeline) | 02 §1, §2 | Offline + online mermaid diagram |
| 7 | Architecture: hexagonal (Ports et adaptateurs) | 02 §3, §4 | Hexagon diagram; "swap any adapter, test with fakes" |
| 8 | One question, end to end (Trace: cause #9) | 02 §6 | Funnel: route 24.501 → RRF (A.1 at #4) → rerank (A.1 at #1, 0.96) → cited answer |
| 9 | Code quality (Qualité du code) | 02b §1–§5 | Strategy + Registry snippet → UI chips → ablation rows; 489 offline tests; guardrails |
| 10 | Technical choices 1/2 (Choix techniques: données et index) | 03 §1–§8 | Corpus, pandoc, chunking 200 words + tables, **bge-m3 deviation**, Chroma, BM25 tokenizer, RRF |
| 11 | Technical choices 2/2 (Choix techniques: retrieval et génération) | 03 §9–§17 | Reranker, **LLM router (changed by evidence)**, Gemini 3.5 Flash-Lite, **strict vs paper prompt**, judge, cache, FastAPI + DeepSeek-styled UI |
| 12 | Test set and metrics (Jeu de test et métriques) | 04, 05 intro table | 10 + 10 + 7 + 3; section-match rule; judge-free vs judged metrics |
| 13 | Results: retrieval and ablations (Résultats: retrieval) | 05 §1, charts A–C | recall@5 bars; ablation deltas; routers compared |
| 14 | Results: answers, and what didn't work (Résultats: génération et analyse) | 05 §2, §3, §4, charts D–E | Citations/refusals table; single-judge RAGAS table; the negative findings as analysis |
| 15 | Limits and perspectives (Limites et perspectives) | 06 | Failure cards (tables, cross-spec, 23.502) → roadmap |
| — | **Live demo, 3 min** (Démonstration) | 07 | Between 8 and 9, or at the end; cause #9 → Rerank off → registration → AMF → RRC refusal |

If the slot is shorter (≈10 slides): merge 2+3, 6+7, 10+11, 13+14, and drop 5 into the
speaker notes of 3.

**Where the demo fits best:** right after slide 8 (the trace), because the demo replays the same
cause #9 question live; or as the closing act after slide 15. Either way, the demo questions are
cached (see 07).

## Coverage of the brief (§3.8 and the grading grid)

| Brief requirement | Where |
|---|---|
| Contexte | 01 |
| Architecture | 02, 02b |
| Choix techniques (+ "justification des choix techniques") | 03 (every ARCHITECTURE §2 decision, with reason and evidence) |
| Résultats (+ "analyse des résultats") | 04, 05 (tables, takeaways, negative findings framed as analysis) |
| Limites et perspectives | 06 |
| Application de démonstration avec affichage des sources | 07 |
| Qualité du code: structure, lisibilité, reproductibilité | 02b, 03 §15 (cache), 07 (cache check) |

## Rules followed in these files

- **Judge scope:** the only judged comparison presented is the single-judge RAGAS table
  (`full`, `no_hybrid`, `no_rerank`, 27/27 each, `gemini-3.1-flash-lite`). Routing is argued
  with judge-free metrics (T12 cross recall@5 +0.214, T13 cross coverage +0.143). Mixed-judge
  rows appear only as a labelled appendix note without numbers (05, end). RAGChecker is out of
  scope.
- **Every claim says how it was measured** (metric definitions are next to each table in 05,
  and the section-match rule is in 04 §4).

## Number check (6 Dec)

All result numbers in 01–07 were checked against `results/REPORT.md` with a script that
extracts every decimal, fraction and percentage and looks it up in REPORT.md; the leftovers are
listed here with their source.

- **Design-time numbers** (not evaluation results; source given where used): ~1.6 bge-m3
  tokens per word, 23 % of 300-word chunks over 512 tokens, 99.7 % / 0.3 % of 200-word chunks
  within / over 512 tokens (T03, README §3); ≈ 2.29 M corpus tokens (T03); Cloudflare neurons
  1,075 / 1,841 / 6,058 per million tokens and the 10k/day free tier (README §3, ARCHITECTURE §2);
  "about 17×" for bge-large-en (ARCHITECTURE §2); 523 of 864 table chunks without header, 3 of 5
  simple misses on tables (T07); 1,064 / 1,343 markdown headings (T01); 22.6 MB markdown (T01);
  dense rank 11 / BM25 rank 3 for A.1 (T05); BM25 build ≈ 1.8 s, pipeline build ≈ 2.4 s (T05,
  T07); latency 1.8–2.4 s first answer, ≈ 0.1 s cached (T08); `gemini-3.5-flash` 21 s, judge
  quotas 500 requests/day and 200K tokens/day (T04, T14); 489 tests (README §9).
- **Live demo trace numbers** (cached `spec-rag ask --json` runs on 6 Dec, not in REPORT): rerank
  scores 0.9615, 0.4899, 0.2348, 0.1820, 0.1797, 0.1162 and fused scores 0.0307 … 0.0271 for
  cause #9; 0.9057 (AMF), 0.0703 (RRC). Present them as one example, not as results.
- **TelcoAI numbers** (from the paper, not ours): 87 % recall, 83 % claim recall, 92 %
  faithfulness, 93 % TSpec-LLM accuracy, 0.63 → 0.72 chunking ablation, 41 questions, top 40 → 5,
  α = 0.5, temperature 0.7, 512 tokens, 20 % overlap.
