# 05 · Results (Résultats)

Every number in this file is copied from `results/REPORT.md` (section given in brackets), which
is generated from the stored result files by `evaluation/report.py` with no model call. Three
evaluations:

| Step | What | How it is measured | Judge? |
|---|---|---|---|
| T12 | Retrieval | recall@{1,3,5,10}, MRR@10, routing accuracy, 27 in-corpus items, 14 configs | none (deterministic) |
| T13 | Citations and refusals | validity, accuracy, cross coverage, refusal accuracy, false refusals, 30 items, 7 configs | none (deterministic) |
| T14 | Answer quality | RAGAS 0.4.4: faithfulness, factual correctness F1, context recall, 27 items | `gemini-3.1-flash-lite` (single judge) |

**Scope rule (frozen by the user, do not break it on a slide):**
- The only judged comparison presented is the **single-judge RAGAS table for `full`,
  `no_hybrid`, `no_rerank`** (27/27 items each, all judged by `gemini-3.1-flash-lite`).
- **Routing is argued with judge-free metrics only** (T12 recall, T13 citation coverage).
- Mixed-judge rows are not shown (see the appendix note at the end). RAGChecker is out of scope.

---

## 0. Headline slide (Résultats clés)

| metric | value | from |
|:--|:--|:--|
| Retrieval recall@5 (section level) | **0.802** | T12 |
| Retrieval MRR@10 | **0.677** | T12 |
| Exact spec routes (LLM router) | **23/27** | T12 |
| Citation validity (cited ⊆ given passages) | **1.000** | T13 |
| Invalid citations, all 7 configs | **0 of 379 in 210 answers** | T13 |
| Citation accuracy (a gold section cited) | **0.778** | T13 |
| Exact refusal on out-of-corpus questions | **3/3** | T13 |
| False refusals (in-corpus) | **2/27** | T13 |
| RAGAS faithfulness | **0.938** | T14 |
| RAGAS factual correctness F1 | **0.506** | T14 |
| RAGAS context recall | **0.600** | T14 |

[REPORT §1]. Default pipeline `full`: LLM spec router, hybrid search (bge-m3 + BM25, RRF k = 60,
30 candidates), bge-reranker-base, per-spec balancing, top 6 passages, strict prompt,
`gemini-3.5-flash-lite` at temperature 0.

**Suggested visual:** four big tiles: "0 invalid citations / 379", "3/3 exact refusals",
"recall@5 0.802", "faithfulness 0.938"; a smaller line under them: "weak spot: cross-spec
recall@5 0.595".

---

## 1. Retrieval (T12)

**How measured** (say it if asked): section level over the 27 in-corpus items. Hits are
deduplicated by section id in rank order; a retrieved section matches a gold one if it is the
same section or a descendant in the same spec. R@k = share of the gold sections in the first k
distinct sections; MRR@10 = 1 / rank of the first match. **The grid was measured with the keyword
router** as its *route* setting, before the LLM router became the default; the default pipeline
is the row `full+llm_router`.

### 1.1 Full grid (27 in-corpus items, k = 10) [REPORT §2.1]

| config | set | search | rerank | router | extra | R@1 | R@3 | R@5 | R@10 | MRR | R@5 simple | R@5 cross | routing exact |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| bm25 | required | bm25 | ✗ | none | | 0.352 | 0.463 | 0.593 | 0.611 | 0.487 | 0.725 | 0.214 | – |
| dense | required | dense | ✗ | none | | 0.315 | 0.568 | 0.735 | 0.765 | 0.549 | **0.875** | 0.333 | – |
| dense+route | required | dense | ✗ | keyword | | 0.327 | 0.512 | 0.623 | 0.753 | 0.544 | 0.700 | 0.405 | 13/27 |
| dense+rerank | required | dense | ✓ | none | | 0.475 | 0.660 | 0.753 | 0.765 | 0.671 | **0.875** | 0.405 | – |
| dense+rerank+route | required | dense | ✓ | keyword | | 0.457 | 0.623 | 0.753 | 0.753 | 0.642 | 0.825 | 0.548 | 13/27 |
| hybrid | required | hybrid | ✗ | none | | 0.426 | 0.648 | 0.753 | **0.827** | 0.659 | 0.850 | 0.476 | – |
| hybrid+route | required | hybrid | ✗ | keyword | | 0.333 | 0.568 | 0.698 | 0.753 | 0.569 | 0.775 | 0.476 | 13/27 |
| hybrid+rerank | required | hybrid | ✓ | none | | 0.457 | 0.660 | 0.735 | 0.778 | **0.677** | **0.875** | 0.333 | – |
| full | required | hybrid | ✓ | keyword | | 0.457 | 0.642 | 0.753 | 0.790 | 0.639 | 0.825 | 0.548 | 13/27 |
| **full+llm_router** (default) | extra | hybrid | ✓ | llm | | **0.494** | **0.679** | **0.802** | 0.815 | **0.677** | **0.875** | **0.595** | 23/27 |
| full+decompose | extra | hybrid | ✓ | keyword | decompose | 0.457 | 0.623 | 0.753 | 0.753 | 0.634 | 0.825 | 0.548 | 13/27 |
| full+parents | extra | hybrid | ✓ | keyword | parents | 0.457 | 0.642 | 0.753 | 0.790 | 0.639 | 0.825 | 0.548 | 13/27 |
| full+cap1 | extra | hybrid | ✓ | keyword | cap 1 | 0.457 | 0.642 | 0.753 | **0.827** | 0.643 | 0.825 | 0.548 | 13/27 |
| full+cap1+decompose | extra | hybrid | ✓ | keyword | decompose, cap 1 | 0.457 | 0.642 | 0.753 | 0.809 | 0.643 | 0.825 | 0.548 | 13/27 |

For the slide, a reduced version (README §8):

| config | R@1 | R@3 | R@5 | R@10 | MRR | R@5 cross | exact routes |
|---|---|---|---|---|---|---|---|
| bm25 | 0.352 | 0.463 | 0.593 | 0.611 | 0.487 | 0.214 | – |
| dense | 0.315 | 0.568 | 0.735 | 0.765 | 0.549 | 0.333 | – |
| dense+rerank+route (no hybrid) | 0.457 | 0.623 | 0.753 | 0.753 | 0.642 | 0.548 | 13/27 |
| hybrid+route (no rerank) | 0.333 | 0.568 | 0.698 | 0.753 | 0.569 | 0.476 | 13/27 |
| hybrid+rerank (no routing) | 0.457 | 0.660 | 0.735 | 0.778 | 0.677 | 0.333 | – |
| full (keyword router) | 0.457 | 0.642 | 0.753 | 0.790 | 0.639 | 0.548 | 13/27 |
| **full+llm_router (default)** | **0.494** | **0.679** | **0.802** | 0.815 | **0.677** | **0.595** | **23/27** |

### 1.2 With / without each component (Δ = first − second; positive = it helps) [REPORT §2.2]

`full` here uses the keyword router; the last row is the change that made the LLM router the
default.

| component | compared | ΔR@5 all | ΔR@5 simple | ΔR@5 cross | ΔR@10 all | ΔMRR all | ΔMRR simple | ΔMRR cross |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| hybrid search | full − dense+rerank+route | +0.000 | +0.000 | +0.000 | +0.037 | -0.003 | +0.005 | -0.024 |
| reranker | full − hybrid+route | +0.056 | +0.050 | +0.071 | +0.037 | +0.070 | +0.137 | -0.119 |
| routing | full − hybrid+rerank | +0.019 | -0.050 | +0.214 | +0.012 | -0.038 | -0.043 | -0.024 |
| LLM router instead of keyword (extra) | full+llm_router − full | +0.049 | +0.050 | +0.048 | +0.025 | +0.037 | +0.040 | +0.029 |

### 1.3 Routing accuracy (hybrid + rerank, only the router changes) [REPORT §2.3]

| router | config | exact all | exact simple | exact cross | over-routed simple | dropped a spec (ids) | R@5 all | R@5 simple | R@5 cross |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| none | hybrid+rerank | – | – | – | – | – | 0.735 | **0.875** | 0.333 |
| keyword | full | 13/27 | 8/20 | 5/7 | 12 | X-02, X-06 | 0.753 | 0.825 | 0.548 |
| llm | full+llm_router | 23/27 | 16/20 | 7/7 | 4 | | **0.802** | **0.875** | **0.595** |

### 1.4 Items the default pipeline does not fully find in the top 5 [REPORT §2.4]

| id | type | R@5 | gold | route |
|:--|:--|:--|:--|:--|
| S24-03 | simple | 0.00 | 24.501:9.11.3.7 | 23.501+24.501 |
| S24-07 | simple | 0.50 | 24.501:5.5.2.2.1, 24.501:5.5.2.2.2 | 23.501+24.501 |
| S24-10 | simple | 0.00 | 24.501:8.2.6.1 | 24.501 |
| X-01 | cross | 0.00 | 23.501:5.3.2.1, 24.501:5.5.1.2 | 23.501+24.501 |
| X-02 | cross | 0.33 | 23.501:5.6.1, 24.501:6.4.1.2, 24.501:6.4.1.3 | 23.501+24.501 |
| X-06 | cross | 0.33 | 23.501:5.3.3.2.2, 24.501:5.6.1.2.1, 24.501:5.6.1.4.1 | 23.501+24.501 |
| X-07 | cross | 0.50 | 23.501:5.3.2.2.3, 24.501:5.5.2.1 | 23.501+24.501 |

7 of 27 items; 4 of them are cross-spec items (of 7). S24-03 and S24-07 are single-spec questions
the LLM router still sent to both specs.

---

## 2. Citations and refusals (T13, no judge)

**How measured:** a citation is **valid** when the cited section is one of the 6 passages given
to the generator (exact section id); only valid citations count. **Accuracy** = share of the 27
in-corpus items with a valid citation of a gold section (a refusal is a miss); **coverage** =
share of a cross item's gold sections validly cited (mean over the 7 cross items); **refusal acc**
= share of the 3 out-of-corpus items answered with the exact sentence; **false refusal** = share
of in-corpus items refused. `full` here uses the LLM router.

### 2.1 All 30 items, k = 6 passages [REPORT §3.1]

| config | search | rerank | router | extra | validity | any invalid | accuracy | coverage | refusal acc | false refusal | words | citations | invalid |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| **full** | hybrid | ✓ | llm | | **1.000** | **0.000** | 0.778 | 0.476 | **1.000** | 0.074 | 177.040 | 54 | 0 |
| no_hybrid | dense | ✓ | llm | | **1.000** | **0.000** | 0.778 | **0.548** | **1.000** | 0.074 | 163.840 | 56 | 0 |
| no_rerank | hybrid | ✗ | llm | | **1.000** | **0.000** | 0.815 | 0.476 | **1.000** | 0.037 | 149.462 | 51 | 0 |
| no_routing | hybrid | ✓ | none | | **1.000** | **0.000** | 0.778 | 0.333 | **1.000** | 0.074 | 174.120 | 48 | 0 |
| paper_prompt | hybrid | ✓ | llm | paper prompt | **1.000** | **0.000** | 0.815 | 0.476 | 0.000 | **0.000** | 112.367 | 61 | 0 |
| decompose | hybrid | ✓ | llm | decompose | **1.000** | **0.000** | 0.778 | 0.476 | **1.000** | 0.074 | 168.640 | 51 | 0 |
| cap1 | hybrid | ✓ | llm | cap 1 | **1.000** | **0.000** | **0.852** | 0.524 | **1.000** | 0.111 | 159.792 | 58 | 0 |

Slide version (README §8):

| config | citation validity | citation accuracy | cross coverage | ooc exact refusal | false refusals |
|---|---|---|---|---|---|
| **full** | 1.000 | 0.778 | 0.476 | 3/3 | 2/27 |
| no_hybrid | 1.000 | 0.778 | 0.548 | 3/3 | 2/27 |
| no_rerank | 1.000 | 0.815 | 0.476 | 3/3 | 1/27 |
| no_routing | 1.000 | 0.778 | 0.333 | 3/3 | 2/27 |
| paper_prompt (extra) | 1.000 | 0.815 | 0.476 | 0/3 | 0/27 |

### 2.2 Refusals [REPORT §3.2]

| config | ooc refused (exact sentence) | in-corpus refused | false refusals (ids) |
|:--|:--|:--|:--|
| full | 3/3 | 2/27 | S23-06, S24-10 |
| no_hybrid | 3/3 | 2/27 | S23-06, S24-10 |
| no_rerank | 3/3 | 1/27 | S24-10 |
| no_routing | 3/3 | 2/27 | S23-06, S24-10 |
| paper_prompt | 0/3 | 0/27 | |
| decompose | 3/3 | 2/27 | S23-06, S24-10 |
| cap1 | 3/3 | 3/27 | S23-06, S24-10, X-01 |

### 2.3 With / without each component (Δ = full − other; positive = `full` higher) [REPORT §3.3]

| component | compared | Δaccuracy | Δaccuracy cross | Δcoverage | Δvalidity | Δfalse refusal |
|:--|:--|:--|:--|:--|:--|:--|
| hybrid search | full − no_hybrid | +0.000 | +0.000 | -0.071 | +0.000 | +0.000 |
| reranker | full − no_rerank | -0.037 | +0.000 | +0.000 | +0.000 | +0.037 |
| routing | full − no_routing | +0.000 | +0.000 | +0.143 | +0.000 | +0.000 |

(For false refusal, a positive Δ means `full` refuses more, i.e. worse.)

---

## 3. Answer quality: RAGAS, single judge (T14)

**How measured:** RAGAS 0.4.4. **Faithfulness** = share of the answer's claims supported by the
6 passages; **factual correctness F1** = claims of the answer vs claims of the reference answer;
**context recall** = share of the reference answer supported by the passages. Judge
`gemini-3.1-flash-lite`, temperature 0, on the 27 in-corpus answers of each config (the 3
out-of-corpus items are scored by refusal accuracy only). The judge is a different model from the
generator (`gemini-3.5-flash-lite`) but the same family; §3.4 checks it against a non-Gemini judge.

### 3.1 Main table: single judge, 27/27 items per config [REPORT §4.1]

| config | n | faithfulness | factual corr. F1 | context recall | refused | judge (items) |
|:--|:--|:--|:--|:--|:--|:--|
| full | 27/27 | 0.938 | 0.506 | 0.600 | 2 | gemini-3.1-flash-lite 27 |
| no_hybrid | 27/27 | 0.956 | 0.519 | 0.582 | 2 | gemini-3.1-flash-lite 27 |
| no_rerank | 27/27 | 0.948 | 0.529 | 0.596 | 1 | gemini-3.1-flash-lite 27 |

### 3.2 Same judge, per question type [REPORT §4.2]

*answered only* leaves out the in-corpus refusals (a RAGAS faithfulness score of a refusal is
arbitrary: on `full` the judge gave S23-06's refusal 1.0 and S24-10's 0.0).

| config | type | n | faithfulness | factual corr. F1 | context recall |
|:--|:--|:--|:--|:--|:--|
| full | simple | 20 | 0.919 | 0.537 | 0.690 |
| full | cross | 7 | 0.993 | 0.419 | 0.343 |
| full | answered only | 25 | 0.973 | – | – |
| no_hybrid | simple | 20 | 0.970 | 0.560 | 0.640 |
| no_hybrid | cross | 7 | 0.917 | 0.404 | 0.417 |
| no_hybrid | answered only | 25 | 0.953 | – | – |
| no_rerank | simple | 20 | 0.940 | 0.599 | 0.700 |
| no_rerank | cross | 7 | 0.971 | 0.327 | 0.298 |
| no_rerank | answered only | 26 | 0.985 | – | – |

### 3.3 Paired with / without (same items, same judge) [REPORT §4.3]

| component | metric | n | full | without | Δ (full − without) | full better | without better | tie |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| hybrid search | faithfulness | 27 | 0.938 | 0.956 | -0.018 | 7 | 3 | 17 |
| hybrid search | factual corr. F1 | 27 | 0.506 | 0.519 | -0.013 | 7 | 7 | 13 |
| hybrid search | context recall | 27 | 0.600 | 0.582 | +0.018 | 3 | 2 | 22 |
| reranker | faithfulness | 27 | 0.938 | 0.948 | -0.010 | 3 | 4 | 20 |
| reranker | factual corr. F1 | 27 | 0.506 | 0.529 | -0.022 | 9 | 9 | 9 |
| reranker | context recall | 27 | 0.600 | 0.596 | +0.004 | 4 | 3 | 20 |

### 3.4 Judge cross-check on `full` (a non-Gemini judge on the same answers) [REPORT §4.4]

`groq` = `openai/gpt-oss-120b` on Groq; its free daily token quota allowed 17 `full` items (all
simple questions).

| metric | n | gemini-3.1-flash-lite mean | groq mean | mean Δ (groq − gemini) | mean abs Δ | pearson |
|:--|:--|:--|:--|:--|:--|:--|
| faithfulness | 17 | 0.978 | 0.925 | -0.053 | 0.097 | -0.110 |
| factual corr. F1 | 17 | 0.532 | 0.532 | -0.001 | 0.102 | 0.869 |
| context recall | 17 | 0.694 | 0.738 | 0.044 | 0.044 | 0.952 |

Reading: the two judges agree on correctness and context recall (Pearson 0.869 and 0.952, same
F1 mean); on faithfulness both means are high but they disagree item by item. This replaces the
ticket's planned "RAGAS vs RAGChecker" comparison (RAGChecker removed from scope).

### 3.5 Why routing is not in the judged table [REPORT §4, note after §4.4]

The free daily judge quotas ran out before `gemini-3.1-flash-lite` could score `no_routing`
completely; the rest of its items were scored by other models, including the generator itself.
So routing is argued with the judge-free metrics on all items (§1 and §2 above, finding 5 below).

---

## 4. Key takeaways (one claim + its number each) [REPORT §5]

**What works**

1. **Citations are always grounded:** 0 invalid citations among 379 citations in 210 answers
   (7 configs × 30 items); citation validity 1.000 on every config.
2. **The refusal is explicit and exact:** the strict prompt answers 3/3 out-of-corpus questions
   with the exact sentence; the TelcoAI paper prompt 0/3.
3. **Answers stay close to their passages:** RAGAS faithfulness 0.938–0.956 across the three
   single-judge configs; on `full`, 22/27 items score 1.0 and the 25 answered items average 0.973.
4. **The LLM router is the best single change:** exact routes 13/27 → 23/27, recall@5
   0.753 → 0.802, cross recall@10 0.548 → 0.643 (vs the keyword rules); default since 6 Dec.
5. **Routing helps cross-spec questions (judge-free):** keyword routing adds +0.214 cross
   recall@5 (T12); with the LLM router, answers cover +0.143 more of the cross items' gold sections
   (0.476 vs 0.333, T13) at equal citation accuracy (0.778). Cost: −0.050 simple recall@5 with the
   keyword rules (they over-route 12 of 20 single-spec questions).
6. **The reranker is the most useful required retrieval component:** +0.056 recall@5 and +0.070
   MRR overall, +0.137 MRR on simple questions.

**Negative findings (present them as analysis)**

7. **Hybrid search adds +0.000 recall@5 once the reranker is on** (0.753 with and without BM25;
   +0.037 recall@10). It helps only without the reranker (hybrid 0.753 vs dense 0.735). In the
   answers, dense-only has the same citation accuracy (0.778) and a higher cross coverage (0.548
   vs 0.476).
8. **The reranker barely changes the answers:** without it, citation accuracy is 0.815 vs 0.778
   (one item, S23-06, which `full` refuses); its cross MRR is −0.119. On RAGAS, removing hybrid or
   the reranker moves no mean by more than 0.022 (paired, 27 items), less than the mean per-item
   gap between two judges on the same answers (0.102 on F1).
9. **Cross-spec questions are the weak spot:** recall@5 0.595 cross vs 0.875 simple; cross
   coverage 0.476; RAGAS context recall 0.343 cross vs 0.690 simple. X-01, the brief's own
   registration example, has recall@5 0.00; the end-to-end registration call flow is in TS 23.502,
   not in the corpus.
10. **False refusals come from table-heavy sections:** `full` refuses S23-06 (a row of the 5QI
    table, TS 23.501 §5.7.4, split over many chunks; the 5QI 1 row is not among the 6 passages) and
    S24-10 (the information-element table of TS 24.501 §8.2.6.1, never retrieved). Refusing beats
    inventing, but table rows are the main retrieval gap.
11. **Correctness is weaker than faithfulness:** factual correctness F1 0.506 on `full`; 5/27 items
    score 0 (S23-03, S23-06, S24-03, S24-10, X-06), and 4 of them also have context recall 0: when
    the passages lack the reference facts, the answer is faithful but incomplete.

**Extra configs**

12. Decomposition and parent expansion change nothing that matters (recall@5 0.753, same as
    `full`); `cap1` (one chunk per section) gives the best citation accuracy, 0.852, but one more
    false refusal (X-01), so it stays off.

**How to say the negative findings (speaker notes, ≈45 s):** "Three honest results. First,
BM25 adds nothing at recall@5 once the reranker is on: the reranker already recovers what BM25
brings. Second, the reranker clearly improves retrieval, +0.07 MRR, but the generator reads six
passages anyway, so the answers barely move, less than the disagreement between two judges.
Third, cross-spec questions are hard: recall@5 0.595 against 0.875, partly because the full
registration call flow lives in TS 23.502, which is not in our corpus. And our two in-corpus
refusals are both table rows; the system refused rather than invent, which is what the brief
asks."

---

## 5. Suggested charts, with the exact data

### Chart A: recall@5 per config (horizontal bar, sorted) [REPORT §2.1]

Highlight `full+llm_router` (default); draw a dashed reference line at 0.753 (`full`).

| config | R@5 |
|---|---|
| full+llm_router (default) | 0.802 |
| dense+rerank | 0.753 |
| dense+rerank+route | 0.753 |
| hybrid | 0.753 |
| full | 0.753 |
| full+decompose | 0.753 |
| full+parents | 0.753 |
| full+cap1 | 0.753 |
| full+cap1+decompose | 0.753 |
| dense | 0.735 |
| hybrid+rerank | 0.735 |
| hybrid+route | 0.698 |
| dense+route | 0.623 |
| bm25 | 0.593 |

Optional second series (grouped bars, required configs only): R@5 simple vs R@5 cross.

| config | R@5 simple | R@5 cross |
|---|---|---|
| bm25 | 0.725 | 0.214 |
| dense | 0.875 | 0.333 |
| hybrid+rerank (no routing) | 0.875 | 0.333 |
| hybrid+route (no rerank) | 0.775 | 0.476 |
| dense+rerank+route (no hybrid) | 0.825 | 0.548 |
| full (keyword router) | 0.825 | 0.548 |
| full+llm_router (default) | 0.875 | 0.595 |

### Chart B: ablation deltas (diverging bars, one group per component) [REPORT §2.2, §3.3]

Retrieval (T12), Δ = with − without:

| component | ΔR@5 all | ΔR@5 simple | ΔR@5 cross | ΔMRR all |
|---|---|---|---|---|
| hybrid search | +0.000 | +0.000 | +0.000 | -0.003 |
| reranker | +0.056 | +0.050 | +0.071 | +0.070 |
| routing (keyword) | +0.019 | -0.050 | +0.214 | -0.038 |
| LLM router vs keyword | +0.049 | +0.050 | +0.048 | +0.037 |

Answers (T13), Δ = full − without:

| component | Δcitation accuracy | Δcross coverage | Δfalse refusal |
|---|---|---|---|
| hybrid search | +0.000 | -0.071 | +0.000 |
| reranker | -0.037 | +0.000 | +0.037 |
| routing | +0.000 | +0.143 | +0.000 |

Caption: "Routing is the component that matters for cross-spec questions; hybrid and reranker
effects on answers are within one item."

### Chart C: routers compared (grouped bars) [REPORT §2.3]

| router | exact routes (of 27) | R@5 all | R@5 simple | R@5 cross |
|---|---|---|---|---|
| none | – | 0.735 | 0.875 | 0.333 |
| keyword | 13 | 0.753 | 0.825 | 0.548 |
| llm | 23 | 0.802 | 0.875 | 0.595 |

### Chart D: RAGAS, single judge (grouped bars, 3 metrics × 3 configs) [REPORT §4.1]

| config | faithfulness | factual corr. F1 | context recall |
|---|---|---|---|
| full | 0.938 | 0.506 | 0.600 |
| no_hybrid | 0.956 | 0.519 | 0.582 |
| no_rerank | 0.948 | 0.529 | 0.596 |

Caption: "All differences ≤ 0.022, below the 0.102 mean per-item gap between two judges."

### Chart E: simple vs cross, the weak spot (paired bars, `full`) [REPORT §2.3, §4.2]

| metric | simple | cross |
|---|---|---|
| recall@5 (default pipeline) | 0.875 | 0.595 |
| RAGAS context recall | 0.690 | 0.343 |
| RAGAS factual correctness F1 | 0.537 | 0.419 |

### Chart F: judge agreement (replaces the planned RAGAS-vs-RAGChecker scatter) [REPORT §4.4]

Bars of the two judges' means on the same 17 `full` items, with Pearson as a label:

| metric | gemini-3.1-flash-lite | groq gpt-oss-120b | pearson |
|---|---|---|---|
| faithfulness | 0.978 | 0.925 | -0.110 |
| factual corr. F1 | 0.532 | 0.532 | 0.869 |
| context recall | 0.694 | 0.738 | 0.952 |

(A per-item scatter needs the per-item files `results/judges/ragas_gemini-3.1-flash-lite_full.jsonl`
and `results/judges/ragas_groq_full.jsonl`; those per-item values are not in REPORT.md.)

---

## 6. Best and worst answers (with citations)

All four are the stored `full` answers (`results/answers/full.jsonl`); the same answers come
back from the cache in the demo.

**Best: S24-01, the brief's cause #9 example (simple, TS 24.501).** Routed to `24.501`; the
gold Annex A.1 is the top reranked passage; both citations valid; gold cited.

> 5GMM cause #9 means "UE identity cannot be derived by the network". [TS 24.501 §A.1, TS 24.501 §4.4.4.3]
> This 5GMM cause is sent to the UE when the network cannot derive the UE's identity from the
> 5G-GUTI or 5G-S-TMSI due to reasons such as no matching identity or context in the network, or a
> failure to validate the UE's identity caused by an integrity check failure of the received
> message. [TS 24.501 §A.1]

**Good: S23-01, role of the AMF (simple, TS 23.501).** Routed to `23.501`; every one of the
listed AMF functions ends with `[TS 23.501 §6.2.1]`, the gold section; it starts:

> Based on the provided documents, the Access and Mobility Management Function (AMF) includes the
> following functionalities …: Termination of RAN CP interface (N2). [TS 23.501 §6.2.1] ·
> Termination of NAS (N1), NAS ciphering and integrity protection. [TS 23.501 §6.2.1] ·
> Registration management. [TS 23.501 §6.2.1] · …

**Worst (partial): X-01, the brief's registration cross-spec example.** Routed to both specs
(correct); retrieval recall@5 0.00 (neither gold section, `23.501:5.3.2.1` / `24.501:5.5.1.2`, in
the top 5). The passages are about NAS signalling connection establishment and NAS security
(`23.501:5.3.3.3.2`, `24.501:4.4.2.5`). The answer stays faithful: it cites those passages, and
ends by saying what it could not find:

> … The documents do not provide a full step-by-step description of the entire registration
> procedure flow or every specific NAS message that can be exchanged beyond the REGISTRATION
> REQUEST, REGISTRATION ACCEPT, and security mode control messages mentioned above; that missing
> information could not be found in the documents.

Why: the reranker prefers the NAS-security passages, and the end-to-end flow is in TS 23.502
(REPORT finding 9). This is the strict prompt's rule 5 (answer the part you can, name the rest)
working as designed.

**Worst (false refusal): S23-06, 5QI value 1.** Question: resource type, priority, packet delay
budget and error rate of 5QI 1. All 6 passages are chunks of the right section, TS 23.501 §5.7.4
(the standardized 5QI table), but not the chunk with the 5QI 1 row, so the model answers:

> I could not find this information in the documents.

Why: the table is split over many chunks (REPORT finding 10). The refusal is the safe failure
the brief prefers to an invented value, and the fix is a perspective: one chunk per table row.

**Refusal done right: out-of-corpus.** O-01, O-02, O-03 (NR numerology, RRC measurement events,
ambient IoT in Rel-19) all get exactly *I could not find this information in the documents.*
(3/3, REPORT §3.2).

---

## Appendix note (label it clearly if you show it at all)

**Mixed-judge RAGAS rows are not comparable and are not presented.** `no_routing`, `cap1` and
`decompose` were scored by different judge models per item, including `gemini-3.5-flash-lite`,
the generator judging its own answers (self-evaluation, the strongest form of self-preference
bias), and `decompose` is incomplete; `paper_prompt` was not judged. Their numbers are in REPORT
Appendix A for transparency only; they support no conclusion. If a grader asks about routing's
effect on answer quality, the answer is: "measured without a judge: +0.143 cross citation
coverage (T13) and +0.214 cross recall@5 (T12)".
