# 04 · Test set (Jeu de test)

Source material for one slide. File: `backend/evaluation/testset.jsonl`, validated by
`uv run python -m evaluation.testset`. Numbers from `results/REPORT.md` §1 and README §7.

---

## 1. Composition (matches the brief: 28–33 questions)

| Type | Brief requirement | Ours | Ids | Gold sections | Reference answer |
|---|---|---|---|---|---|
| Simple, TS 23.501 | 10 | **10** | S23-01 … S23-10 | 1 per item | yes |
| Simple, TS 24.501 | 10 | **10** | S24-01 … S24-10 | 1–2 per item | yes |
| Cross-spec (both specs) | 5–10 | **7** | X-01 … X-07 | 2–3 per item, from both specs | yes |
| Out of corpus | 3 | **3** | O-01 … O-03 | none | the exact refusal sentence |
| **Total** | 28–33 | **30** | | | |

All questions are in English. The brief's two example questions are in the set verbatim:
S24-01 *"What does cause #9 mean in 5GMM?"* and X-01 *"Describe the registration procedure and
the NAS messages exchanged between the UE and the AMF."*

Retrieval and RAGAS use the **27 in-corpus items** (the 3 out-of-corpus items have no gold
section); refusal metrics use all 30.

**Suggested visual:** a donut or stacked bar: 10 · 10 · 7 · 3, coloured by type, with the brief's
ranges as ghost outlines.

---

## 2. How it was built

1. For each item, the gold section's text was **read in `sections.jsonl` first**, then the
   question was written as a **paraphrase** (not a copy of the heading), so retrieval can't win
   by string matching the title.
2. The **reference answer** is taken from the gold section's text.
3. **Cross-spec items** pair a Stage 2 concept (TS 23.501) with its Stage 3 NAS procedure
   (TS 24.501); each needs gold sections from both specs.
4. **Out-of-corpus items** were checked against the corpus: a regex search of `sections.jsonl`
   (numerology / subcarrier spacing / slots per subframe; RRC events A1–A6 / measObject /
   reportConfig; ambient IoT / energy harvesting / Release 19) found nothing relevant, and the BM25
   top 5 for each is unrelated. They are near-misses on purpose: radio-layer (TS 38.xxx) or
   Release-19 topics that sound like 5G but are not in our two specs.
5. **Validation code** (`evaluation/testset.py`, `RULES`): six rules, each a function with a unit
   test: counts per type (10 + 10 simple, 5–10 cross, 3 out-of-corpus), unique ids, every gold
   section exists in the corpus, cross items have a gold in each spec, out-of-corpus items have no
   gold and the refusal as reference, simple items name one spec and all their golds belong to it.
6. **Review:** the user approved the S23 and S24 batches item by item and the X/O batch as a
   whole.
7. **Overlaps are intended** (same topic, different angle): service request (S24-06 vs X-06),
   de-registration (S24-07 vs X-07), PDU session (S24-08 vs X-02).

---

## 3. Two example items per type

| Id | Question | Gold | Reference answer (shortened) |
|---|---|---|---|
| S23-01 | What are the main responsibilities of the AMF in the 5G core network? | `23.501:6.2.1` | Terminates N2 and NAS (N1) incl. NAS ciphering and integrity protection; registration, connection, reachability and mobility management; transport for SM messages … |
| S23-04 | Between which entities are the N2, N3 and N4 reference points defined? | `23.501:4.2.7` | N2: (R)AN–AMF; N3: (R)AN–UPF; N4: SMF–UPF. |
| S24-01 | What does cause #9 mean in 5GMM? | `24.501:A.1` | Cause #9 "UE identity cannot be derived by the network": no matching identity/context, or identity validation failed (integrity check). |
| S24-02 | What is the default value of timer T3510, in which UE state does it run, and what starts and stops it? | `24.501:10.2` | 15 s; 5GMM-REGISTERED-INITIATED; started by REGISTRATION REQUEST, stopped by REGISTRATION ACCEPT / REJECT. |
| X-01 | Describe the registration procedure and the NAS messages exchanged between the UE and the AMF. | `23.501:5.3.2.1`, `24.501:5.5.1.2` | Stage 2: registration gives access to services; initial registration runs access control (authentication, authorization from UDM subscription data). Stage 3: the UE sends REGISTRATION REQUEST and starts T3510; identification, authentication, security mode control may run; REGISTRATION ACCEPT (+ COMPLETE if a 5G-GUTI was assigned) or REGISTRATION REJECT with a 5GMM cause. |
| X-03 | How does a UE tell the network which network slices it wants when it registers, and how does it learn which slices it is allowed to use? | `23.501:5.15.5.2.1`, `24.501:4.6.2.1` | The UE sends a Requested NSSAI (from its Allowed or Configured NSSAI); the AMF checks it against the subscribed S-NSSAIs and returns the allowed NSSAI in REGISTRATION ACCEPT. |
| O-01 | Which subcarrier spacings do the NR numerologies support, and how many slots does a subframe contain for each of them? | – | *I could not find this information in the documents.* |
| O-03 | Which energy-harvesting device types are defined for ambient IoT in 3GPP Release 19? | – | *I could not find this information in the documents.* |

(Full text of every item: `backend/evaluation/testset.jsonl`.)

---

## 4. The section-match rule (how "found" is measured)

A retrieved section `r` **matches** a gold section `g` if they are in the **same spec** and
`r` is `g` **or a descendant** of `g`:

```
same spec  and  ( r.section == g.section  or  r.section.startswith(g.section + ".") )
```

- Example: gold `24.501:5.5.1.2` (registration procedure for initial registration) is matched by
  a hit on `24.501:5.5.1.2.4` (initial registration initiation).
- A **parent** of the gold does **not** match (too broad to cite); a section in the other spec
  never matches.
- Some gold ids are parents on purpose (`23.501:5.3.2.2`, `23.501:5.6.9.2`,
  `24.501:5.1.3.2.1.2`, `24.501:5.5.1.2`), so any sub-clause counts.
- Hits are first **deduplicated by section id in rank order** (several chunks of one section
  count once). recall@k = share of the item's gold sections found in the first k distinct
  sections, so items with 2–3 golds give fractional recall. MRR@10 = 1 / rank of the first match.
- The same rule defines **citation accuracy** (a validly cited section matches a gold) in T13.

---

## 5. Limitations of the test set (say them before a grader does)

- **Small:** 27 in-corpus items, 7 cross, 3 out-of-corpus. **One item moves citation accuracy by
  0.037 and a cross-only metric by 0.143** (REPORT §6). Most differences between configs are one
  or two items; no significance test was run.
- **Written by the authors:** questions, gold sections and reference answers come from one team
  (with the user's review), not from independent 3GPP experts.
- **Single gold per aspect:** a correct answer citing another valid clause (e.g. a NOTE elsewhere)
  scores as a miss; the descendant rule helps but does not cover siblings or parents.
- **No TS 23.502:** X-01's natural source for the end-to-end registration call flow is TS 23.502,
  outside the corpus, so its golds are the closest clauses in our two specs.
- **No multi-turn, no French, no multi-release items** (bonuses, out of scope).

**Speaker notes (≈30 s):** "Thirty questions, exactly the brief's mix. Every gold section was
read before the question was written, and the questions are paraphrased so that matching the
title isn't enough. It's small: one question is worth 0.037 of citation accuracy, so we read
small differences as ties."
