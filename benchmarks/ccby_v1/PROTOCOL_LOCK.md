# Evidence Aperture — Pre-Test Protocol Lock (`ccby_v1`, 25 Held-Out Reviews)

> **Purpose:** Independent, timestampable pre-registration protocol (suitable for OSF registration prior to unlocking `test_25`). All algorithm code, prompts, facet definitions, blind facet-match codings, evaluation metrics, and decision rules below were **rehearsed end-to-end on `dev_6_probed` (`dev_locked_protocol_rehearsal.json`)** and **frozen BEFORE any of the 25 Test reviews were scored by an LLM, tagged, or ranked**.

---

## 1. Exact Software, Model, & Artifact Lock

- **Unified Runner Script (zero post-lock edits required):** [`experiments/run_locked_protocol.py`](../../experiments/run_locked_protocol.py)
- **Stage-1 Strong Ranker:** `gemini-3.5-flash-lite` (Google Gemini REST API, `temperature=0.0`, `responseMimeType=application/json`, full abstracts `max_abstract_chars=0`, `batch_size=50`, zero missing records enforced)
- **Stage-1 Pass Protocol:** **3 uniform shuffled passes** across every review (Dev-6 already uniform 3-pass; Test-25 = `33,596` records = **`685` requests/pass × 3 = `2,055` requests** over ~4–5 days on Free Tier `500 RPD`, plus `25` 1-request memorization probes). Scored strictly **one pass at a time across all 25 reviews** (`--pass-indices 0`, then `1`, then `2`) so any upstream model update hits every review equally.
  - **Pre-flight cache guard:** `score`, `tag`, and `rank` refuse to start if even 1 pool PMID is missing from `data/ccby_v1_cache/pubmed_records.json` (verified `0` missing across all 31 pools).
  - **Deterministic API content-refusal fallback:** If Gemini safety-filters a prompt/candidate (`promptFeedback.blockReason` or blocked `finishReason`), `score` never crashes with `KeyError` and never lets one refused record poison its 50-record batch: it steps down retries (`10 → 3 → 1`) to isolate offending record(s) one at a time, retries the isolated PMID with **title-only** (`ABSTRACT:[omitted due to API content filter]`), and if title-only is also refused assigns deterministic score **`0`**, permanently logging every fallback PMID/stage/reason into `content_blocked_fallbacks` inside `<review_id>.scores.json.gz`. Hard quota errors (`HTTP 429` daily limit / `HTTP 403`) always abort immediately without fallback.
  - **Locked 2-pass uniform fallback:** If Free-Tier quota policy or upstream model version changes mid-run *before* labels are joined (including if Pass 3 is only partly done), first run `python experiments/run_locked_protocol.py score --split test_25 --unlock-test --n-passes 2` (makes **zero API calls**, cleanly rewriting every `.scores.json.gz` from cached Passes 0 & 1 to uniform `n_passes_completed = 2`), then run `tag --split test_25 --unlock-test --min-passes 2` and log the fallback explicitly. Never mix pass counts across reviews.
- **Local Facet Tagger & Exploratory Clinical Propositionalizer:** `mlx-community/Llama-3.1-8B-Instruct-4bit` (`temperature=0.0`, `top_p=0.95`, offline `HF_HUB_OFFLINE=1`), run on Stage-1 top-200 records (`+60` stratified background sample for blind clinical propositionalization).
- **Dense Multi-Query Comparator:** `ncbi/MedCPT-Query-Encoder` + `ncbi/MedCPT-Article-Encoder` (`local_files_only=True`).
- **Random Seeds:** `20` deterministic fixed seeds (`42..61`) averaged within each review before paired across-review inference.
- **Software Environment (Rehearsed & Frozen):**
  - `python==3.12.9`, `numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.7.2`, `pandas==3.1.2`, `pysubgroup==2.0.0`, `torch==2.16.0`, `transformers==5.27.1`, `mlx-lm==0.32.2`

### Cryptographic SHA-256 Lock Table

| Artifact / Prompt | Full SHA-256 |
| :--- | :--- |
| `FROZEN_SCREEN_PROMPT` (Title + PICOS) | `3dd087d8d572350f7285acced9d667d5e3542ffad440ef0033919718f3c05df0` |
| `FROZEN_MEM_PROMPT` (Title-only memorization audit) | `b474681001a3a436620cac4a8e4f0e1af2a97f93b2bea77eb4650f30c3dfcc98` |
| `BATCH_DECLARED_TAG_PROMPT` (Local `Llama-3.1-8B`) | `24c548ac0dfa2c583a97d44dca650f62525fefeb3c6fb306ea57d9aff2ed81bf` |
| `CLINICAL_PROPOSITION_PROMPT` (Scrubbed 9-col) | `232fcd9c1d809065e511610a4d4df41097e98f73b1795f0f493670e216179d9a` |
| `BATCH_PROPOSITION_PROMPT` (Scrubbed 9-col batch) | `cd348486f43c107ff2ec0fa7647171c0c83e78ce99a4d8fa5272f4dd166897ce` |
| `benchmarks/ccby_v1/manifest.json` | `81932e1255af3f7862b9d4990a273f7aa9b2e997f59b185bf6549227ae8f7ee6` |
| `benchmarks/ccby_v1/honest_declared_facets.json` | `bc65bc655252987da47493f9103de0c534f2b5db9b4f5ac554789f7eea1ccab1` |
| `benchmarks/ccby_v1/honest_facets_provenance.json` | `57e4c0b59c105cfa90f788c52b81dce618f5d2b48f9cc247bc4bc27abcf46861` |
| `benchmarks/ccby_v1/facet_match_coding.json` | `8ae6cbd6313ccc071db372cea5652c0abb1786dd6819611a9cec82620735147c` |
| Dev-6 Dress Rehearsal Frozen Rankings (`dev_locked_rankings.json.gz`) | `1b7fbe20d965d782488d65979ad177aab7898a972e317bea52c3200fe4252389` |

*(The exact git commit SHA and tag `v1.3-pre-test-lock` are recorded on the release tag immediately after committing this file.)*

---

## 2. Exact Frozen Stage-1 Screening Prompt & Disclosure

Every strong-ranker method shares the **exact same frozen Stage-1 scores** generated by `FROZEN_SCREEN_PROMPT` in [`experiments/run_llm_ranker.py`](../../experiments/run_llm_ranker.py):

```text
ZERO-SHOT TITLE/ABSTRACT SCREENING FOR A RAPID SYSTEMATIC REVIEW.
Score every record below from 0 to 100 based strictly on the protocol eligibility criteria.

PROTOCOL ELIGIBILITY CRITERIA:
Title: {title}
Population: {population}
Intervention: {intervention}
Comparator: {comparator}
Outcomes: {outcome}
Study Design: {study_design}

SCORING RUBRIC (integer 0 to 100):
- 85-100: Clearly meets ALL PICOS criteria and study design.
- 55-84: Plausible or partially ambiguous abstract that warrants full-text inspection.
- 20-54: Tangentially related (wrong comparator, single-arm, protocol-only, secondary review, or wrong population).
- 0-19: Clearly irrelevant.

Return strictly valid JSON: {"scores": [{"pmid": "<id>", "score": <int 0-100>}, ...]}
covering EVERY ONE of the {n_records} records below:

{records_block}
```

**Explicit Prompt & Facet Disclosures:**
1. **Stage-1 PICOS criteria disclosure:** The `protocol` fields (`population`, `intervention`, `comparator`, `outcome`, `study_design`) in `manifest.json` were extracted from the finished CC-BY-4.0 reviews and explicitly name primary-axis strata in **22 / 31** reviews (**17 / 25** Test reviews; logged in `manifest.json["reviews"][i]["protocol_disclosure"]`). Because `stage1_alone`, turn-taking, `xQuAD`, and `declared_aperture_holder` all receive the **exact same Stage-1 scores**, this gives no unfair advantage to Aperture (if anything, it makes `stage1_alone` a stronger comparator).
2. **Blind honest facets provenance:** [`honest_declared_facets.json`](honest_declared_facets.json) was authored by a zero-context subagent shown **strictly** the verbatim CC-BY-4.0 review titles and Background/Objective excerpts committed in [`honest_facets_provenance.json`](honest_facets_provenance.json) (zero primary-study abstracts, zero `manifest.json` strata or trial lists).
3. **Independent blind facet-match coding:** [`facet_match_coding.json`](facet_match_coding.json) was coded by a separate zero-context subagent strictly from axis/facet labels BEFORE any Test scoring (`15` matching vs `10` orthogonal on Test-25; `4` matching vs `7` orthogonal on Test-11; `3` vs `3` on Dev-6). `honest_declared_facets.json` was **never edited** after coding.
4. **Split transparency:** Of the `25` Test reviews, `14` (`test_14_unseen_by_llm`) have previously published TF-IDF baseline results and appeared in the Gemini title-recognition probe; **`11` (`test_2026_untouched`)** have zero prior ranker runs of any kind and are reported both within Test-25 and as a dedicated subset.

---

## 3. Locked Method Roles

### A. Confirmatory Pure-Static 2×2 (Zero Human Feedback)
- **Strong Stage-1 LLM Arm (`gemini-3.5-flash-lite`, 3 uniform passes, `Llama-3.1-8B` top-200 tags):**
  1. `stage1_alone` — **Main comparator**.
  2. `declared_aperture_holder` (honest facets) — **PRIMARY CONFIRMATORY CANDIDATE** (sole method eligible to trigger a Go).
  3. `declared_turn_taking_plus_gen` & `declared_turn_taking_facets_only` (honest facets) — **Named simple rivals** (both tested in the Turn-Taking recommendation clause).
  4. `declared_xquad` (honest facets, calibrated `lam=0.5`, `coverage_decay=0.5`) — **Named IR diversification comparator** (repaired so high LLM scores genuinely diversify).
  5. `declared_per_facet_medcpt_rr` & `declared_aperture_andcg` — Secondary comparators.
- **Mandatory Negative Controls & True Upper Bounds:**
  6. `declared_aperture_id_shuffled` — Preserves the **exact set of tagged papers and 5-point Stage-1 score bands**, shuffling ONLY facet identities among tagged records. Required to prove that *facet identity* (not merely preferring tagged records) drives any gain.
  7. `declared_aperture_any_tag` — Collapses all facets into a single binary `"has any tag"` facet.
  8. `declared_aperture_full_shuffled` — Reference control shuffling tags across the entire top-200.
  9. `declared_aperture_published_llm_tagged` (+ turn-taking / xQuAD variants) — Published strata names tagged by the same `Llama-3.1-8B` model (measures axis-naming gain under noisy 8B tagging).
  10. `declared_aperture_correct_tags_bound` (+ turn-taking variant) — Exact ground-truth strata on relevant papers + LLM tags on irrelevant papers (true tag-error-free upper bound).
- **Clean Static Weak-Ranker Arm (Title-only TF-IDF + pure lexical facet matching, zero LLM leakage):**
  11. `tfidf_alone` vs `tfidf_lex_aperture_holder`, `tfidf_lex_turn_taking_plus_gen`, `tfidf_per_facet_rr`.

### B. Secondary Interactive Arms (Never Mixed into Confirmatory Static 2×2)
- `active_tfidf_greedy` vs `active_tfidf_aperture` — Renamed from `asreview_tfidf_*` (does not invoke the ASReview package). Initialized from **20 fair random starts of `1` relevant + `5` irrelevant seed papers** (identical seeds per run, seeds excluded from recall denominators), updating L2 logistic regression after every paper.
- `click_yield_aperture_honest` — Frozen Stage-1 LLM scores + human clicks used strictly for hit credit and Empirical-Bayes yield throttling.

### C. Exploratory Blind DSSD Arm (Zero Say in Go/No-Go)
Included per author decision so the original blind DSSD lineage finishes with a clean Test-25 empirical reading (`\$0` extra Gemini quota; runs on local MLX 9-column clinical propositionalization):
- Zero-feedback: `ea_soft_holder_0fb` vs `pysubgroup_dssd_rr_0fb`.
- Online active (per-paper cadence): `active_greedy` vs `active_pysubgroup_dssd` (official `pysubgroup` 2.0.0) vs **`active_ea_soft_holder`** (single locked exploratory blind candidate).

---

## 4. Locked Metrics, Decision Rules, & Pre-Registered Moderators

All inference treats the **review** ($N = 25$) as the independent unit: average across 20 seeds within each review, then compute paired two-sided 95% $t$-confidence intervals across reviews.

1. **Primary Outcome (`AvgK Sub >=3`):** Trial-level mean stratum recall over published strata with $\ge 3$ in-pool trials, averaged over $K \in \{25, 50, 100\}$.
2. **Safeguard Outcome (`AvgK Trial`):** Overall post-seed trial recall averaged over $K \in \{25, 50, 100\}$.
3. **Locked 3-Outcome Primary Rule (`declared_aperture_holder` minus `stage1_alone`):**

| Verdict | Exact Condition on Paired 95% $t$-CI Across 25 Test Reviews |
| :--- | :--- |
| **`GO`** | Primary CI lower bound $> 0$, Primary mean $\ge +5.0$ pts, **and** Trial Recall CI lower bound $> -5.0$ pts |
| **`NO_WORTHWHILE_GAIN`** | Primary CI upper bound $< +5.0$ pts (rules out a 5-point gain) |
| **`INCONCLUSIVE`** | All other cases |

4. **Lead Secondary Pre-Registered Hypothesis (`Early Breadth`, cannot trigger `GO`):**
   - **Definition:** Share of **all** published in-pool strata (including 1–2 trial rare strata) with $\ge 1$ trial found, averaged over $K \in \{5, 10, 15, 20\}$ (directly matching tight rapid-review cutoffs and ~20-paper AI Deep Research context windows).
   - **Strict attribution clause:** Discovered post-hoc on Dev-6 (`+5.3 pts [+0.95, +9.69]` uniform 3-pass); therefore treated strictly as a hypothesis to test on Test-25. Claim that declared facets drive Early Breadth **only if** `declared_aperture_holder` beats **both** `stage1_alone` AND `declared_aperture_id_shuffled` with 95% CI lower bound $> 0$.
5. **Turn-Taking Recommendation Clause:**
   - Recommend `declared_aperture_holder` over plain turn-taking **only if** the paired 95% CI lower bound for Aperture minus `declared_turn_taking_plus_gen` **AND** Aperture minus `declared_turn_taking_facets_only` are **both $> 0$** on either Primary (`AvgK Sub >=3`) or Lead Secondary (`Early Breadth`). Otherwise recommend plain turn-taking as the simpler method.
6. **Descriptive-Only Metrics:** `rU_aNDCG` ($\ge 3$ and All), `rU_temp`, `K=25 Worst >=3`, and `SmMiss25` (1–2 trial small strata missed at $K=25$; strictly descriptive because Test-25 contains only `7` small strata across `6` reviews and `1` in Test-11).
7. **Pre-Registered Moderator Hypotheses (Populated by Test-25):**
   - `facet_match_true` ($n=15$) vs `facet_match_false` ($n=10$) — from locked `facet_match_coding.json`.
   - `rebal_ge_8pts` ($n=8$) — reviews with $\ge 8$ pts structural rebalancing headroom at 70% trial recall.
   - `pre_specified` ($n=5$) — reviews with formal pre-specified subgroup axes.
   - `test_2026_untouched` ($n=11$) — strictly untouched 2026 post-cutoff reviews (`4` facet-match, `7` orthogonal).
   - `mem_unfamiliar` — excluding any review where the title-only memorization probe reports familiarity.

---

## 5. Dev-6 Uniform 3-Pass Dress Rehearsal Summary (`N=6`, 20 Seeds)

Executed via `run_locked_protocol.py` (`score` → `tag` → `rank` → `evaluate`, all 28 SHA-256 lock hashes verified):
- **Primary (`AvgK Sub >=3`):** `stage1_alone` = `70.7%` vs `declared_aperture_holder` = `71.0%` (**`+0.3 pts [-4.2, +4.8]`** → **`NO_WORTHWHILE_GAIN`** on Dev-6). Controls: `id_shuffled` = `70.9%`, `any_tag` = `71.7%`, `published_llm_tagged` = `71.4%`, **`correct_tags_bound` = `75.9%` (`+5.3 pts`)**.
- **Early Breadth (`K=5,10,15,20`):** `stage1_alone` = `73.1%` vs `declared_aperture_holder` = **`78.5%` (`+5.3 pts [+0.95, +9.69]`, up in `5/6`)** vs `declared_xquad` = `77.5%` (`+4.4 [+0.5, +8.2]`) vs `turn_taking_facets_only` = `76.4%` vs `turn_taking_plus_gen` = `75.3%` vs `id_shuffled` = `74.8%` (`Ap - id_shuf = +3.63 [-1.32, +8.57]`) vs `any_tag` = `73.5%` vs `correct_tags_bound` = `88.5%`.
- **Turn-Taking Clause on Dev-6:** `recommend_aperture_over_turn_taking = False` (beats `turn_taking_plus_gen` on Early Breadth `[+0.7, +5.6]` but CI vs `turn_taking_facets_only` spans zero `[-1.0, +5.2]`).

---

## 6. Exact Single-Shot Test-25 Runbook (Run Only After Tag + Timestamp)

```bash
# 1. Score all 25 Test reviews ONE PASS AT A TIME (~685 reqs/pass; 500 RPD Free Tier -> ~4-5 days total)
python experiments/run_locked_protocol.py score --split test_25 --unlock-test --pass-indices 0 --rpm 12 --workers 2
python experiments/run_locked_protocol.py score --split test_25 --unlock-test --pass-indices 1 --rpm 12 --workers 2
python experiments/run_locked_protocol.py score --split test_25 --unlock-test --pass-indices 2 --rpm 12 --workers 2

# (Locked 2-pass fallback ONLY if Pass 3 cannot finish before quota/model change; makes ZERO API calls:)
# python experiments/run_locked_protocol.py score --split test_25 --unlock-test --n-passes 2
# HF_HUB_OFFLINE=1 python experiments/run_locked_protocol.py tag --split test_25 --unlock-test --min-passes 2 --with-blind-dssd

# 2. Local MLX top-200 facet tagging + exploratory 9-col clinical propositionalization (zero labels read)
HF_HUB_OFFLINE=1 python experiments/run_locked_protocol.py tag --split test_25 --unlock-test --min-passes 3 --with-blind-dssd

# 3. Build ALL zero-label static rankings + lock manifest & COMMIT HASHES BEFORE JOINING LABELS
python experiments/run_locked_protocol.py rank --split test_25 --unlock-test --with-blind-dssd
git add benchmarks/ccby_v1/test25_* && git commit -m "Freeze Test-25 scores, tags, zero-label rankings, and SHA-256 lock manifest"

# 4. Single-shot final label join — run ONCE and publish whatever comes out
python experiments/run_locked_protocol.py evaluate --split test_25 --unlock-test
```

*Rerun policy:* Rerun a step **only** for a crash, network interruption, or missing records (never because of an evaluation outcome), and log every rerun in the Test-25 release notes.

---

## 7. Complete 31-Review Locked Pool Hash & Coding Table

| Review ID | Eval Split | Pool $N$ | Primary Axis | Pre-Spec | Blind Facet Match | Rebal Headroom@70% | Pool SHA-256 (16) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| `CD013696_PMC9009295` | `test_14_unseen_by_llm` | 838 | `intervention_modality` | False | True | 6.2% | `f551968da2f7c8b8` |
| `CD015207_PMC9363242` | `test_14_unseen_by_llm` | 2416 | `region` | False | False | 6.9% | `5d78be8e8003d59d` |
| `CD014884_PMC9875364` | `test_14_unseen_by_llm` | 1362 | `geographic_region` | False | False | 14.4% | `bd7b774e440137c9` |
| `CD013649_PMC9936832` | `test_14_unseen_by_llm` | 2077 | `drug_route_class` | False | True | 7.3% | `a1cb9b764df17be2` |
| `CD013854_PMC10162698` | `test_14_unseen_by_llm` | 808 | `delivery_mode` | False | True | 7.8% | `fbc2fb009220ee48` |
| `CD014821_PMC10164701` | `test_14_unseen_by_llm` | 277 | `telehealth_modality` | False | True | 5.0% | `3f7aeadeae94156c` |
| `CD004065_PMC10358040` | `test_14_unseen_by_llm` | 1207 | `intervention_class` | False | True | 14.8% | `427633a8e7082e8a` |
| `CD013456_PMC10552071` | `test_14_unseen_by_llm` | 3476 | `intervention_category` | True | True | 11.0% | `6881e5bdafb36197` |
| `CD012623_PMC10658649` | `test_14_unseen_by_llm` | 5160 | `comparator_design` | False | True | 0.0% | `a6b14cc2db2003c9` |
| `CD015443_PMC11384553` | `dev_6_probed` | 3046 | `drug_class` | False | True | 11.0% | `8db50a5a61182beb` |
| `CD015364_PMC12640750` | `dev_6_probed` | 3560 | `vaccine_arm` | False | True | 18.0% | `5a38ff3382823b25` |
| `PMC12940067` | `test_14_unseen_by_llm` | 590 | `vr_modality` | False | True | 12.1% | `d653e993f97a296c` |
| `PMC13833929` | `test_14_unseen_by_llm` | 1834 | `comparator_class` | True | False | 13.3% | `1458464c675f36ab` |
| `PMC13565839` | `test_14_unseen_by_llm` | 431 | `laser_type` | False | True | 10.0% | `f25796be990693fe` |
| `PMC13567361` | `dev_6_probed` | 341 | `age_group` | False | False | 0.0% | `8b665033be5d0509` |
| `PMC13668546` | `test_14_unseen_by_llm` | 1404 | `intervention_category` | True | True | 0.0% | `e3c9c747e5ae3f59` |
| `PMC13765097` | `dev_6_probed` | 454 | `bioactive_compound` | False | True | 8.1% | `ea2166f8e707d117` |
| `PMC13739964` | `dev_6_probed` | 286 | `study_design` | True | False | 16.0% | `61ecc36a4d82c90a` |
| `PMC13812938` | `test_14_unseen_by_llm` | 1430 | `exercise_modality` | False | True | 10.6% | `43934d718c1f0b09` |
| `PMC13853989` | `dev_6_probed` | 2313 | `country` | True | False | 0.0% | `272a39ddab0adb21` |
| `PMC13233350` | `test_2026_untouched` | 1110 | `progression_outcome` | False | False | 2.2% | `f76cccf9b4195035` |
| `PMC13793176` | `test_2026_untouched` | 1146 | `administration_route` | False | True | 6.9% | `e09b6da312433223` |
| `PMC13806644` | `test_2026_untouched` | 1002 | `intervention_duration` | False | False | 1.4% | `84bd334d43efd3a0` |
| `PMC13259657` | `test_2026_untouched` | 1422 | `age_group` | False | False | 5.0% | `49930a772704e0c0` |
| `PMC13512540` | `test_2026_untouched` | 1423 | `followup_duration` | False | False | 5.0% | `79fe1367aaaa8bcc` |
| `PMC13846325` | `test_2026_untouched` | 385 | `hf_phenotype` | True | True | 1.4% | `a19be26134e6df7a` |
| `PMC13358839` | `test_2026_untouched` | 482 | `comparator_type` | False | True | 3.3% | `58105b31332f3bcd` |
| `PMC13281054` | `test_2026_untouched` | 1848 | `art_modality` | False | True | 10.0% | `be681c175e2bcbcc` |
| `PMC13215817` | `test_2026_untouched` | 945 | `intervention_duration` | False | False | 2.7% | `10ef59375a776a2e` |
| `PMC13610895` | `test_2026_untouched` | 264 | `pcab_agent` | False | False | 5.0% | `841717ae2b9cd004` |
| `PMC13817145` | `test_2026_untouched` | 259 | `weekly_frequency` | True | False | 0.0% | `1d187bdf7067f174` |
