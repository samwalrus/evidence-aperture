# `ccby_v1`: 20-Review Strictly CC-BY-4.0 Clinical Evidence-Strata Rapid-Review Benchmark (`v1.1-xml-audited`, Candidate Under Audit)

A **20-review**, **strictly `CC-BY-4.0`**, PMC-native rapid-review screening benchmark — **10 pre-cutoff (2022–2024 Cochrane)** and **10 post-cutoff (2025–2026 Cochrane + peer-reviewed non-Cureus journals)** — spanning **33,310 PubMed pool records**, **496 PubMed-pool trials** (`496 / 540` PubMed-indexed = `91.9%`; `496 / 583` all included trials = `85.1%`, range `63.2%–100.0%`), and **677 / 677 XML-verified trial–paper links** (`0` unverified links via `experiments/verify_ccby_against_xml.py`).

> **Status (`v1.1-xml-audited`, candidate under audit — not yet locked for Go/No-Go):** All 20 source articles, trial–PMID links, subgroup labels, and search date windows were audited and repaired against the source Europe PMC JATS XMLs after Round 4 peer review. The **6 reviews already probed with single-pass `flash_lite`** are designated as **`dev_6_probed`**; the remaining **14 reviews (`test_14_unseen_by_llm`)** have never been scored by an LLM (TF-IDF diagnostics were run on all 20). Before locking the single-shot 2×2 Go/No-Go evaluation, we plan to expand Test with **10–12 additional strictly `CC-BY-4.0` 2026 reviews** so the post-cutoff split has adequate statistical power.

## Why This Benchmark Exists & Key Caveats

Existing screening datasets omit critical elements of clinical rapid-review evaluation:
- **SYNERGY+** supplies realistic candidate pools, but lacks published clinical evidence strata and meta-analytic precision weights (bibliographic features only).
- **CLEF TAR 2019 Intervention** links to 38 Cochrane reviews, but an audit of all 38 found **`0 / 38` strictly `CC-BY`** (`2 / 38` `CC-BY-NC`, `36 / 38` copyrighted Wiley/Cochrane archive), preventing open redistribution of Cochrane's subgroup/effect tables without permission — and all 38 date from 2013–2019.
- **MS²** averages ~16 candidate studies per review (no binding screening budget).

### Quality, Legal, & Methodological Gates (`tests/test_benchmark.py` & `experiments/verify_ccby_against_xml.py`)
1. **Strictly `CC-BY-4.0` only:** verified in every review's Europe PMC JATS XML `<license>` metadata (zero `CC-BY-NC`, zero copyrighted Cochrane tables).
2. **Zero redistributed abstract text:** `manifest.json`, `pools/*.pmids.txt.gz`, and `dev_flash_lite_scores/*.scores.json.gz` store only factual bibliographic identifiers (PMIDs, PMCIDs, DOIs), CC-BY protocol PICOS criteria, CC-BY published evidence strata, and PMID-only numeric scores. Titles/abstracts are fetched locally from NCBI E-utilities into gitignored `data/` via standalone `experiments/fetch_ccby_pilot_abstracts.py`.
3. **Reconstructed PubMed candidate pools:** reconstructed from each review's published MEDLINE/PubMed strategy with exact search date windows matching the article Methods (`277 <= N <= 5,160`).
4. **XML-verified trial-level deduplication:** every in-pool trial–PMID link is verified directly against that specific study's reference list in the source JATS XML (`677 / 677` verified, `0` unverified). Both PubMed-indexed recovery (`81.2%–100.0%`, overall `496/540 = 91.9%`) and all-included-trial recovery (`63.2%–100.0%`, overall `496/583 = 85.1%`) are reported explicitly.
5. **Published evidence strata (transparently typed):** every review's primary axis has **`>= 2` strata with `>= 3` in-pool trials** (1–2 trial small strata tracked separately). Each axis is tagged with its exact `axis_type`, `pre_specified` flag, interaction statistic (where published), and verbatim `source_sentence` from the XML:
   - **3 formal pre-specified clinical subgroup analyses with interaction tests:** `CD013456` ($\chi^2=27.45, \text{df}=2, P<0.001$), `PMC13833929` ($Q=20.95, \text{df}=7, P=0.004$), `PMC13853989` ($Q=6.55, \text{df}=1, p=0.011$).
   - **3 exploratory subgroup analyses:** `CD014884` (geographic distribution, $P=0.17$), `PMC13567361` (age $<6$ vs $\ge 6$ yr, $Q_M=4.27, p=0.039$, labeled exploratory/hypothesis-generating by authors), `PMC13668546` (a priori exploratory Bayesian subgroup by intervention category).
   - **3 published subgroup analyses without between-group $Q$ reported:** `PMC12940067` (IVR vs NIVR, Figure 5), `PMC13565839` (ThuLEP vs ThuFLEP), `PMC13812938` (4 exercise modalities, Figures 3–6).
   - **1 pre-specified methodological stratification:** `PMC13739964` (study design: RCT vs prospective vs retrospective cohort; the review's only exact XML 2×2 outcome synthesis dataset so far).
   - **10 comparison / treatment-arm evidence strata:** `CD013696`, `CD015207`, `CD013649`, `CD013854`, `CD014821`, `CD004065`, `CD012623`, `CD015443`, `CD015364`, `PMC13765097`.
6. **Important confounds & disclosures recorded in `manifest.json`:**
   - **Cochrane vs non-Cochrane confound:** `pre_cutoff` is `10/10` Cochrane (median $N=1,720$), whereas `post_cutoff` is `1` Cochrane + `9` non-Cochrane journals (median $N=997$). Percentage-budget differences between `pre_cutoff` and `post_cutoff` reflect pool size and journal style, not memorization (at fixed $K=50$, TF-IDF `sub_ge3` is `55.3%` pre vs `50.2%` post).
   - **Protocol text disclosure (`protocol_disclosure`):** Protocol PICOS strings were extracted from the finished reviews and explicitly name primary-axis values in `16 / 20` reviews. Any facet extractor shown that text is therefore using **declared facets shared across all methods**, not blind discovery.
   - **Effect data:** Only `1 / 20` reviews (`PMC13739964`) currently carries extracted study-level 2×2 outcome data; this v1.1 release is a screening-recall benchmark, not yet an effect-bias benchmark.

## Complete 20-Review Inventory (`v1.1-xml-audited`)

| # | Review ID | Journal (Date) | Temporal / Eval Split | Pool $N$ | Trials: In-Pool / PubMed / All | Distinct Papers (Links) | Primary Published Evidence Stratum (`axis_type`; In-Pool Trial Counts) |
|---:|---|---|---|---:|---|---:|---|
| 1 | [`CD013696_PMC9009295`](https://europepmc.org/article/PMC/PMC9009295) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/35420700/)) | *Cochrane* (2022-04) | `pre` / `Test-14` | 838 | **18 / 18** (100%) · 18/21 all (85.7%) | 31 (32) | `intervention_modality` (`comparison`): `acceptance_commitment_therapy` (6), `distress_tolerance` (2), `mindfulness_training` (7), `yoga` (3) |
| 2 | [`CD015207_PMC9363242`](https://europepmc.org/article/PMC/PMC9363242) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/35944931/)) | *Cochrane* (2022-08) | `pre` / `Test-14` | 2,416 | **20 / 24** (83.3%) · 20/26 all (76.9%) | 37 (37) | `region` (`comparison`): `asia` (13), `europe_americas` (7) |
| 3 | [`CD014884_PMC9875364`](https://europepmc.org/article/PMC/PMC9875364) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/36695415/)) | *Cochrane* (2023-01) | `pre` / `Test-14` | 1,362 | **24 / 27** (88.9%) · 24/31 all (77.4%) | 24 (30) | `geographic_region` (`exploratory`, $P=0.17$): `china_korea` (4), `japan` (15), `north_america` (5) |
| 4 | [`CD013649_PMC9936832`](https://europepmc.org/article/PMC/PMC9936832) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/36800489/)) | *Cochrane* (2023-02) | `pre` / `Test-14` | 2,077 | **17 / 19** (89.5%) · 17/22 all (77.3%) | 18 (18) | `drug_route_class` (`comparison`): `systemic_hemostatic_drug` (6), `topical_sealant_hemostat` (11) |
| 5 | [`CD013854_PMC10162698`](https://europepmc.org/article/PMC/PMC10162698) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/37172140/)) | *Cochrane* (2023-05) | `pre` / `Test-14` | 808 | **12 / 12** (100%) · 12/14 all (85.7%) | 17 (17) | `delivery_mode` (`comparison`): `digital_web_mobile` (3), `face_to_face_seminar` (6), `print_booklet_guide` (3) |
| 6 | [`CD014821_PMC10164701`](https://europepmc.org/article/PMC/PMC10164701) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/37140025/)) | *Cochrane* (2023-05) | `pre` / `Test-14` | 277 | **12 / 12** (100%) · 12/19 all (63.2%) | 24 (24) | `telehealth_modality` (`comparison`): `mobile_app` (4), `telephone` (2), `web_based_portal` (6) |
| 7 | [`CD004065_PMC10358040`](https://europepmc.org/article/PMC/PMC10358040) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/37470293/)) | *Cochrane* (2023-07) | `pre` / `Test-14` | 1,207 | **36 / 36** (100%) · 36/41 all (87.8%) | 48 (49) | `intervention_class` (`comparison`): `biologics` (9), `corticosteroids` (22), `dietary_or_immunotherapy` (2), `other_pharmacologic` (3) |
| 8 | [`CD013456_PMC10552071`](https://europepmc.org/article/PMC/PMC10552071) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/37795783/)) | *Cochrane* (2023-10) | `pre` / `Test-14` | 3,476 | **26 / 32** (81.2%) · 26/36 all (72.2%) | 53 (53) | `intervention_category` (`formal_pre_specified`, $P<0.001$): `behavioural_therapy` (5), `cbt` (14), `other_psychosocial_low_intensity` (7) |
| 9 | [`CD012623_PMC10658649`](https://europepmc.org/article/PMC/PMC10658649) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/37982428/)) | *Cochrane* (2023-11) | `pre` / `Test-14` | 5,160 | **9 / 9** (100%) · 9/10 all (90.0%) | 12 (12) | `comparator_design` (`comparison`): `active_combo_or_biosimilar` (4), `placebo_controlled` (5) |
| 10 | [`CD015443_PMC11384553`](https://europepmc.org/article/PMC/PMC11384553) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/39254048/)) | *Cochrane* (2024-09) | `pre` / **`Dev-6`** | 3,046 | **22 / 22** (100%) · 22/23 all (95.7%) | 27 (27) | `drug_class` (`comparison`): `anti_cd20` (4), `cytotoxic_immunosuppressant` (3), `glatiramer_acetate` (2), `interferon_beta` (7), `ivig` (2), `other_immunomodulator` (2), `s1p_modulator` (2) |
| 11 | [`CD015364_PMC12640750`](https://europepmc.org/article/PMC/PMC12640750) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/41276263/)) | *Cochrane* (2025-11) | `post` / **`Dev-6`** | 3,560 | **61 / 61** (100%) · 61/63 all (96.8%) | 137 (139) | `vaccine_arm` (`comparison`): `2v_cervarix` (25), `2v_vs_4v` (5), `2v_vs_9v` (3), `4v_gardasil` (20), `4v_vs_9v` (4), `9v_gardasil9` (1), `cecolin_2v` (3) |
| 12 | [`PMC12940067`](https://europepmc.org/article/PMC/PMC12940067) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/41749634/)) | *Children* (2026-02) | `post` / `Test-14` | 590 | **17 / 19** (89.5%) · 17/21 all (81.0%) | 17 (17) | `vr_modality` (`published_subgroup`): `IVR` (3), `NIVR` (14) |
| 13 | [`PMC13833929`](https://europepmc.org/article/PMC/PMC13833929) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42578995/)) | *Naunyn-Schmiedeberg's* (2026-08) | `post` / `Test-14` | 1,834 | **38 / 38** (100%) · 38/38 all (100%) | 38 (38) | `comparator_class` (`formal_pre_specified`, $P=0.004$): `alpha_agonist` (3), `beta_blocker` (12), `carbonic_anhydrase_inhibitor` (4), `laser_alt` (2), `placebo_or_no_tx` (6), `prostaglandin_analog` (9), `surgical_no_tx` (2) |
| 14 | [`PMC13565839`](https://europepmc.org/article/PMC/PMC13565839) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42739665/)) | *J Clin Med* (2026-08) | `post` / `Test-14` | 431 | **8 / 8** (100%) · 8/8 all (100%) | 8 (8) | `laser_type` (`published_subgroup`): `ThuFLEP` (3), `ThuLEP` (5) |
| 15 | [`PMC13567361`](https://europepmc.org/article/PMC/PMC13567361) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42738993/)) | *Nutrients* (2026-08) | `post` / **`Dev-6`** | 341 | **9 / 10** (90.0%) · 9/11 all (81.8%) | 9 (9) | `age_group` (`exploratory`, $p=0.039$): `preschool_lt_6yr` (5), `school_age_ge_6yr` (4) |
| 16 | [`PMC13668546`](https://europepmc.org/article/PMC/PMC13668546) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42889001/)) | *Frontiers Neurol* (2026-10) | `post` / `Test-14` | 1,404 | **12 / 12** (100%) · 12/13 all (92.3%) | 12 (12) | `intervention_category` (`exploratory`, a priori): `gamified_digital_rehab` (6), `vr_virtual_environment` (6) |
| 17 | [`PMC13765097`](https://europepmc.org/article/PMC/PMC13765097) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/43030266/)) | *Nutrients* (2026-10) | `post` / **`Dev-6`** | 454 | **48 / 58** (82.8%) · 48/59 all (81.4%) | 48 (48) | `bioactive_compound` (`comparison`): `curcumin` (11), `green_tea` (12), `omega_3` (16), `resveratrol` (9) |
| 18 | [`PMC13739964`](https://europepmc.org/article/PMC/PMC13739964) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42986335/)) | *World J Urol* (2026-11) | `post` / **`Dev-6`** | 286 | **27 / 29** (93.1%) · 27/29 all (93.1%) | 27 (27) | `study_design` (`methodological_subgroup`, XML 2×2 data): `RCT` (3), `prospective_cohort` (5), `retrospective_cohort` (19) |
| 19 | [`PMC13812938`](https://europepmc.org/article/PMC/PMC13812938) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/43105491/)) | *Depression & Anxiety* (2026-11) | `post` / `Test-14` | 1,430 | **71 / 84** (84.5%) · 71/86 all (82.6%) | 71 (71) | `exercise_modality` (`published_subgroup`): `aerobic` (36), `mind_body` (24), `other_mixed` (2), `resistance_or_combined` (9) |
| 20 | [`PMC13853989`](https://europepmc.org/article/PMC/PMC13853989) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/43167639/)) | *BMC Public Health* (2026-12) | `post` / **`Dev-6`** | 2,313 | **9 / 10** (90.0%) · 9/12 all (75.0%) | 9 (9) | `country` (`formal_pre_specified`, $p=0.011$): `Bangladesh` (5), `India` (4) |

## Reproducible Hydration, XML Verification, & Diagnostics

```bash
# 1. Fetch PubMed titles & abstracts locally via standalone NCBI E-utilities (zero hardcoded paths)
python experiments/fetch_ccby_pilot_abstracts.py \
  --benchmark-dir benchmarks/ccby_v1 \
  --cache-file data/ccby_v1_cache/pubmed_records.json

# 2. Verify every in-pool trial-PMID link against source Europe PMC CC-BY-4.0 JATS XMLs
python experiments/verify_ccby_against_xml.py \
  --benchmark-dir benchmarks/ccby_v1 \
  --cache-file data/ccby_v1_cache/pubmed_records.json \
  --download-missing

# 3. Run the 20-review TF-IDF baseline diagnostic (10 seeds/review)
python experiments/run_ccby_benchmark_diagnostic.py

# 4. Recompute llm_diagnostic_summary.json directly from committed Dev PMID-only score maps
python experiments/rescore_dev_llm_summary.py

# 5. Run standalone multi-pass shuffled LLM zero-shot screening on any review (OpenAI, Gemini, Ollama)
python experiments/run_llm_ranker.py --provider ollama --model qwen2.5:14b \
  --n-passes 3 --review-id PMC13765097 --output data/llm_out.json
```

## Repaired Empirical Diagnostics (`v1.1-xml-audited`)

### 1. 20-Review TF-IDF Baseline Diagnostic (`10 seeds/review`; `33,250 / 33,310` pool records retrieved: `29,810` with abstract, `3,440` without abstract)

*(Primary unknown-budget composite: mean `sub_ge3` averaged across `K = 25, 50, 100`. `Worst < 25%` counts strictly qualifying strata with $\ge 3$ in-pool trials.)*

| Budget | Split (`n`) | Strategy | Trial Recall (95% CI) | Mean Stratum Recall $\ge 3$ (95% CI) | Mean Worst $\ge 3$ | Reviews w/ Worst $\ge 3 < 25\%$ |
|---|---|---|---:|---:|---:|---:|
| **`K_avg(25,50,100)`** | All (20) | `greedy_max` | 55.2% [45.6, 64.1] | 53.0% [43.3, 62.3] | 40.9% | 6 / 20 |
| **`K_avg(25,50,100)`** | All (20) | `protocol+greedy` | 47.9% [37.5, 58.8] | 48.2% [37.8, 58.9] | 35.3% | 8 / 20 |
| **`K_avg(25,50,100)`** | All (20) | `protocol_tfidf` | 36.4% [26.3, 47.5] | 37.4% [27.0, 48.6] | 25.3% | 12 / 20 |
| **5%** | All (20) | `greedy_max` | 58.4% [46.4, 70.1] | 55.8% [44.1, 67.6] | 41.7% | 7 / 20 |
| **10%** | All (20) | `greedy_max` | 79.7% [67.4, 89.9] | 78.8% [66.5, 89.1] | 70.2% | 3 / 20 |
| **$K = 25$** | All (20) | `greedy_max` | 31.0% [23.7, 38.3] | 28.9% [21.7, 36.2] | 17.1% | 14 / 20 |
| **$K = 50$** | All (20) | `greedy_max` | 54.9% [43.3, 66.0] | 52.8% [41.1, 64.4] | 39.2% | 8 / 20 |
| **$K = 50$** | `pre_cutoff` (10) vs `post_cutoff` (10) | `greedy_max` | 58.1% vs 51.7% | 55.3% vs 50.2% | 36.6% vs 41.7% | 4/10 vs 4/10 |
| **$K = 100$** | All (20) | `greedy_max` | 79.6% [69.1, 88.9] | 77.4% [66.2, 87.3] | 66.5% | 5 / 20 |

### 2. Dev-Split (6-Review) Single-Pass `flash_lite` Probe & 20-Review Memorization Check

- **Title-only review recognition scored against ground-truth included trials (`dev_flash_lite_scores/memorization_20_reviews_raw.json`):**
  - `pre_cutoff` (2022–2024 Cochrane): `flash_lite` self-reported familiar on `2/10` (`CD015207`: `2/26` truth trials matched; `CD012623`: `1/10` matched); `flash` self-reported familiar on `2/10` (`CD015207`: `8/26` matched; `CD004065`: `15/41` matched).
  - `post_cutoff` (2025–2026): `0/10` self-reported familiar / `0` recalled trials for both models. **Caveat:** this tests review-level recognition only and does not rule out primary-trial memorization, since post-cutoff reviews mostly cite pre-cutoff trials.
- **Dev-6 single-pass `flash_lite` probe (`9,985 / 10,000` repaired pool records scored; PMID-only score maps committed under `dev_flash_lite_scores/`):**
  *(Caveats: collected on 2026-12-25 via a single-pass agent workflow in PMID-ascending batches of 30 with 550-char abstracts and an integer 0–100 rubric; `15` records unscored across the updated pools. Future Dev/Test runs use standalone `run_llm_ranker.py` with shuffled multi-pass averaging and zero-missing enforcement.)*

| Dev Review (`Split`, $N$) | Top Group $\ge 90$ (`pos / distinct`) | `avgK(25,50,100)` `sub_ge3` | `5%` (`sub_ge3`, worst $\ge 3$) | `K=25` (`sub_ge3`, worst $\ge 3$) | `K=50` (`sub_ge3`, worst $\ge 3$) | `K=100` (`sub_ge3`, worst $\ge 3$) | Empirical Note |
|---|---:|---:|---|---|---|---|---|
| `PMC13567361` (`post`, 341) | 16 (9/9) | **100.0%** | 100.0% (100%) | 100.0% (100%) | 100.0% (100%) | 100.0% (100%) | All positives score $\ge 90$; reading top 16 finds all |
| `PMC13853989` (`post`, 2,313) | 61 (9/9) | 84.2% | 100.0% (100%) | 60.5% (`India`: 55%) | 92.2% (`India`: 88%) | 100.0% (100%) | Tight 2014–2022 pool; top 61 holds all 9 positives |
| `PMC13739964` (`post`, 286) | 45 (23/27) | 86.5% | 50.0% (`retro`: 29%) | 75.3% (`retro`: 57%) | 89.8% (`prosp`: 80%) | 94.2% (`prosp`: 88%) | Retro cohorts trail RCTs early (replicated by MedCPT); 4 positives sit below 90 |
| `CD015443` (`pre`, 3,046) | 106 (26/27) | 64.9% | 100.0% (100%) | 33.1% (`cytotoxic`: 22%) | 63.7% (`cytotoxic`: 52%) | 98.1% (`cytotoxic`: 97%) | Ties at top cut coverage at $K \le 50$ |
| `PMC13765097` (`post`, 454) | 63 (20/48) | 39.7% | 19.5% (`curcumin`: 0%) | 22.5% (`curcumin`: 0%) | 37.9% (`omega_3`: 25%) | 58.6% (`omega_3`: 45%) | **Ranking failure:** 28/48 positives sit below 90; curcumin comes late here (73% by $K=100$), whereas MedCPT put omega-3 late instead |
| `CD015364` (`post`, 3,560) | 314 (124/137) | 34.4% | 87.1% (`4v`: 70%) | 17.5% (`cecolin_2v`: 2%) | 30.6% (`cecolin_2v`: 18%) | 55.1% (`4v`: 43%) | Repaired XML links (137 distinct papers, 139 links); large tie ($M=314$) |

## Committed Diagnostic & Score Artifacts (Zero Abstract Text)

- `dev_flash_lite_scores/*.scores.json.gz`: Per-record PMID→score maps for all 6 Dev reviews (`zero` abstract text) + `memorization_20_reviews_raw.json`.
- `llm_diagnostic_summary.json`: Recomputed deterministically from `dev_flash_lite_scores/` via `experiments/rescore_dev_llm_summary.py`.
- `baseline_diagnostic_summary.json`: Recomputed via `experiments/run_ccby_benchmark_diagnostic.py` across all 20 reviews (`K_avg_25_50_100`, `5%`, `10%`, `K=25, 50, 100`, and `Dev-6` / `Test-14` / `pre` / `post` splits).
