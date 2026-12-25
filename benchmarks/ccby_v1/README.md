# `ccby_v1`: 20-Review Strictly CC-BY-4.0 Clinical-Subgroup Rapid-Review Benchmark

A **20-review**, **strictly `CC-BY-4.0`**, PMC-native clinical-subgroup benchmark for rapid systematic reviews — cleanly split **10 pre-cutoff (2022–2024 Cochrane)** vs **10 post-cutoff (2025–2026 Cochrane + peer-reviewed non-Cureus journals)** across **34,915 locked PubMed records** and **503 PubMed-recovered clinical trials**.

## Why This Benchmark Exists

Existing screening datasets omit critical elements of clinical rapid-review evaluation:
- **SYNERGY+** supplies realistic candidate pools, but lacks published clinical subgroup analyses and meta-analytic precision weights (only bibliographic metadata).
- **CLEF TAR 2019 Intervention** links to 38 Cochrane reviews, but an audit of all 38 found **`0 / 38` strictly `CC-BY`** (`2 / 38` `CC-BY-NC`, `36 / 38` copyrighted Wiley/Cochrane archive), preventing open redistribution of Cochrane's subgroup/effect tables without permission — and all 38 predate modern LLMs (2013–2019).
- **MS²** averages ~16 candidate studies per review (no binding screening budget).

`ccby_v1` resolves all three gaps with strict quality & legal gates enforced by `tests/test_benchmark.py`:
1. **Strictly `CC-BY-4.0` only:** verified in every review's Europe PMC JATS XML `<license>` metadata (zero `CC-BY-NC`, zero copyrighted Cochrane tables).
2. **Zero redistributed abstract text:** `manifest.json` and `pools/*.pmids.txt.gz` store only factual bibliographic identifiers (PMIDs, PMCIDs, DOIs), CC-BY protocol PICOS criteria, and CC-BY published subgroup structures. Abstracts are hydrated locally from NCBI E-utilities into gitignored `data/`.
3. **Locked PubMed candidate pools:** reconstructed directly from each review's published MEDLINE/PubMed Boolean strategy and search cutoff date (`277 <= N <= 5,160`).
4. **Trial-level deduplication & recovery gate:** multiple reports from the same trial map to one canonical `trial_id`; every review achieves **`>= 80%` PubMed trial recovery** (`81.2%–100.0%`).
5. **Non-degenerate published clinical subgroups:** every single review's `primary_subgroup_axis` is extracted from its CC-BY XML tables/text and contains **`>= 2` subgroups with `>= 3` in-pool trials** (small subgroups of 1–2 trials are tracked separately via missed-subgroup counts).
6. **Temporal split for LLM memorization auditing:** 10 pre-cutoff (2022–2024) vs 10 post-cutoff (2025–2026) reviews.

## Complete 20-Review Inventory

| # | Review ID | Journal (Date) | Split | Pool $N$ | PubMed Trials (Recovery) | Primary Clinical Subgroup Axis (In-Pool Trial Counts) |
|---:|---|---|---|---:|---|---|
| 1 | [`CD013696_PMC9009295`](https://europepmc.org/article/PMC/PMC9009295) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/35420700/)) | *Cochrane* (2022-04) | `pre_cutoff` | 838 | **18/18** (100.0%) | `intervention_modality`: `acceptance_commitment_therapy` (5), `distress_tolerance` (2), `mindfulness_training` (8), `yoga` (3) |
| 2 | [`CD015207_PMC9363242`](https://europepmc.org/article/PMC/PMC9363242) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/35944931/)) | *Cochrane* (2022-08) | `pre_cutoff` | 2,416 | **20/24** (83.3%) | `region`: `asia` (13), `europe_americas` (7) |
| 3 | [`CD014884_PMC9875364`](https://europepmc.org/article/PMC/PMC9875364) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/36695415/)) | *Cochrane* (2023-01) | `pre_cutoff` | 1,362 | **25/27** (92.6%) | `geographic_region`: `china_korea` (3), `japan` (16), `north_america` (6) |
| 4 | [`CD013649_PMC9936832`](https://europepmc.org/article/PMC/PMC9936832) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/36800489/)) | *Cochrane* (2023-02) | `pre_cutoff` | 2,077 | **17/19** (89.5%) | `drug_route_class`: `systemic_hemostatic_drug` (6), `topical_sealant_hemostat` (11) |
| 5 | [`CD013854_PMC10162698`](https://europepmc.org/article/PMC/PMC10162698) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/37172140/)) | *Cochrane* (2023-05) | `pre_cutoff` | 808 | **12/12** (100.0%) | `delivery_mode`: `digital_web_mobile` (2), `face_to_face_seminar` (6), `print_booklet_guide` (4) |
| 6 | [`CD014821_PMC10164701`](https://europepmc.org/article/PMC/PMC10164701) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/37140025/)) | *Cochrane* (2023-05) | `pre_cutoff` | 277 | **12/12** (100.0%) | `telehealth_modality`: `mobile_app` (3), `telephone` (2), `web_based_portal` (7) |
| 7 | [`CD004065_PMC10358040`](https://europepmc.org/article/PMC/PMC10358040) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/37470293/)) | *Cochrane* (2023-07) | `pre_cutoff` | 1,207 | **38/38** (100.0%) | `intervention_class`: `biologics` (8), `corticosteroids` (19), `dietary_or_immunotherapy` (3), `other_pharmacologic` (8) |
| 8 | [`CD013456_PMC10552071`](https://europepmc.org/article/PMC/PMC10552071) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/37795783/)) | *Cochrane* (2023-10) | `pre_cutoff` | 3,476 | **26/32** (81.2%) | `intervention_category`: `behavioural_therapy` (5), `cbt` (14), `other_psychosocial_low_intensity` (7) *(interaction $p=0.0001$)* |
| 9 | [`CD012623_PMC10658649`](https://europepmc.org/article/PMC/PMC10658649) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/37982428/)) | *Cochrane* (2023-11) | `pre_cutoff` | 5,160 | **9/9** (100.0%) | `comparator_design`: `active_combo_or_biosimilar` (4), `placebo_controlled` (5) |
| 10 | [`CD015443_PMC11384553`](https://europepmc.org/article/PMC/PMC11384553) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/39254048/)) | *Cochrane Database of Systematic Reviews* (2024-09) | `pre_cutoff` | 3,046 | **22/22** (100.0%) | `drug_class`: `anti_cd20` (4), `cytotoxic_immunosuppressant` (3), `glatiramer_acetate` (2), `interferon_beta` (7), `ivig` (2), `other_immunomodulator` (2), `s1p_modulator` (2) |
| 11 | [`CD015364_PMC12640750`](https://europepmc.org/article/PMC/PMC12640750) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/41276263/)) | *Cochrane Database of Systematic Reviews* (2025-11) | `post_cutoff` | 3,560 | **61/61** (100.0%) | `vaccine_arm`: `2v_cervarix` (25), `2v_vs_4v` (5), `2v_vs_9v` (3), `4v_gardasil` (20), `4v_vs_9v` (4), `9v_gardasil9` (1), `cecolin_2v` (3) |
| 12 | [`PMC12940067`](https://europepmc.org/article/PMC/PMC12940067) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/41749634/)) | *Children* (2026-02) | `post_cutoff` | 590 | **17/19** (89.5%) | `vr_modality`: `IVR` (3), `NIVR` (14) |
| 13 | [`PMC13833929`](https://europepmc.org/article/PMC/PMC13833929) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42578995/)) | *Naunyn-Schmiedeberg's Archives of Pharmacology* (2026-08) | `post_cutoff` | 1,834 | **38/38** (100.0%) | `comparator_class`: `beta_blocker` (15), `other_active_or_laser` (7), `placebo_or_no_tx` (7), `prostaglandin_analog` (9) *(interaction $p=0.004$)* |
| 14 | [`PMC13565839`](https://europepmc.org/article/PMC/PMC13565839) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42739665/)) | *Journal of Clinical Medicine* (2026-08) | `post_cutoff` | 431 | **8/8** (100.0%) | `laser_type`: `ThuFLEP` (3), `ThuLEP` (5) |
| 15 | [`PMC13567361`](https://europepmc.org/article/PMC/PMC13567361) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42738993/)) | *Nutrients* (2026-08) | `post_cutoff` | 341 | **10/11** (90.9%) | `age_group`: `preschool_lt_6yr` (6), `school_age_ge_6yr` (4) *(interaction $p=0.039$)* |
| 16 | [`PMC13668546`](https://europepmc.org/article/PMC/PMC13668546) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42889001/)) | *Frontiers in Neurology* (2026-10) | `post_cutoff` | 1,404 | **12/12** (100.0%) | `intervention_category`: `gamified_digital_rehab` (6), `vr_virtual_environment` (6) |
| 17 | [`PMC13765097`](https://europepmc.org/article/PMC/PMC13765097) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/43030266/)) | *Nutrients* (2026-10) | `post_cutoff` | 450 | **48/58** (82.8%) | `bioactive_compound`: `curcumin` (11), `green_tea` (12), `omega_3` (16), `resveratrol` (9) |
| 18 | [`PMC13739964`](https://europepmc.org/article/PMC/PMC13739964) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42986335/)) | *World Journal of Urology* (2026-11) | `post_cutoff` | 294 | **28/29** (96.5%) | `study_design`: `RCT` (4), `prospective_cohort` (5), `retrospective_cohort` (19) |
| 19 | [`PMC13812938`](https://europepmc.org/article/PMC/PMC13812938) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/43105491/)) | *Depression and Anxiety* (2026-11) | `post_cutoff` | 1,739 | **73/85** (85.9%) | `exercise_modality`: `aerobic` (38), `mind_body` (22), `other_mixed` (5), `resistance_or_combined` (8) |
| 20 | [`PMC13853989`](https://europepmc.org/article/PMC/PMC13853989) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/43167639/)) | *BMC Public Health* (2026-12) | `post_cutoff` | 3,605 | **9/10** (90.0%) | `country`: `Bangladesh` (5), `India` (4) |

## Reproducible Hydration & Diagnostics

```bash
# 1. Hydrate PubMed titles & abstracts locally into gitignored data/ccby_v1_cache/
python experiments/fetch_ccby_pilot_abstracts.py \
  --benchmark-dir benchmarks/ccby_v1 \
  --cache-file data/ccby_v1_cache/pubmed_records.json

# 2. Run the 20-review baseline blind-spot diagnostic (10 seeds/review)
python experiments/run_ccby_benchmark_diagnostic.py

# 3. Optional: run a frozen zero-shot LLM ranker + title-only memorization probe
python experiments/run_llm_ranker.py --provider gemini --model gemini-2.5-flash-lite \
  --benchmark-dir benchmarks/ccby_v1 --cache-file data/ccby_v1_cache/pubmed_records.json
```

## Empirical Baseline & Frozen-LLM Diagnostics

### 1. 20-Review TF-IDF Baseline Diagnostic (`10 seeds/review`, `34,713 / 34,773` abstracts hydrated)

| Budget | Split (`n`) | Strategy | Trial Recall (95% CI) | Mean Subgroup Recall $\ge 3$ (95% CI) | Mean Worst Subgroup | Reviews w/ Worst `< 25%` |
|---|---|---|---:|---:|---:|---:|
| **5%** | All (20) | `greedy_max` | 57.9% [46.0, 69.6] | 54.7% [43.1, 66.4] | 39.8% | **7 / 20** |
| **5%** | All (20) | `protocol+greedy` | 52.8% [41.8, 63.3] | 51.3% [40.5, 61.6] | 35.4% | 8 / 20 |
| **5%** | All (20) | `protocol_tfidf` | 38.1% [28.4, 48.7] | 37.1% [27.9, 47.4] | 23.4% | 12 / 20 |
| **10%** | All (20) | `greedy_max` | 79.8% [67.6, 89.5] | 78.2% [66.1, 88.4] | 67.8% | **3 / 20** |
| **10%** | `pre_cutoff` (10) | `greedy_max` | 89.8% [77.9, 96.9] | 88.8% [76.1, 96.4] | 80.2% | 0 / 10 |
| **10%** | `post_cutoff` (10) | `greedy_max` | 69.7% [52.0, 85.7] | 67.5% [49.4, 84.2] | 55.4% | 3 / 10 |
| **$K = 25$** | All (20) | `greedy_max` | 30.9% [23.6, 38.3] | 28.7% [21.4, 36.2] | 17.9% | **14 / 20** |
| **$K = 50$** | All (20) | `greedy_max` | 54.9% [43.7, 65.5] | 51.5% [40.5, 62.4] | 36.6% | **8 / 20** |
| **$K = 100$** | All (20) | `greedy_max` | 78.6% [68.7, 87.4] | 76.1% [65.5, 85.9] | 62.1% | **4 / 20** |

### 2. 20-Review Memorization Audit & 6-Review Full-Pool Frozen `flash_lite` Screening (`11,295` records)

- **Title-only memorization audit across all 20 reviews:**
  - `pre_cutoff` (2022–2024 Cochrane): **`2 / 10` familiar** for both `flash_lite` (`CD015207`, `CD012623`) and `flash` (`CD015207`, `CD004065`).
  - `post_cutoff` (2025–2026): **`0 / 10` familiar** for both `flash_lite` and `flash`.
- **The $K < M$ High-Score Plateau Law** (full-pool zero-shot `flash_lite`, protocol PICOS only, 20 random tie-breaks):

| Review ID (`Split`) | Pool $N$ | Plateau $M_{90}$ (`pos / tot`) | `5%` (`sub_ge3`, worst) | `10%` (`sub_ge3`, worst) | Fixed `$K=25$` (`sub_ge3`, worst) | Fixed `$K=50$` (`sub_ge3`, worst) | Empirical Behavior |
|---|---:|---:|---|---|---|---|---|
| `PMC13567361` (`post`) | 341 | 16 (9/9) | **100.0%** (100%) | **100.0%** (100%) | **100.0%** (100%) | **100.0%** (100%) | $K \ge M$: LLM solves alone |
| `PMC13853989` (`post`) | 3,605 | 78 (9/9) | **100.0%** (100%) | **100.0%** (100%) | 40.9% (`India`: 34%) | 81.5% (`India`: 80%) | Solved @5% ($K>M$); skew @ $K=25$ |
| `CD015443` (`pre`) | 3,046 | 106 (26/27) | **100.0%** (100%) | **100.0%** (100%) | 33.5% (`cytotoxic`: 22%) | 64.4% (`cytotoxic`: 52%) | Solved @5% ($K>M$); skew @ $K=25\text{–}50$ |
| `CD015364` (`post`) | 3,560 | 314 (131/144) | 89.2% (`4v`: 75%) | 98.3% (`4v`: 90%) | 31.5% (`2v_vs_9v`: **3%**) | 43.5% (`2v_vs_9v`: 23%) | Large plateau ($M=314$); rare arm missed @ $K \le 50$ |
| `PMC13739964` (`post`) | 294 | 46 (24/28) | 47.7% (`retro`: 27% vs `RCT`: 69%) | 80.4% (`retro`: 67% vs `RCT`: 99%) | 73.5% (`retro`: 55%) | 89.8% (`prosp`: 80%) | Study-design salience bias (`RE_info=31.4%` @5%) |
| `PMC13765097` (`post`) | 450 | 63 (20/48) | 19.3% (`curcumin`: **0%** vs `green_tea`: 37%) | 36.2% (`omega_3`: 23% vs `green_tea`: 50%) | 22.5% (`curcumin`: **0%**) | 37.9% (`omega_3`: 25%) | **Zero-recall compound blind spot** even under LLM |

## Committed Diagnostic Summaries (Zero Abstract Text)

- `llm_diagnostic_summary.json`: Complete 20-review pre-/post-cutoff memorization audit (`flash_lite` & `flash`) + 6-review full-pool frozen `flash_lite` zero-shot screening metrics (`11,295 / 11,296` records scored).
- `baseline_diagnostic_summary.json`: 10-seed TF-IDF `greedy_max`, `protocol_tfidf`, and `protocol+greedy` diagnostic metrics across all 20 reviews (5%, 10%, and fixed budgets $K = 25, 50, 100$).
