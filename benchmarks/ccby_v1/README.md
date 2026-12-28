# `ccby_v1`: 31-Review Strictly CC-BY-4.0 Clinical Evidence-Strata Rapid-Review Benchmark (`v1.2-test-expanded`, Candidate Under Audit)

A **31-review**, **strictly `CC-BY-4.0`**, PMC-native rapid-review screening benchmark — **10 pre-cutoff (2022–2024 Cochrane)** and **21 post-cutoff (2025–2026 Cochrane + peer-reviewed non-Cureus journals)** — spanning **43,596 PubMed pool records** (`43,294 / 43,294` unique PubMed records retrieved locally: `39,719` with abstract, `3,575` without abstract), **660 PubMed-pool trials** (`660 / 709` PubMed-indexed = `93.1%`, range `80.0%–100.0%`; `660 / 757` all included trials = `87.2%`, range `63.2%–100.0%`), **833 distinct in-pool papers**, and **843 / 843 XML-verified trial–paper links** (`0` unverified links via `experiments/verify_ccby_against_xml.py`).

> **Status (`v1.2-test-expanded`, candidate under audit — locked splits before single-shot 2×2 Go/No-Go):**
> - **`dev_6_probed` (`6` reviews):** the 6 original reviews probed with single-pass `flash_lite`; used exclusively for Dev stronger-ranker / multi-pass checks.
> - **`test_14_unseen_by_llm` (`14` reviews; `9` pre-cutoff, `5` post-cutoff):** original XML-repaired reviews unseen by any LLM (TF-IDF baseline diagnostics were previously run on all original 20).
> - **`test_2026_untouched` (`11` reviews; `11` post-cutoff 2026):** brand-new strictly `CC-BY-4.0` 2026 clinical reviews curated directly from JATS XMLs (`10,286` pool records, median $N=1,002$; `164/169` PubMed-indexed trials = `97.0%`; `164/174` all trials = `94.3%`; `166/166` XML-verified links) with **zero ranker runs (neither TF-IDF nor LLM)**.
> - **Total unseen Test split:** **`25` reviews (`16` post-cutoff 2026 reviews)**, reserved strictly for the single-shot 2×2 Go/No-Go evaluation.

## Why This Benchmark Exists & Key Caveats

Existing screening datasets omit critical elements of clinical rapid-review evaluation:
- **SYNERGY+** supplies realistic candidate pools, but lacks published clinical evidence strata and meta-analytic precision weights (bibliographic features only).
- **CLEF TAR 2019 Intervention** links to 38 Cochrane reviews, but an audit of all 38 found **`0 / 38` strictly `CC-BY`** (`2 / 38` `CC-BY-NC`, `36 / 38` copyrighted Wiley/Cochrane archive), preventing open redistribution of Cochrane's subgroup/effect tables without permission — and all 38 date from 2013–2019.
- **MS²** averages ~16 candidate studies per review (no binding screening budget).

### Quality, Legal, & Methodological Gates (`tests/test_benchmark.py` & `experiments/verify_ccby_against_xml.py`)
1. **Strictly `CC-BY-4.0` only:** verified in every review's Europe PMC / NCBI PMC JATS XML `<license>` metadata (zero `CC-BY-NC`, zero Cureus, zero copyrighted Cochrane tables).
2. **Zero redistributed abstract text:** `manifest.json`, `pools/*.pmids.txt.gz`, and `dev_flash_lite_scores/*.scores.json.gz` store only factual bibliographic identifiers (PMIDs, PMCIDs, DOIs), CC-BY protocol PICOS criteria, CC-BY published evidence strata, and PMID-only numeric scores. Titles/abstracts are fetched locally from NCBI E-utilities into gitignored `data/` via standalone `experiments/fetch_ccby_pilot_abstracts.py`.
3. **Reconstructed PubMed candidate pools:** reconstructed from each review's published MEDLINE/PubMed strategy with exact search date windows matching the article Methods (`259 <= N <= 5,160`, median $N=1,146$).
4. **XML-verified trial-level deduplication:** every in-pool trial–PMID link is verified directly against that specific study's reference list in the source JATS XML (`843 / 843` verified, `0` unverified). Both PubMed-indexed recovery (`80.0%–100.0%`, overall `660/709 = 93.1%`) and all-included-trial recovery (`63.2%–100.0%`, overall `660/757 = 87.2%`) are reported explicitly.
5. **Published evidence strata (transparently typed):** every review's primary axis has **`>= 2` strata with `>= 3` in-pool trials** (1–2 trial small strata tracked separately). Each axis is tagged with its exact `axis_type`, `pre_specified` flag, interaction statistic (where published), and verbatim `source_sentence` from the XML:
   - **4 formal pre-specified clinical subgroup analyses with interaction/moderation tests:** `CD013456` ($\chi^2=27.45, \text{df}=2, P<0.001$), `PMC13833929` ($Q=20.95, \text{df}=7, P=0.004$), `PMC13853989` ($Q=6.55, \text{df}=1, p=0.011$), `PMC13846325` (prespecified HFpEF vs HFrEF; LVEF meta-regression $\beta=12.45, p=0.0115$).
   - **5 exploratory subgroup analyses:** `CD014884` ($P=0.17$), `PMC13567361` ($Q_M=4.27, p=0.039$), `PMC13668546` (a priori exploratory), `PMC13358839` (comparator type $Q_M=5.57, p=0.062$), `PMC13817145` (predefined exploratory weekly frequency; no formal between-group test).
   - **10 published subgroup analyses:** `PMC12940067`, `PMC13565839`, `PMC13812938`, `PMC13233350` (MCI→AD vs all-cause dementia), `PMC13806644` (duration $p=0.717$), `PMC13259657` (age $<65$ vs $\ge 65$, $P>0.05$), `PMC13512540` (follow-up $<16$ vs $\ge 16$ yr, significant heterogeneity determinant), `PMC13281054` (art modality), `PMC13215817` (duration $\le 8$ vs $>8$ wk), `PMC13610895` (P-CAB agent: vonoprazan vs tegoprazan vs keverprazan).
   - **1 pre-specified methodological stratification:** `PMC13739964` (study design: RCT vs prospective vs retrospective cohort).
   - **11 comparison / treatment-arm evidence strata:** `CD013696`, `CD015207`, `CD013649`, `CD013854`, `CD014821`, `CD004065`, `CD012623`, `CD015443`, `CD015364`, `PMC13765097`, `PMC13793176` (subcutaneous vs oral semaglutide).
6. **Important confounds & disclosures recorded in `manifest.json`:**
   - **Cochrane vs non-Cochrane confound:** `pre_cutoff` is `10/10` Cochrane (median $N=1,720$), whereas `post_cutoff` is `1` Cochrane + `20` non-Cochrane journals (median $N=1,002$). Percentage-budget differences between `pre_cutoff` and `post_cutoff` reflect pool size and journal style, not memorization; primary evaluation therefore uses fixed human budgets $K \in \{25, 50, 100\}$.
   - **Protocol text disclosure (`protocol_disclosure`):** Protocol PICOS strings were extracted from the finished reviews and explicitly name primary-axis values in `22 / 31` reviews (`9 / 31` do not; `17 / 25` Test reviews). To eliminate protocol-text leakage, **`honest_declared_facets.json`** was authored strictly from review titles and Background/Objective excerpts without seeing `manifest.json` or any scored strata.
   - **Structural Test-split headroom & split-contamination disclosure:** Of the 25 Test reviews, `14` (`test_14_unseen_by_llm`) already have published TF-IDF diagnostics and appeared in the Gemini title-recognition probe; only `11` (`test_2026_untouched`) are strictly untouched by any ranker. Structurally, `16 / 25` Test reviews have only 2 scored strata ($\ge 3$ trials), `10 / 25` have $\le 12$ in-pool trials, and `5 / 25` carry `pre_specified: true` axes (including `PMC13817145`, whose `weekly_frequency` labels were verified directly against XML Tables 2–3). At 70% overall trial recall, perfect subgroup rebalancing adds a theoretical ceiling of **`+6.5 pts`** on average across Test-25 (`< 5 pts` in `10 / 25` reviews, `>= 8 pts` in `8 / 25`; vs `+9.5 pts` on Dev-6 and `+3.8 pts` on Test-11). With per-review SD $\approx 5$–$8$ pts, $N=25$ detects a true difference of $\approx 3$–$4.6$ pts at 80% power, making a clean No-Go against a `+5 pt` threshold achievable even when a `+5 pt` Go is structurally unlikely.
   - **Effect data:** `2 / 31` reviews (`PMC13739964` and `PMC13610895` comparative trials) currently carry extracted study-level 2×2 outcome data; this v1.2 release is a screening-recall benchmark, not yet an effect-bias benchmark.

## Complete 31-Review Inventory (`v1.2-test-expanded`)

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
| 21 | [`PMC13233350`](https://europepmc.org/article/PMC/PMC13233350) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42254613/)) | *Frontiers Public Health* (2026-05) | `post` / **`Test-2026-Untouched`** | 1,110 | **17 / 17** (100%) · 17/17 all (100%) | 17 (17) | `progression_outcome` (`published_subgroup`): `all_cause_dementia` (9), `alzheimer_disease` (8) |
| 22 | [`PMC13793176`](https://europepmc.org/article/PMC/PMC13793176) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/43080482/)) | *Frontiers Endocrinol* (2026-11) | `post` / **`Test-2026-Untouched`** | 1,146 | **20 / 20** (100%) · 20/20 all (100%) | 20 (20) | `administration_route` (`comparison`): `oral` (7), `subcutaneous` (13) |
| 23 | [`PMC13806644`](https://europepmc.org/article/PMC/PMC13806644) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/43092970/)) | *Nutrients* (2026-11) | `post` / **`Test-2026-Untouched`** | 1,002 | **12 / 12** (100%) · 12/12 all (100%) | 14 (14) | `intervention_duration` (`published_subgroup`, $p=0.717$): `long_ge_12wk` (7), `short_lt_12wk` (5) |
| 24 | [`PMC13259657`](https://europepmc.org/article/PMC/PMC13259657) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42291748/)) | *Frontiers Physiol* (2026-05) | `post` / **`Test-2026-Untouched`** | 1,422 | **11 / 11** (100%) · 11/13 all (84.6%) | 11 (11) | `age_group` (`published_subgroup`, $P>0.05$): `65_and_older` (6), `under_65` (5) |
| 25 | [`PMC13512540`](https://europepmc.org/article/PMC/PMC13512540) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42645008/)) | *Geriatrics* (2026-08) | `post` / **`Test-2026-Untouched`** | 1,423 | **8 / 9** (88.9%) · 8/10 all (80.0%) | 8 (8) | `followup_duration` (`published_subgroup`, sig. heterogeneity determinant): `long_ge_16yr` (4), `short_lt_16yr` (4) |
| 26 | [`PMC13846325`](https://europepmc.org/article/PMC/PMC13846325) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/43155502/)) | *BMC Cardiovasc Disord* (2026-09) | `post` / **`Test-2026-Untouched`** | 385 | **12 / 15** (80.0%) · 12/15 all (80.0%) | 12 (12) | `hf_phenotype` (`formal_pre_specified`, LVEF meta-reg $p=0.0115$): `HFpEF` (7), `HFrEF` (5) |
| 27 | [`PMC13358839`](https://europepmc.org/article/PMC/PMC13358839) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42445148/)) | *Frontiers Med* (2026-06) | `post` / **`Test-2026-Untouched`** | 482 | **13 / 13** (100%) · 13/13 all (100%) | 13 (13) | `comparator_type` (`exploratory`, $p=0.062$): `background_matched_addon` (5), `sham` (5), `usual_care` (3) |
| 28 | [`PMC13281054`](https://europepmc.org/article/PMC/PMC13281054) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42325316/)) | *Frontiers Psychol* (2026-06) | `post` / **`Test-2026-Untouched`** | 1,848 | **21 / 22** (95.5%) · 21/22 all (95.5%) | 21 (21) | `art_modality` (`published_subgroup`): `dance` (10), `mind_body_mbi` (7), `music_or_theater` (4) |
| 29 | [`PMC13215817`](https://europepmc.org/article/PMC/PMC13215817) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42220379/)) | *Frontiers Psychol* (2026-05) | `post` / **`Test-2026-Untouched`** | 945 | **20 / 20** (100%) · 20/21 all (95.2%) | 20 (20) | `intervention_duration` (`published_subgroup`): `long_gt_8wk` (11), `short_le_8wk` (9) |
| 30 | [`PMC13610895`](https://europepmc.org/article/PMC/PMC13610895) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42796754/)) | *Pathogens* (2026-09) | `post` / **`Test-2026-Untouched`** | 264 | **20 / 20** (100%) · 20/20 all (100%) | 20 (20) | `pcab_agent` (`published_subgroup`, XML 2×2 data): `keverprazan` (1), `tegoprazan` (7), `vonoprazan` (12) |
| 31 | [`PMC13817145`](https://europepmc.org/article/PMC/PMC13817145) ([PubMed](https://pubmed.ncbi.nlm.nih.gov/43115257/)) | *Frontiers Public Health* (2026-11) | `post` / **`Test-2026-Untouched`** | 259 | **10 / 10** (100%) · 10/11 all (90.9%) | 10 (10) | `weekly_frequency` (`exploratory`, predefined): `high_ge_4_per_wk` (5), `low_2_3_per_wk` (5) |

*(Rows 21–31 form `test_2026_untouched`: zero TF-IDF or LLM ranker runs have been executed on these 11 reviews; `run_ccby_benchmark_diagnostic.py` excludes them by default unless `--include-untouched-test` is explicitly passed.)*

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

### 3. Step 3 Dev-Only Stage-1 Stronger-Ranker & Shuffled Multi-Pass Check (`dev_step3_ranker_comparison.json`)

Strictly restricted to the **6 Dev reviews (`eval_split == "dev_6_probed"`; 0 of 25 Test reviews touched)**, we evaluated local open-weights neural cross-encoders (`ncbi/MedCPT-Cross-Encoder` PICOS & `title_only`, `BAAI/bge-reranker-v2-m3`), bare-API shuffled full-abstract **`gemini-3.5-flash-lite`** (zero missing records, `0 / 197` memorized trials across all 6 reviews), and a frontier-tier **`gemini-3.5-flash`** check (AI Studio Free Tier caps: `20 RPD` on `gemini-3.5-flash`, `500 RPD` on `gemini-3.5-flash-lite`):

| Stage-1 Ranker (Dev-6 Macro, $N = 6$ unless noted) | `AvgK(25,50,100)` `sub_ge3` | `AvgK` Trial Rec | `K=25` `sub_ge3` | `K=50` `sub_ge3` | `K=100` `sub_ge3` | `K=25` Worst $\ge 3$ |
|---|---:|---:|---:|---:|---:|---:|
| `medcpt_ce_title` (open neural, title-only query) | 32.8% | 30.7% | 12.7% | 34.2% | 51.5% | 4.2% |
| `bge_reranker_v2_m3` (open neural, PICOS query) | 37.2% | 35.5% | 27.9% | 35.3% | 48.3% | 17.5% |
| `medcpt_ce_picos` (open neural, PICOS query) | 43.2% | 43.0% | 24.1% | 42.5% | 63.1% | 7.5% |
| `tfidf_greedy_max` (1-seed active learning, 10 seeds) | 49.4% | 52.2% | 28.6% | 48.3% | 71.3% | 18.3% |
| `g35_flash_lite_1pass_full` (bare API, shuffled, 0 missing) | 67.6% | 66.1% | 50.6% | 66.5% | 85.8% | 38.2% |
| `flash_lite_1pass_550c` (2026-12-25 single-pass probe) | 68.3% | 68.4% | 51.5% | 69.0% | 84.3% | 39.3% |
| `flash_lite_550c + bge_v2_m3` (exact tie-break) | 69.9% | 71.4% | 55.5% | 71.2% | 83.1% | 40.6% |
| `g35_flash_lite_best_avail` (3p×3, 2p×2, 1p×1; 0 missing) | **71.8%** | **70.9%** | 52.9% | **73.4%** | **89.1%** | 37.7% |
| `flash_lite_550c + medcpt_ce` (exact tie-break) | **72.2%** | **73.2%** | **58.4%** | 73.2% | 85.1% | **40.6%** |

**Paired ablations & key empirical findings:**
- **Shuffled multi-pass averaging helps monotonically and shrinks ties:**
  - *Paired 5 Dev reviews with $\ge 2$ passes* (`PMC13739964`, `PMC13567361`, `PMC13765097`, `PMC13853989`, `CD015443`): `1-pass` `72.1%` → `2-pass` **`76.1%` (`+4.0 pts`)**; `K=50` jumps `71.6% → 78.7%` (`+7.1 pts`); `K=100` reaches `90.8%`.
  - *Paired 3 small post-cutoff Dev reviews with 3 passes* (`PMC13739964`, `PMC13567361`, `PMC13765097`): `1-pass` `68.5%` → `2-pass` `72.4%` (`+3.9 pts`) → `3-pass` **`74.0%` (`+5.5 pts` overall; `+8.2 pts` across the two non-ceiling reviews)**.
- **Open neural cross-encoders fail standalone on complex Cochrane pools (`0%–8.7%` on `CD015443`, `CD015364`):** shortening queries to `title_only` worsened MedCPT (`43.2% → 32.8%`), showing the bottleneck is structured multi-criterion eligibility rather than query length. Applying MedCPT tie-breaking on top of multi-pass `gemini-3.5-flash-lite` actually *hurt* (`71.8% → 69.8%`, `-8.0 pts` on `CD015364`).
- **Frontier tier (`gemini-3.5-flash`) delivers a large jump where quota permits:** on `PMC13739964` (`N=286`, `0/29` memorized, completed Pass 1 before the 20 RPD Free Tier cap), `gemini-3.5-flash` reached **`93.0%` `AvgK Sub`** (`K=25`: `79.1%`, `K=50`: **`100.0%`**, `K=100`: **`100.0%`**) vs `73.8%` for 3-pass `gemini-3.5-flash-lite` (`+19.2 pts`).
- **Where clinical stratum gaps STILL persist after stronger/multi-pass Stage-1 ranking:** on small-trial reviews (`PMC13567361`, `PMC13853989`, and `PMC13739964` under `gemini-3.5-flash`), `K=50/100` hit 100% ceiling. At tight budgets (`K=25`) or trial-dense reviews, large disparities remain: `PMC13765097` 3-pass (`K=50`: `resveratrol` 73.3% vs **`omega_3` 22.5%**; `K=100`: 91.7% vs 51.9%), `CD015443` 2-pass (`K=25`: `ivig`/`s1p` 100% vs **`cytotoxic` 5.0%**, `glatiramer` 10.0%), `CD015364` 1-pass (`K=100`: `9v` 100% vs **`2v_cervarix` 38.4%**), and even `gemini-3.5-flash` on `PMC13739964` at `K=25` (`RCT` 100% vs **`prospective_cohort` 53.0%**).

## Committed Diagnostic & Score Artifacts (Zero Abstract Text)

- `dev_flash_lite_scores/*.scores.json.gz`: Single-pass 550-char probe PMID→score maps (`dev_6_probed` only) + `memorization_20_reviews_raw.json`.
- `dev_gemini35_flash_lite_multipass_scores/*.scores.json.gz`: Bare-API `gemini-3.5-flash-lite` shuffled full-abstract multi-pass PMID→score maps (including individual pass arrays so 1/2/3-pass metrics are independently recomputable; `dev_6_probed` only, zero missing records).
- `dev_gemini35_flash_full_scores/PMC13739964.scores.json.gz`: Bare-API `gemini-3.5-flash` Pass 1 PMID→score map (`286/286`, zero missing).
- `dev_medcpt_ce_scores/`, `dev_medcpt_ce_title_scores/`, `dev_bge_reranker_v2_m3_scores/`: Local open-weights cross-encoder PMID→score maps (`dev_6_probed` only).
- `dev_step3_ranker_comparison.json`: Unified Step-3 Dev-6 multi-ranker comparison generated by `experiments/build_step3_dev_report.py`.
- `llm_diagnostic_summary.json`: Recomputed deterministically from `dev_flash_lite_scores/` via `experiments/rescore_dev_llm_summary.py`.
- `baseline_diagnostic_summary.json`: Recomputed via `experiments/run_ccby_benchmark_diagnostic.py` across the 20 original reviews (`K_avg_25_50_100`, `5%`, `10%`, `K=25, 50, 100`, and `Dev-6` / `Test-14` / `pre` / `post` splits; the 11 `test_2026_untouched` reviews remain untouched).
