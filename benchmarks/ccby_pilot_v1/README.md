# `ccby_pilot_v1`: Strictly CC-BY-4.0 Clinical-Subgroup Rapid-Review Benchmark Pilot

A 4-review strictly **`CC-BY-4.0`** pilot benchmark testing whether rapid systematic review screening methods discover all published clinical evidence subgroups — not just the dominant drug, trial series, or setting — under tight human screening budgets (5% and 10%).

## Why This Pilot Exists

Existing screening benchmarks miss at least one piece of the clinical rapid-review problem:
- **SYNERGY+** supplies realistic candidate pools, but lacks published clinical subgroup analyses and study-level meta-analysis weights (only bibliographic metadata).
- **CLEF TAR 2019 Intervention** (MIT `qrels`) links to 38 Cochrane reviews, but an audit of all 38 found **`0 / 38` strictly `CC-BY`** (`2 / 38` are `CC-BY-NC`, and `36 / 38` are copyrighted Wiley/Cochrane archive), preventing open redistribution of Cochrane's subgroup/effect tables without permission — and all 38 predate modern LLMs (2013–2019).
- **MS²** averages ~16 candidate studies per review (no binding screening budget).

This pilot validates a legally spotless, **100% `CC-BY-4.0` PMC-native pipeline** combining locked PubMed candidate pools (`N = 294–3,605`), canonical trial-level deduplication, published clinical subgroup axes, pre-/post-LLM-cutoff splits (2024 vs 2025–2026), and XML-extracted study-level 2×2 meta-analysis data.

## Included Reviews (All Strictly `CC-BY-4.0`)

| Review ID | Journal (Year) | Split | Pool $N$ | Recovered PubMed Trials (Papers) | Primary Subgroup Axis (In-Pool Trial Counts) | Study-Level 2×2 Effects in XML |
|---|---|---|---:|---|---|---|
| [`CD015364_PMC12640750`](https://europepmc.org/article/PMC/PMC12640750) | *Cochrane* (2025) | `post_cutoff` | 3,560 | **61 / 61** (100.0%, 144 papers) | `vaccine_arm`: `2v_cervarix` (25), `4v_gardasil` (20), `2v_vs_4v` (5), `4v_vs_9v` (4), `2v_vs_9v` (3), `cecolin_2v` (3), `9v_gardasil9` (1) — plus `income_setting` (`HIC` 26, `INT` 18, `UMIC` 10, `LMIC` 7) | Subgroup summaries only |
| [`CD015443_PMC11384553`](https://europepmc.org/article/PMC/PMC11384553) | *Cochrane* (2024) | `pre_cutoff` | 3,046 | **22 / 22** (100.0%, 24 papers) | `drug_class`: `interferon_beta` (7), `anti_cd20` (4), `cytotoxic_immunosuppressant` (3), `glatiramer_acetate` (2), `ivig` (2), `other_immunomodulator` (2), `s1p_modulator` (2) | Pairwise/NMA summaries only |
| [`PMC13739964`](https://europepmc.org/article/PMC/PMC13739964) | *World J Urol* (Nov 2026) | `post_cutoff` | 294 | **28 / 29** (96.6%, 28 papers) | `study_design`: `retrospective_cohort` (19), `prospective_cohort` (5), `RCT` (4) — plus `region` (`China` 15, `Turkey` 4, `other` 9) | **Yes** (24 studies, post-op fever 2×2; DL RR = 0.427 vs published 0.43) |
| [`PMC13853989`](https://europepmc.org/article/PMC/PMC13853989) | *BMC Public Health* (Dec 2026) | `post_cutoff` | 3,605 | **9 / 10** (90.0%, 9 papers) | `country`: `Bangladesh` (5), `India` (4) — plus `study_design` (`cRCT` 6, `matched_cohort` 2, `RCT` 1) | Subgroup summaries + denominators |

## Copyright & Data Hygiene

- **Zero redistributed abstract text:** `manifest.json` and `pools/*.pmids.txt.gz` store only factual bibliographic identifiers (PMIDs, PMCIDs, DOIs), CC-BY protocol criteria, and CC-BY clinical annotations.
- **Reproducible local hydration:** Run the fetcher to download titles and abstracts from NCBI E-utilities into gitignored `data/ccby_pilot_cache/pubmed_records.json`:

```bash
python experiments/fetch_ccby_pilot_abstracts.py
python experiments/run_ccby_pilot_diagnostic.py
```
