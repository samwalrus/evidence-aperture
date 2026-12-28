# Evidence Aperture — Synthetic Realistic-Abstract Benchmark (`synth_realistic_v1`)

A **100% open (`CC-BY-4.0`), zero-memorization, controlled causal benchmark** of **1,600 realistic PubMed-style titles and abstracts** across **4 rapid-review scenarios** (`400` records each: `40` relevant trials across planted clinical subgroups, `100` hard near-miss PICOS distractors, and `260` topical background papers).

## Why This Exists Alongside `benchmarks/ccby_v1/`

- **Real clinical reviews (`benchmarks/ccby_v1/`)** are the decisive real-world evaluation, with **25 Test reviews kept strictly sealed** for the single-shot Go/No-Go run. However, in real historical reviews you cannot toggle reporting bias, hidden harm reversals, or orthogonal surface noise independently, nor redistribute copyrighted abstracts in git.
- **Our earlier Gaussian simulator (`simulator.py`)** uses 24-dimensional synthetic feature vectors, so it cannot run real text-based LLM screeners, biomedical cross-encoders, propositionalization, or **blind Subgroup Discovery (DSSD) from raw text**.
- **`synth_realistic_v1`** bridges both: a deterministic **Causal Attribute-Seed DAG** (`src/evidence_aperture/synthetic_papers.py`) samples structured clinical study cards (known hidden subgroups, exact meta-analytic effects & SEs, controlled abstract reporting quality, hard near-miss PICOS distractors, and orthogonal surface-noise attributes), and a **local Apple Silicon LLM** (`mlx-community/Qwen2.5-7B-Instruct-4bit`, offline via `mlx-lm`) renders each card into natural medical prose — using concrete clinical details (cities, clinics, regimens, safety events) and **never** leaking raw subgroup tag names.

## Generation Provenance & Anti-Circularity Rule

- **Generator:** Local `mlx-community/Qwen2.5-7B-Instruct-4bit` (`experiments/generate_synthetic_corpus.py --backend mlx --n-total 400 --n-hard-neg 100 --batch-size 24`), `39m17s` offline on Apple Silicon (`$0`).
- **Quality & anti-leakage audit (cleaned v1.1):** `1,600 / 1,600` records LLM-rendered (`0` template fallbacks), `357–383` unique titles per 400-record pool, and clean word-count separation by planted reporting style (`structured_consort`: ~155 words; `unstructured_standard`: ~90 words; `sparse_short`: ~50 words). **Phase-1 audit fixes:** scrubbed 10 leaked trial acronyms (`SYN0X-...`) that originally appeared in 10 relevant abstracts, deterministically shuffled pool row ordering (`save_pool_pmids(..., preserve_order=True)`) so relevant papers are no longer positioned in indices `0..39` (mean pool position `177–198` of `400`), and enforced both checks automatically in `tests/test_synthetic_papers.py`.
- **Important scope caveat (debugging/sanity benchmark, not clinical proof):** Because planted strata are generated from distinct causal cards, relevant abstracts are much more separable in embedding space (near-100% nearest-neighbor same-stratum rate vs 33%–89% on real Dev-6 reviews), and the 5 representation tracks share the same 4 pools and Stage-1 scores. Use `synth_realistic_v1` for controlled debugging and mechanism ablation — never as proof of real-world clinical benefit.
- **Anti-circularity evaluation rule:** Never evaluate `Qwen2.5` as the Stage-1 screener or DSSD extractor on `synth_realistic_v1`. Always evaluate **distinct model families** (e.g., Gemini, Claude, Llama/Gemma, `MedCPT`, `BGE`, or TF-IDF) with scrubbed extraction prompts containing zero synthetic scenario terms.

## The 4 Controlled Scenarios

| Scenario (`review_id`) | Clinical Topic | Hidden Axis (Disclosed?) | Planted Subgroups (`n` trials) | Failure Mode Tested |
|---|---|---|---|---|
| **`SYN01_CARDIO_SETTING`** | Antihypertensive polypill vs usual care | `healthcare_setting` (**No**) | `academic_hic` (20), `community_hic` (10), `urban_lmic` (6), `rural_lmic_sparse` (4) | Spiero-style sparse reporting bias + null/reversed rural LMIC effect (`MD +1.4` vs `-8.5 mmHg`) |
| **`SYN02_ONCO_FORMULATION`** | 4 anti-inflammatory nutraceuticals vs placebo in knee OA | `nutraceutical_agent` (**Yes**) | `omega3_epadh` (18), `curcumin_bioavail` (10), `boswellia_extract` (7), `tart_cherry_polyphenol` (5) | Declared multi-arm imbalance & outcome terminology variation (`WOMAC` vs `VAS`) |
| **`SYN03_NEURO_HARM_SIGNAL`** | Pregabalin vs placebo for chronic peripheral neuropathy | `patient_subpopulation` (**No**) | `diabetic` (18), `postherpetic` (10), `chemo` (6), `elderly_ckd_frailty` (4), `pediatric_rare` (2) | Unnamed vulnerable subpopulation with **net harm reversal** (`log_rr +0.46`, falls/delirium) + 2-trial small stratum |
| **`SYN04_RESP_DESIGN_NOISE`** | HFNC vs NIV for acute hypoxemic respiratory failure | `study_design_stratum` (**No**) | `multicenter_rct` (18), `prospective_obs` (10), `retrospective_reg` (8), `pragmatic_stepped_wedge` (4) | RCT prioritization bias (mirroring `PMC13739964`) + orthogonal surface-noise distractors |

## Baseline Diagnostic (`baseline_diagnostic.json`)

Evaluated with drop-in `ccby_v1` evaluators (`experiments/run_synth_realistic_baseline.py --with-medcpt`):

| Scenario | `TF-IDF greedy` `K=25` Sub (Worst $\ge 3$) | `TF-IDF greedy` `K=50` Sub (Worst $\ge 3$) | `TF-IDF` `K=25` Pooled Effect Err | `MedCPT-CE` `K=50` Sub (Worst $\ge 3$) |
|---|---:|---:|---:|---:|
| **`SYN01_CARDIO_SETTING`** | 31.2% (`rural_lmic_sparse`: **0.0%**) | 89.1% (`rural_lmic_sparse`: **56.2%**) | `2.80 mmHg` | 15.0% (`rural_lmic_sparse`: **0.0%**) |
| **`SYN02_ONCO_FORMULATION`** | 39.5% (`tart_cherry`: **0.0%**) | 100.0% (`boswellia`: 100%) | `0.27 pts` | 8.9% (`boswellia` / `tart_cherry`: **0.0%**) |
| **`SYN03_NEURO_HARM_SIGNAL`** | 41.2% (`elderly_ckd` / `chemo`: **0.0%**, `pediatric` missed) | 100.0% (100%) | `0.155 logRR` | 2.8% (`elderly_ckd`: **0.0%**) |
| **`SYN04_RESP_DESIGN_NOISE`** | 28.1% (`pragmatic` / `prosp`: **0.0%**) | 69.8% (`pragmatic`: **34.4%**) | `0.128 logRR` | 23.6% (`multicenter_rct` 94.4% vs **0.0%** all other designs) |

## Files

- `manifest.json`: Drop-in `ccby_v1`-compatible manifest (passes `validate_review_record`).
- `pools/<review_id>.pmids.txt.gz`: Synthetic pool IDs (`91000001`…).
- `records/<review_id>.records.json.gz`: Full locally generated PubMed-style titles & abstracts (openly committed under `CC-BY-4.0`).
- `seeds/<review_id>.seeds.json.gz`: Complete causal DAG study cards (true subgroups, hard-negative types, effects, SEs, reporting styles, surface distractors).
- `baseline_diagnostic.json`: Quality audit + `protocol_tfidf`, `tfidf_greedy_max`, and `MedCPT-Cross-Encoder` baseline scores.
