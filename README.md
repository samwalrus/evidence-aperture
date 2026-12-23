# Evidence Aperture

### **[Launch Interactive Website & Visual Explainer → samwalrus.github.io/evidence-aperture](https://samwalrus.github.io/evidence-aperture/)**

> **Interactive Companion:** Explore the **Mona Lisa redundant vs. diverse comparison**, live **rU<sub>θ</sub> concavity lab**, **Soft-Bias Lens Switcher**, and **SYNERGY+ / frontier-LLM benchmark tables** at **[https://samwalrus.github.io/evidence-aperture/](https://samwalrus.github.io/evidence-aperture/)**.
>
> **Companion Suite:** [`soft-bias-sd`](https://samwalrus.github.io/soft-bias-sd/) &middot; [`gocam-sd`](https://samwalrus.github.io/gocam-sd/) &middot; [`RelSQ`](https://samwalrus.github.io/transformer_propositionalization/)

**Budgeted, diversity-aware evidence selection under explicit soft search bias.**

*An aperture controls how much gets through a lens. In a rapid evidence review, you have a fixed budget of time, money, or attention—and you need a diverse, bias-audited slice of the available evidence through an explicit decision lens.*

---

## 1. Motivation: The "Mona Lisa" Problem in Rapid Evidence Reviews

If you run an image search for *"Mona Lisa"*, you don't want 20 near-identical copies of the painting in the Louvre—you want a diverse overview: the original, a sketch, a cartoon, a Banksy, a Van Gogh remix.

| Greedy Top-*k* (Pure `rAUC` Monoculture) | Evidence Aperture (Diverse Coverage & Explicit Lens) |
| :---: | :---: |
| ![Redundant Mona Lisa search results](docs/assets/mona_lisa_redundant.jpg) | ![Diverse Mona Lisa search results](docs/assets/mona_lisa_diverse.jpg) |
| *9/9 relevant hits, 1/9 perspectives — tunnel vision* | *9/9 relevant hits, 9/9 distinct subgroups — full breadth* |

*(See the full interactive walkthrough on the [Evidence Aperture website](https://samwalrus.github.io/evidence-aperture/).)*

Rapid evidence reviews face the same problem across every deadline-driven domain:
* **Medicine & public health:** rapid reviews during an outbreak (e.g., COVID-19's 1–2 week policy deadlines amid an infodemic of duplicated small observational studies).
* **Legal e-discovery:** proportionality budgets and Early Case Assessment (ECA) before committing to exhaustive review.
* **Investigative journalism:** making sense of massive document leaks before publication deadlines.
* **Business & product decisions:** synthesizing thousands of customer reviews, incident reports, or market studies under finite analyst attention.

Existing machine-learning tools for systematic reviews (e.g., active-learning priority screening in ASReview, SWIFT-Active Screener, EPPI-Reviewer) largely assume the goal is **exhaustive high recall (95–100%)** and focus on **stopping rules**. When you instead stop early under a hard time or screening budget, standard relevance-maximizing ranking produces two failure modes:

1. **Redundancy / tunnel vision:** greedy exploitation fills the budget with papers from the dominant, easiest-to-recognize semantic cluster while missing alternative populations, study designs, settings, or conflicting findings.
2. **Uncontrolled selection bias:** what enters the top-*r*% is *not missing at random*. Empirical work shows ML screening systematically favours well-reported, canonically phrased abstracts (Spiero et al., 2025), creating hidden selection bias analogous to cohort participation bias in epidemiology ([Millard et al., 2023](https://academic.oup.com/ije/article/52/1/44/6874795)).

**Evidence Aperture** reframes budgeted rapid review as **interpretable, lens-guided, diverse subset selection with explicit selection-bias auditing**.

---

## 1b. Current Rapid Review Practice & How Evidence Aperture Compares

In practice today, rapid evidence reviews split into **two very different worlds**—and our benchmarks explicitly evaluate against *both*:

1. **Formal protocol-driven practice (Cochrane, NICE, HTA, & RAISE governance):**
   * **Tools:** **Covidence**, **Rayyan**, **ASReview**, **EPPI-Reviewer**, **DistillerSR**, plus extraction assistants like **Laser AI** and **Nested Knowledge**.
   * **Workflow:** Lock a reproducible database search denominator (PRISMA), take operational shortcuts under deadlines (**hard cutoffs** on date, language, or study design; single-reviewer screening), and run relevance-maximizing active learning (`max` / `max_random`) with human verification under **RAISE** (*Responsible AI in Evidence Synthesis*; Cochrane/Campbell/JBI/CEE).
   * **Gap:** Hard cutoffs create **0%-override blind spots**, and truncating greedy active learning silently induces reporting-quality and cluster selection bias.
2. **Informal frontier-model & AI-search practice ("Just prompt Claude / Gemini / Deep Research"):**
   * **Tools:** **Claude**, **Gemini Deep Research**, **ChatGPT Deep Research**, **Elicit**, and **Undermind**.
   * **Strengths:** Zero setup, fast orientation, and genuinely strong structured PICO/data extraction from text (~88–90% accuracy with human verification).
   * **Gap:** Open/shifting search paths (no locked denominator, low reproducibility), strong hidden **popularity/citation/open-access/mainstream bias**, informal prompt "vibing" instead of auditable search bias, and no statistical debiasing when summarizing a skewed sample.

| Dimension | Formal Rapid Review Tools (Covidence / Rayyan / ASReview) | Informal Frontier Models (Claude / Gemini Deep Research / Elicit) | **Evidence Aperture** |
|---|---|---|---|
| **Locked denominator & reproducibility** | High (PRISMA / RAISE compliant) | Low (shifting web/agent paths, drift) | **High** (operates over any locked pool $N$) |
| **Hard vs. soft search bias** | Rigid hard cutoffs (0% override) + hidden AL bias | Informal prompt "vibing" | **Explicit soft-bias lenses** ($\lambda_{\text{cost}}, \lambda_Z, \lambda^*$) |
| **Blind-spot / selection-bias audit** | Recall-focused; rarely audits *which* subgroups were missed | Opaque behind fluent narrative prose | **Automated calibrated audit** (can even audit external LLM citation lists via `audit_external_shortlist`) |
| **Role of frontier LLMs** | Optional screening / extraction add-on | Autonomous black-box researcher | **Stage-1 propositionalizer & warm-start scorer**, governed by deterministic auditable selection |

---

## 2. Origins & Building Blocks

This project synthesizes two lines of work:

* **Rate-constrained rapid reviews, risk-of-bias ML, and epidemiological selection bias:**
  * Millard, L. A. C., Flach, P. A., & Higgins, J. P. T. (2014). *Rate-Constrained Ranking and the Rate-Weighted AUC*. ECML PKDD 2014. [Springer](https://link.springer.com/chapter/10.1007/978-3-662-44851-9_25)
  * Millard, L. A. C., Flach, P. A., & Higgins, J. P. T. (2016). *Machine learning to assist risk-of-bias assessments in systematic reviews*. *International Journal of Epidemiology*, 45(1), 266–277. [IJE](https://academic.oup.com/ije/article/45/1/266/2363602)
  * Millard, L. A. C. Doctoral thesis, University of Bristol. [EThOS 690900](https://ethos.bl.uk/concern/thesis_or_dissertations/690900)
  * Millard, L. A. C., Fernández-Sanlés, A., Carter, A. R., et al. (2023). *Exploring the impact of selection bias in observational studies of COVID-19: a simulation study*. *International Journal of Epidemiology*, 52(1), 44–57. [IJE](https://academic.oup.com/ije/article/52/1/44/6874795)
* **Diverse subgroup discovery, relational propositionalization, and soft scientific language bias:**
  * van Leeuwen, M., & Knobbe, A. (2012). *Diverse subgroup set discovery*. *Data Mining and Knowledge Discovery*, 25, 208–242. [Springer](https://link.springer.com/article/10.1007/s10618-012-0273-y) — foundational origin of DSSD, moving from redundant top-*k* pattern mining to diverse sets of subgroups.
  * [`UKDRI/ga_gpu_dssd`](https://github.com/UKDRI/ga_gpu_dssd) — early GPU genetic-algorithm exploration of DSSD *(historical motivation; superseded here by lightweight symbolic/differentiable soft-bias search)*.
  * [`samwalrus/transformer_propositionalization`](https://github.com/samwalrus/transformer_propositionalization) (`RelSQ`) — relational subgroup discovery showing that fast symbolic propositionalization dominates on 1–2 hop tables while atomic witemization + schema-masked Transformers / Row-Entity GNNs scale cleanly to deeper multi-table relational graphs.
  * [`samwalrus/soft-bias-sd`](https://github.com/samwalrus/soft-bias-sd) — pure-Python **Soft Scientific Language Bias** engine ($Q_{\perp Z}$, Proposition 1 exact override threshold $\lambda^*$, nuisance dependence $\text{Dep}(S, Z)$, FACE path cost, and calibrated conditional residual permutation).
  * [`samwalrus/gocam-sd`](https://github.com/samwalrus/gocam-sd) — calibrated relational subgroup discovery contributing **within-context refinement ($T \land M$)**, anti-specialization LRT pruning + MDL abstention, **deterministic Logical English** from a shared AST, and group-level pseudoreplication control.

---

## 3. System Architecture

The project is organized around **four core design pillars** (plus an evaluation harness):

```mermaid
flowchart LR
    A["Candidate Evidence Pool (Abstracts, Metadata, Citation Graph)"] --> B["Propositionalization + Embeddings (Symbolic 1-2 Hop / RelSQ Multi-Table)"]
    L["Explicit Soft-Bias Lens θ (soft-bias-sd: λ_cost, λ_Z, λ_path)"] --> C["Within-Relevance Soft-Bias SD (T ∧ M + LRT/MDL Abstention)"]
    B --> C
    C --> D["Anytime Expected-Gain Search (Prior-Calibrated rU_θ + Floor π_d)"]
    L --> D
    D <-->|"Reviewer Labels / Feedback"| H["Human / Expert Reviewer"]
    D --> E["Whole-Page Slate (Logical English Shelves, Gap Map, Lens Switcher)"]
    D --> F["Calibrated Bias Audit (Residualized SD Screened vs Unscreened + LURE IPW)"]
```

1. **Formal objective ($\text{rU}_\theta$):** generalize rate-constrained ranking (`rAUC`) to diversity-aware and calibrated utility under uncertain budgets.
2. **Explicit search bias:** replace brittle hard filters and hidden algorithmic bias with inspectable, pre-registerable **soft-bias lenses** (`soft-bias-sd`) with exact override thresholds ($\lambda^*$).
3. **Within-relevance closed-loop search:** combine broad relevance filtering ($T$), iterative residualized soft-bias subgroup discovery ($T \land M$) with LRT/MDL abstention (`gocam-sd`), and tracked exploration ($\pi_d$).
4. **Structured presentation & calibrated auditing:** replace flat ranked lists with deterministic Logical English subgroup shelves, coverage/gap maps, cohort-pseudoreplication checks, and residual-permutation selection-bias audits.

---

## 4. Pillar 1 — Formalizing What Is Optimised ($\text{rU}_\theta$)

### Setup
Let $\mathcal{D}$ be a finite candidate pool of $N$ records with unknown binary relevance $y_d \in \{0,1\}$ (where the relevant subset $\mathcal{R} = \{d \in \mathcal{D} : y_d = 1\}$ is typically sparse, e.g., $|\mathcal{R}| / N \in [0.005, 0.05]$).

An algorithm produces a screening order (or adaptive sequence) $\pi$, whose prefix at screening rate $r \in (0, 1]$ is $S_r(\pi) \subset \mathcal{D}$ with $|S_r(\pi)| = \lfloor rN \rfloor$. Following [Millard, Flach, & Higgins (2014)](https://link.springer.com/chapter/10.1007/978-3-662-44851-9_25), the exact screening budget is often uncertain or time-dependent, represented by a rate distribution $p(r)$ over $(0, 1]$.

Let $G = \{g_1, \dots, g_m\}$ denote a set of (possibly overlapping) **evidence subgroups**—either pre-specified facets or conjunctive subgroups discovered via DSSD—with membership $m_g(d) \in [0, 1]$ and subgroup coverage in the screened relevant set:

$$\text{cov}_g(S_r) = \frac{\sum_{d \in S_r \cap \mathcal{R}} m_g(d)}{\sum_{d \in \mathcal{R}} m_g(d)}$$

### Rate-Weighted Diversified Utility
We generalize `rAUC` by integrating a **lens-parameterized utility** $U_\theta(S_r)$ over the budget distribution $p(r)$:

$$\text{rU}_\theta(\pi) = \int_0^1 U_\theta\!\left(S_r(\pi)\right)\, p(r)\, dr$$

This single formulation unifies **three distinct budgeted decision regimes**:

| Regime | Utility $U_\theta(S_r)$ | Decision Goal | Selection-Bias Behavior |
|---|---|---|---|
| **1. Pure Exploitation** (`rAUC`) | Linear recall: $\frac{|S_r \cap \mathcal{R}|}{|\mathcal{R}|}$ | Maximize raw hit count when studies are interchangeable | Severe redundancy; uncontrolled MNAR skew toward dominant clusters & well-reported abstracts |
| **2. Max-Coverage Diversity** | Concave submodular coverage: $\sum_{g \in G} w_g(\theta)\, \phi\!\left(\text{cov}_g(S_r)\right)$ | Scoping, urgent policy triage, legal ECA, journalism, surfacing heterogeneity & rare harms | Deliberately over-represents rare subgroups; yields **anytime** $(1 - 1/e)$ greedy coverage guarantees |
| **3. Calibrated Representativeness** | Relevance minus distributional divergence: $\text{Rel}(S_r) - \lambda\, D_{\text{KL}}\!\left(q_\theta^*(G)\,\|\,\hat{q}(G \mid S_r \cap \mathcal{R})\right)$ | Quantitative rapid synthesis / preserving true evidence mix without monoculture | Matches target proportions $q_\theta^*(G)$ (cf. Steck, 2018); pairs with known $\pi_d$ for IPW/Horvitz-Thompson adjustment |

*Note on nesting:* When $\phi(x) = x$ (linear) and $w_g \propto \sum_{d \in \mathcal{R}} m_g(d)$ over disjoint subgroups, Regime 2 **reduces identically to Millard et al.'s `rAUC`**. Choosing a concave $\phi$ (e.g., $\phi(x) = x^\gamma$ with $\gamma \in (0,1)$, or $\alpha$-nDCG-style diminishing returns $1 - (1-\alpha)^{|S_r \cap g \cap \mathcal{R}|}$) smoothly dials from pure relevance to "Mona Lisa" coverage.

### Coverage vs. Unbiased Quantitative Estimation
A central methodological principle of this project: **diversifying a rapid review does not automatically remove selection bias from pooled quantitative estimates.**
* If 80% of trials test Population A and 20% test Population B, a max-coverage sample (50% A / 50% B) is strictly superior for **discovering breadth, heterogeneity, and edge cases**, but unweighted pooling over it distorts the marginal average.
* Conversely, turning an opaque greedy cutoff into a **design with known inclusion probabilities $\pi_d > 0$** converts uncontrolled selection bias into an auditable, reweightable sampling design (connecting [Millard et al., 2023](https://academic.oup.com/ije/article/52/1/44/6874795) with adaptive Horvitz-Thompson estimation in Li & Kanoulas, 2020).

---

## 5. Pillar 2 — Explicit Search Bias via Soft-Bias Lenses

Traditional reviews rely on **hard bias** (rigid Boolean queries, date/language cutoffs, "RCTs only"—which create 0%-override blind spots whenever key signal lives outside the cutoff) plus **implicit algorithmic bias** hidden inside black-box classifiers and embeddings.

Building directly on [`soft-bias-sd`](https://github.com/samwalrus/soft-bias-sd), we separate **hard bias** (strict scope/eligibility rules defining $\mathcal{D}$ and $y_d$) from an explicit, pure-Python **soft scientific language bias** objective over candidate evidence subgroups $S$:

$$J(S;\,\lambda_{\text{cost}}, \lambda_Z, \lambda_{\text{path}}) \;=\; Q_{\perp Z}(S) \;-\; \lambda_{\text{cost}}\,\text{Cost}(S) \;-\; \lambda_Z\,\text{Dep}(S, Z) \;-\; \lambda_{\text{path}}\,\text{PathCost}_G(S)$$

* **Soft Predicate Cost & Exact Override Threshold (Proposition 1):** Assign explicit costs $c(a) \in [0, 1]$ to less-preferred study traits (e.g., `RCT=0.0`, `Observational=0.4`, `Preprint=0.5`, `High_RoB=0.6`). Preferred evidence wins *by default*, **unless** a penalized subgroup's gain exceeds the interpretable threshold $\lambda^* = \frac{Q(r_{\text{pen}}) - Q(r_{\text{pref}})}{\text{Cost}(r_{\text{pen}}) - \text{Cost}(r_{\text{pref}})}$ (WRAcc-gain-per-unit-cost).
* **Cross-Fitted Residualized WRAcc ($Q_{\perp Z}$) & Nuisance Penalty ($\text{Dep}(S, Z)$):** Deconfounds subgroup discovery against study/reporting biases $Z$ (e.g., abstract length, citation count, publication era—cf. Spiero et al., 2025) *and* previously discovered/screened subgroups, yielding **iterative orthogonal subgroup sets** without expensive GPU genetic search.
* **FACE-Style Actionable Path Cost ($\text{PathCost}_G$):** Optionally incorporates directed graph reachability over citation networks (distance from seminal trials/guidelines) or translational evidence hierarchies.

### Example Lenses on the Same Evidence Pool
A decision-maker can declare—and swap—explicit lenses without rebuilding the search from scratch:

| Lens | Predicate Costs $c(a)$ / Nuisance $Z$ | Utility Mode | Typical Use Case |
|---|---|---|---|
| **Clinical Quality** | Low cost on Low RoB ([Millard et al., 2016](https://academic.oup.com/ije/article/45/1/266/2363602)) & RCTs; moderate cost on observational/high RoB (overridable via $\lambda^*$) | Calibrated or mildly concave | Rapid effectiveness review |
| **Safety / Red-Team** | Low cost on null/negative outcomes, adverse events, observational & case-series subgroups | Strongly concave (max-coverage) | Pharmacovigilance, risk assessment |
| **Equity & External Validity** | Residualize out high-income/high-citation dominance in $Z$; low cost on LMIC & underrepresented settings | Max-coverage / equity-tilted target $q_\theta^*$ | Public health & global policy |
| **Urgent Crisis Triage** | Soft cost on preprints (overridable if signal is strong) + recency × design diversity | Streaming submodular (anytime) | Outbreak / COVID-style deadlines |
| **Investigative / Legal ECA** | Residualize out already-reviewed custodians/themes in $Z$; low cost on contradictory claims | Max-coverage | Journalism leaks, legal proportionality |

### Dual Role: Transparency & Calibrated Post-Hoc Bias Auditing
1. **Pre-registerable Search Bias Card:** Lenses ($\lambda_{\text{cost}}, \lambda_Z, \lambda_{\text{path}}$, predicate costs $c(a)$, and utility regime) are serialized as human-readable config artifacts, aligning with PRISMA / Cochrane transparency norms.
2. **Calibrated Selection-Bias Audit:** After *any* screening run (ours or a baseline like ASReview), running residualized `soft-bias-sd` with target = `screened` vs. `unscreened` and **conditional residual permutation** (preserving nominal Type-I error rather than flagging spurious metadata splits) automatically surfaces interpretable blind spots—generalizing single-variable audits like Spiero et al. (2025) to arbitrary conjunctive biases.

---

## 6. Pillar 3 — Searching the Literature / Evidence

Unlike Amazon or Netflix—where clean product/genre taxonomies exist and most items are plausible—raw evidence pools have **no clean subgroup labels upfront** and **95–99% irrelevant noise**. Moreover, on genuinely homogeneous single-topic reviews, blindly forcing diversity across unrelated bibliographic metadata dilutes relevance.

Combining lessons from [`transformer_propositionalization`](https://github.com/samwalrus/transformer_propositionalization), [`soft-bias-sd`](https://github.com/samwalrus/soft-bias-sd), and [`gocam-sd`](https://github.com/samwalrus/gocam-sd), the search pipeline couples three stages in a closed loop:

1. **Representation & Propositionalization (Symbolic First, `RelSQ` for Multi-Table Graphs):**
   * **1–2 hop structured facets:** extract interpretable propositions $\mathbf{z}_d$ (PICO facets, study design, sample tier, setting/geography, RoB cues, OpenAlex metadata) alongside dense/TF-IDF embeddings $\mathbf{e}_d$, using fast symbolic conjunctive candidate generation (`Cross-k` / `build_conjunctive_candidates`)—which `RelSQ` benchmarks showed is 50–300× faster than neural extractors on shallow relational tables.
   * **Multi-table relational graphs:** when exploiting deeper literature graphs (`papers` ↔ `authorships/institutions` ↔ `topics/MeSH` ↔ `citations`), scale cleanly via `RelSQ`'s atomic entity-indexed witemization and `row_gnn` / `rgcn` / schema-masked `transformer` encoders.
   * **Cohort/trial pseudoreplication awareness:** group or flag duplicate publications from the same trial/cohort (analogue of donor-level pseudobulk collapse in `gocam-sd`) so one heavily published cohort cannot masquerade as diverse independent evidence.
2. **Within-Relevance Soft-Bias Subgroup Refinement ($T \land M$) with LRT/MDL Abstention:**
   * Rather than running subgroup discovery across the 95% irrelevant background, let the relevance model isolate the **plausible relevant pool $T$** and run iterative residualized `soft-bias-sd` over study facets $M$ **conditioned inside $T$** ($T \land M$, mirroring within-pathway refinement in `gocam-sd`).
   * Apply **anti-specialization LRT pruning and MDL/permutation abstention** (`gocam_sd/pruning.py`): if no conjunctive subgroup shows genuine non-redundant structure inside $T$ (a truly homogeneous review), **abstain from artificial diversification** and preserve pure relevance; when real subtopic/bias structure exists, diversify over the validated orthogonal subgroup set $G_t$.
3. **Anytime Expected-Gain Acquisition with Prior Calibration & Tracked Exploration:**
   * Maintain an online relevance model $\hat{p}_t(y_d = 1 \mid \mathbf{z}_d, \mathbf{e}_d, \mathcal{H}_t)$ with **Bayes log-odds prior calibration** back to sparse review prevalence (preventing class-balanced classifiers from over-weighting low-probability negatives inside expected-gain products).
   * Score unscreened candidates by **expected marginal utility** under $U_\theta$:
     $$a_t(d) = \hat{p}_t(y_d = 1) \cdot \Delta U_\theta(d \mid S_t)$$
   * Sample next item(s) from a mixture of $a_t(d)$ and an explicit exploration floor $\epsilon_t > 0$, recording exact step-wise conditional probabilities $q_t(d_t)$ for unbiased without-replacement **LURE IPW** estimation (Farquhar et al., 2021).

---

## 7. Pillar 4 — Presenting Results

Presenting a diverse rapid review as a flat list of 50 papers throws away the structure the system optimized. Instead, output is structured as a **Whole-Page Evidence Slate** inspired by streaming/shopping layouts (Gomez-Uribe & Hunt, 2015; Ding et al., 2019), investigative sensemaking (*Overview*; Brehmer et al., 2014), Evidence Gap Maps, and `gocam-sd`'s deterministic explanation layer:

1. **Deterministic Logical English Subgroup "Shelves":** Every discovered subgroup rule is rendered simultaneously as an **executable formal rule** and a **deterministic, zero-hallucination Logical English sentence** compiled from the same AST (cf. `gocam_sd/logical_english.py`), grouping representative exemplars by shelf (and flagging within-shelf trial/cohort duplicates).
2. **Coverage, Saturation, & Gap Map:** Per-subgroup progress showing screened records, estimated remaining relevant records (via adaptive LURE/Horvitz-Thompson), and explicitly empty/unexplored cells (*known unknowns at the deadline*).
3. **Interactive Lens Switcher & Calibrated Selection-Bias Audit Card:**
   * Displays the exact active soft-bias lens ($\lambda_{\text{cost}}, \lambda_Z, \lambda_{\text{path}}$, override threshold $\lambda^*$) and previews what shifts under alternative lenses (similar to the interactive lens switcher in `soft-bias-sd`).
   * Reports calibrated residual-permutation audit findings flagging statistically significant unintended skews between screened and unscreened records (e.g., under-sampling of short abstracts, preprints, or specific study fields).
   * Separates **exploratory/coverage summaries** from **calibrated or LURE-IPW quantitative estimates** so decision-makers do not conflate diverse coverage with unweighted prevalence.

---

## 8. Evaluation & Stress-Testing Plan

To validate whether explicit, propositionalized subgroup diversity outperforms standard screening and raw embedding diversification:

* **Datasets:**
  * **SYNERGY** (26 open systematic review benchmarks from the ASReview ecosystem).
  * **Cochrane meta-analysis datasets** (where ground-truth PICO covariates, Risk-of-Bias assessments, subgroup tags, and study effect sizes are available).
  * **Cross-domain benchmark** (e.g., product reviews or legal/news collections) to verify domain generality.
* **Baselines (explicitly benchmarking both formal and informal practice):**
  * **Formal rapid-review practice:** hard-filter shortcuts (`hard_filter_max`, e.g., English-only / abstract-length / design cutoffs) + priority screening (`greedy_max` / ASReview `max`, `max_random`, `cluster_rr`, model switching).
  * **Informal frontier-model / AI-search practice:** offline salience/popularity-biased semantic retrieval proxy (`llm_popularity_proxy`, weighting citations/OA/reporting salience), live prompted LLM top-$k$ & "please diversify" prompting adapters, plus direct post-hoc auditing of external Claude/Gemini/Elicit citation shortlists (`audit_external_shortlist`).
  * **IR diversification & reference baselines:** `random`, embedding MMR (`embedding_mmr`), Determinantal Point Processes (DPP).
  * **Hybrid target:** frontier LLM as Stage-1 propositionalizer + `evidence-aperture` as Stage-2 soft-bias governance layer.
* **Metrics at realistic rapid-review budgets ($r \in \{0.02, 0.05, 0.10, 0.20\}$):**
  1. **$\text{rU}_\theta$** (and standard `rAUC` to quantify any raw-recall trade-off).
  2. **Held-out subgroup coverage** (do we recover ground-truth clinical/methodological subgroups *not* directly fed to the algorithm?).
  3. **Selection-bias divergence** (KL / max subgroup disparity between screened and full relevant pool, plus post-hoc DSSD bias audit severity).
  4. **Lens controllability** (predictable, monotonic shift in coverage when swapping $\theta$).
  5. **Downstream decision fidelity** (heterogeneity / conflicting-study discovery time, and raw vs. IPW-adjusted meta-analytic bias).

---

## 9. Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,synergy]"

# Run unit tests (exact rAUC identity, rU_theta nesting, LURE unbiasedness, bias audit, baselines)
pytest

# Run the synthetic 'Mona Lisa' benchmark (baselines, soft-bias lenses, LURE IPW, bias audit)
python experiments/run_synthetic_demo.py --n-total 2000 --n-seeds 5

# Run the Tier 1 SYNERGY+ OpenAlex diagnostic audit (individual reviews + 3-review umbrella stress test)
python experiments/run_synergy_audit.py \
  --datasets Appenzeller-Herzog_2019 Bos_2018 Walker_2018 \
  --run-default-umbrella \
  --n-seeds 2
```

---

## 10. Roadmap

- [x] **Phase 1 — Formalization & Metrics:** Implemented `rAUC`, $\text{rU}_\theta$ (concave coverage & Steck-calibrated modes with exact Beta/uniform rate integration), exact LURE IPW estimator (Farquhar et al., 2021), synthetic "Mona Lisa" simulator, and post-hoc DSSD-style selection-bias auditor (`src/evidence_aperture/`).
- [x] **Phase 2 — Offline Benchmark Harness (Tier 1):** Built screening baselines (`random`, `greedy_max`, `max_random`, `cluster_rr`, `embedding_mmr`, `aperture`) and Tier 1 SYNERGY+ OpenAlex single-review & Umbrella Rapid Review audit (`experiments/run_synergy_audit.py`).
- [ ] **Phase 2b — Tier 2 Clinical Facet Benchmarks:** Add `MS^2` / `Evidence Inference` (directional outcome polarity) and `CLEF eHealth TAR` / Cochrane Risk-of-Bias benchmarks.
- [ ] **Phase 3 — Within-Relevance Soft-Bias Search Engine:** Replace the v0 flat-facet placeholder with iterative residualized [`soft-bias-sd`](https://github.com/samwalrus/soft-bias-sd) ($Q_{\perp Z}$, Proposition 1 $\lambda^*$, $\text{Dep}(S, Z)$) conditioned inside plausible relevant records ($T \land M$), plus LRT/MDL abstention (`gocam-sd`) and optional `RelSQ` multi-table witemization.
- [ ] **Phase 4 — Whole-Page Slate & Bias Audit UI:** Build an interactive presentation prototype with deterministic Logical English shelves (`gocam-sd`), coverage/gap map, lens switching, and exportable Search Bias Cards.

---

## 11. Selected References

### Systematic Reviews, Rapid Reviews, & Screening Bias
* Affengruber, L., et al. (2022). *Characteristics and recovery methods of studies falsely excluded during literature screening—a systematic review*. *Systematic Reviews*.
* Ames, H., Glenton, C., & Lewin, S. (2019). *Purposive sampling in a qualitative evidence synthesis*. *BMC Medical Research Methodology*.
* Boetje, J., & van de Schoot, R. (2024). *The SAFE procedure: a practical stopping heuristic for active learning-based screening*. *Systematic Reviews*, 13, 81.
* Byrne, F., Hofstee, L., Teijema, J., de Bruin, J., & van de Schoot, R. (2024). *Impact of active learning model and prior knowledge on discovery time of elusive relevant papers*. *Systematic Reviews*, 13, 175.
* Garritty, C., et al. (2021, *J. Clin. Epidemiol.*; 2024, *BMJ*). Cochrane Rapid Reviews Methods Group guidance.
* Li, D., & Kanoulas, E. (2020). *When to Stop Reviewing in Technology-Assisted Reviews: Sampling from an Adaptive Distribution to Estimate Residual Relevant Documents*. *ACM TOIS*.
* Millard, L. A. C., Flach, P. A., & Higgins, J. P. T. (2014). *Rate-Constrained Ranking and the Rate-Weighted AUC*. ECML PKDD.
* Millard, L. A. C., Flach, P. A., & Higgins, J. P. T. (2016). *Machine learning to assist risk-of-bias assessments in systematic reviews*. *Int. J. Epidemiol.*, 45(1), 266–277.
* Millard, L. A. C., et al. (2023). *Exploring the impact of selection bias in observational studies of COVID-19: a simulation study*. *Int. J. Epidemiol.*, 52(1), 44–57.
* Miwa, M., Thomas, J., O'Mara-Eves, A., & Ananiadou, S. (2014). *Reducing systematic review workload through certainty-based screening*. *J. Biomed. Inform.*
* Norman, C. R., Leeflang, M. M. G., Porcher, R., & Névéol, A. (2019). *Measuring the impact of screening automation on meta-analyses of diagnostic test accuracy*. *Systematic Reviews*.
* Repke, T., Tinsdeall, F., Schmidt, L., et al. (2025/2026). *Don't Stop Me Now, 'Cause I'm Having a Good Time Screening: Evaluation of Stopping Methods for Safe Use of Priority Screening in Systematic Reviews*.
* Singh, G., Thomas, J., & Shawe-Taylor, J. (2018). *Improving Active Learning in Systematic Reviews*. arXiv.
* Spiero, I., Leeuwenberg, A. M., Moons, K. G. M., Hooft, L., & Damen, J. A. A. (2025). *Write your abstracts carefully—The impact of abstract reporting quality on findability by semi-automated title-abstract screening tools*. *J. Clin. Epidemiol.*, 188, 111987.
* Teijema, J. J., et al. (2023). *Active learning-based systematic reviewing using switching classification models*. *Front. Res. Metr. Anal.*

### Pandemic Rapid Decision-Making & Anytime Evidence
* Boutron, I., et al. (2020). *The COVID-NMA Project: Building an Evidence Ecosystem for the COVID-19 Pandemic*. *Annals of Internal Medicine*.
* Elliott, J. H., et al. (2017). *Living systematic review: 1. Introduction—the why, what, when, and how*. *J. Clin. Epidemiol.*, 91, 23–30.
* Fenwick, E., et al. (2020). *Value of Information Analysis for Research Decisions—An Introduction* (ISPOR Task Force).
* Glasziou, P., Sanders, S., & Hoffmann, T. (2020). *Waste in covid-19 research*. *BMJ*.
* Grimshaw, J. M., Tovey, D. I., & Lavis, J. N. (2020). *COVID-END: an international network to better co-ordinate and maximize the impact of the global evidence synthesis and guidance response to COVID-19*. *Cochrane Database Syst. Rev.*
* ter Schure, J., & Grünwald, P. (2022). *ALL-IN meta-analysis: breathing life into living systematic reviews and prospective meta-analyses*. *F1000Research*.
* Tricco, A. C., et al. (2020). *Rapid review methods more challenging during COVID-19*. *J. Clin. Epidemiol.*

### Search Diversification, Calibration, Submodular Selection, & Cross-Domain Sensemaking
* Alvino, C., & Basilico, J. (2015). *Learning a Personalized Homepage*. Netflix TechBlog.
* Badanidiyuru, A., Mirzasoleiman, B., Karbasi, A., & Krause, A. (2014). *Streaming Submodular Maximization: Massive Data Summarization on the Fly*. *ACM KDD*.
* Brehmer, M., Ingram, S., Stray, J., & Munzner, T. (2014). *Overview: The Design, Adoption, and Analysis of a Visual Document Mining Tool for Investigative Journalists*. *IEEE TVCG*.
* Carbonell, J., & Goldstein, J. (1998). *The use of MMR, diversity-based reranking for reordering documents and producing summaries*. *ACM SIGIR*.
* Ding, W., Govindaraj, D., & Vishwanathan, S. V. N. (2019). *Whole Page Optimization with Global Constraints*. *ACM KDD*.
* Farquhar, S., Gal, Y., & Rainforth, T. (2021). *On Statistical Bias in Active Learning: How and When to Fix It*. *ICLR*.
* Gomez-Uribe, C. A., & Hunt, N. (2015). *The Netflix Recommender System: Algorithms, Business Value, and Innovation*. *ACM TMIS*.
* Grossman, M. R., & Cormack, G. V. (2013, 2015). Technology-Assisted Review and Early Case Assessment in e-Discovery.
* Lin, H., & Bilmes, J. (2010, 2011). *Multi-document Summarization via Budgeted Maximization of Submodular Functions*; *A Class of Submodular Functions for Document Summarization*. *ACL / NAACL*.
* Radlinski, F., Kleinberg, R., & Joachims, T. (2008). *Learning Diverse Rankings with Multi-Armed Bandits*. *ICML*.
* Steck, H. (2018). *Calibrated Recommendations*. *ACM RecSys*.
* Teo, C. H., Nassif, H., Hill, D. N., et al. (2016). *Adaptive, Personalized Diversity for Visual Discovery*. *ACM RecSys*.
* Tsaparas, P., Ntoulas, A., & Terzi, E. (2011). *Selecting a Comprehensive Set of Reviews*. *ACM KDD*.
* van Leeuwen, M., & Knobbe, A. (2012). *Diverse subgroup set discovery*. *Data Mining and Knowledge Discovery*, 25, 208–242. [Springer](https://link.springer.com/article/10.1007/s10618-012-0273-y)
* van Leuken, R. H., Garcia Pueyo, L., Olivares, X., & van Zwol, R. (2009). *Visual Diversification of Image Search Results*. *WWW*.
* Wilhelm, M., Ramanathan, A., Bonomo, A., et al. (2018). *Practical Diversified Recommendations on YouTube with Determinantal Point Processes*. *ACM CIKM*.
