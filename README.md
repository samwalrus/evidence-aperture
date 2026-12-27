# Evidence Aperture

### **[Interactive Companion & Visual Explainer → samwalrus.github.io/evidence-aperture](https://samwalrus.github.io/evidence-aperture/)**

> **Status: Unified Evidence Aperture Prototype + 31-Review XML-Audited `CC-BY-4.0` Benchmark (`v1.2-test-expanded`) + 1,600-Abstract Local Synthetic Benchmark (`synth_realistic_v1`) — Pre-Test Go/No-Go.** This repository formalizes rate-weighted subgroup utilities (`rU_aNDCG` and Hölder/Rényi `rU_{q*, gamma}`, generalizing Millard's `rAUC`), builds the unified **Evidence Aperture** algorithm (**Soft Transformer Wordification** via `ncbi/MedCPT` + **Scale-Normalized Soft Language Bias** `SoftBiasLens` + **Direct Expected-`rU` Discovery & Anytime Ranking**), benchmarks it head-to-head against Florian Lemmerich's official **`pysubgroup` 2.0.0** (`ps.DSSD`, `ps.BeamSearch`), `CN2-SD`, `active_greedy`, and strong Stage-1 LLM rankers across **`benchmarks/synth_realistic_v1/`** (`1,600` local `CC-BY-4.0` abstracts) and **`benchmarks/ccby_v1/` `dev_6_probed`** (`6` Dev reviews), while keeping all **`25` sealed Test reviews (`16` post-cutoff)** strictly untouched (`34/34` pytest checks passing including automated zero-Test-peeking guards). **Honest status:** on `synth_realistic_v1`, Evidence Aperture (`active_ea_soft_holder`) beats `active_greedy` and official `pysubgroup.DSSD` across all `5/5` representation tracks on `AvgK Sub`, `rU_aNDCG`, `rU_temp`, `K=25 Worst`, and `SYN01` meta-analysis error (`0.09` vs `2.56–2.99 mmHg`); on real Dev-6 (`N=6`), MedCPT Soft Wordification rescues official `pysubgroup.DSSD` (`64.4% → 70.2%`) and Evidence Aperture leads blind active screening (`73.1%–73.5%` AvgK Sub, `40.9%–45.2%` `K=25 Worst` vs `70.2%–71.7%` / `32.5%` `active_greedy`), though the gain over frozen multi-pass `stage1_alone` (`71.8%`) is modest (`+1.3` to `+1.7 pts` on `AvgK Sub`, `+4.8` to `+9.1 pts` on `K=25 Worst`) and remains to be tested on the sealed 25-review Test set. See [Section 6](#6-evaluation-honest-status--pre-specified-2x2-gono-go-protocol).

**Anytime, budget-transferable diverse evidence selection under explicit target lenses.**

*An aperture controls how much gets through a lens. When you have a fixed—or unknown-in-advance—budget of time, money, or attention to review evidence for a decision, you want your budget to surface the full diversity of what exists (including rare, hard-to-score strata)—not just the abundant subset easiest to score highly—while reporting honestly against the underlying pool distribution.*

---

## 1. The Problem in Plain Terms: From Raw Pool to Evidence Synthesis

If you run an image search for *"Mona Lisa"*, you don't want 9 near-identical copies of the painting in the Louvre—you want your finite screen space to represent the breadth of what exists: the original, pop art, cartoon, Banksy stencil, Van Gogh, cubist, woodblock, origami.

| Greedy Top-*k* (Pure `rAUC` Monoculture) | Evidence Aperture (Diverse / Representative Coverage) |
| :---: | :---: |
| ![Redundant Mona Lisa search results](docs/assets/mona_lisa_redundant.jpg) | ![Diverse Mona Lisa search results](docs/assets/mona_lisa_diverse.jpg) |
| *9/9 relevant hits, 1/9 perspectives — tunnel vision* | *9/9 relevant hits, 9/9 distinct styles — full breadth* |

Imagine a locked pile of 5,000 images where 98% aren't the Mona Lisa at all (dogs, landscapes, other portraits) and ~80 are actual Mona Lisas (50 Louvre photos, 15 Van Gogh versions, 10 cartoons, 5 Banksy stencils). You only have budget to look at **9 items**—and you might get cut off early at 4, or given extra time for 20. Solving this requires **four distinct jobs at once**:

1. **Separate relevant from irrelevant** (*"Is this a Mona Lisa at all?"*): In systematic reviews, 95–99% of candidate records are irrelevant. Diversifying without relevance wastes human time on noise.
2. **Invent meaningful subsets *inside* the relevant evidence** (*"What kinds of Mona Lisa exist here?"*): In real data, nobody hands you pre-labeled folders called `Van Gogh` or `Banksy`. Following **Diverse Subgroup Set Discovery (DSSD)** (van Leeuwen & Knobbe, 2012), relevance ($y$ or predicted $\hat{p}$) is the **target**, and subgroup discovery invents coherent, distinct subsets *of the relevant*—using distinguishing clinical attributes (drug, population, comparator, setting) rather than generic boilerplate like *"randomized trial"* that swallows every subgroup at once.
3. **Interleave across subsets for an unknown budget** (*"Pick the best Louvre, then the best Van Gogh, then the best Banksy..."*): Finishing all 50 Louvre photos before ever seeing a Banksy fails whenever time runs out early. Interleaving keeps every prefix balanced—giving overlap credit when one paper spans two subsets, rotating turns away from saturated or low-yield subsets, and protecting rare evidence early.
4. **Synthesize and report honestly with study weights and an unread audit**: Because you deliberately over-represented rare subsets so humans actually read them, you never treat the surfaced set as an unweighted vote count—you combine studies by their clinical/statistical weight, report by subgroup alongside each subset's share of the pool, and certify what may remain unread.

### How a rapid review & basic meta-analysis actually work (human budget vs. study weight)

In practice, the scarce budget in a rapid review is **human reviewer time** spent **screening abstracts, reading full texts, extracting outcome data, appraising Risk of Bias (RoB), and synthesizing the included studies** for a decision. Surfacing the right papers for humans to read is step one; turning those papers into a conclusion requires attaching **weight** to each study:

* **How a basic inverse-variance meta-analysis weights studies:** Each included study $i$ estimates a treatment effect $\hat{\theta}_i$ with within-study sampling variance $v_i = \text{SE}_i^2$ (roughly scaling as $1 / N_i$ with trial sample size / event count). A fixed-effect meta-analysis weights study $i$ by $w_i = 1 / v_i$; a **random-effects meta-analysis** (accounting for between-study heterogeneity $\tau^2$; DerSimonian & Laird, 1986; Higgins et al.) weights each study by:
  $$w_i = \frac{1}{v_i + \tau^2}, \qquad \hat{\theta}_{\text{RE}} = \frac{\sum_i w_i \hat{\theta}_i}{\sum_i w_i}$$
* **Why study weight matters in synthesis—and why we keep it *out* of primary screening scores:**
  1. **Synthesis (no vote-counting):** Even when interleaving deliberately brings rare subgroups into the human reading budget, a 1,000-patient low-RoB RCT and a 15-patient pilot case series do **not** get equal weight. Within each subgroup, inverse-variance weighting ($1/(v_i + \tau^2)$) plus RoB/GRADE naturally governs precision; across heterogeneous subgroups, meta-analysis tests for between-subgroup heterogeneity ($I^2, \tau^2$) and reports **subgroup-stratified forest plots** rather than collapsing distinct populations or drugs into one misleading average.
  2. **Do not weight the primary screening score or reading order by precision yet:** Under fixed-effect weighting, small trials carry tiny weight (e.g., the 3 smallest of 13 trials can hold only ~5% of total weight, or ~9% at $\tau^2 = 0.1$), which would re-introduce bias against rare-harm or minority-population trials—and true variance $v_i$ and $\tau^2$ are unknown until full-text outcome extraction anyway. Deduplicating multiple papers into **distinct trials** already prevents secondary letters/commentaries from inflating counts without introducing sample-size bias.
  3. **Post-screening secondary reporting:** `utility_curve` could be extended to study weights ($x_g(S_r) = \sum_{d \in S_r \cap \mathcal{R}} w_d m_g(d)$), and a safer use after screening is reporting **"share of information found" per subgroup** alongside plain **trial-level recall**.

### Cross-domain scope
The same fixed-budget evidence-selection structure recurs across domains:
* **Medicine & public health:** rapid reviews under tight deadlines (e.g., 1–2 week pandemic policy decisions; Tricco et al., 2020; Glasziou et al., 2020) where a pooled average alone can hide a missed patient population, rare adverse-event signal, or subgroup effect reversal.
* **E-commerce & streaming:** Amazon shopping slates (Teo et al., 2016; Ding et al., 2019), Netflix homepage calibration (Gomez-Uribe & Hunt, 2015; Steck, 2018), YouTube DPPs (Wilhelm et al., 2018), and comprehensive product review selection (Tsaparas et al., 2011).
* **Legal e-discovery & investigative journalism:** proportionality budgets / Early Case Assessment (Grossman & Cormack, 2013, 2015) and deadline-driven leak sensemaking (*Overview*; Brehmer et al., 2014).

*(Conceptually cross-domain; our empirical benchmarks target medical systematic/rapid reviews first.)*

### Where harm actually lives (important nuance)
Meta-epidemiological studies show that **pooled averages alone are not where the strongest harm lives**:
* **Norman et al. (2019)** (48 Cochrane diagnostic reviews) found ~1.3% average estimation error at ~70% recall under priority screening (within ~2% replication tolerance).
* **Marshall et al. (2019)** (2,512 Cochrane reviews) found that rapid shortcuts frequently change effect estimates substantially, but showed **no systematic directional bias** in the pooled average.
* **Cormack & Grossman (2015)** (*Multi-Faceted Recall of Continuous Active Learning*) showed that continuous active learning rarely misses facets of relevance *at high recall*.

The defensible risk is **at tight rapid-review cutoffs (5–10%)**—specifically **what an average hides**: missing a pre-specified clinical subgroup, a sparse/poorly reported stratum (Spiero et al., 2025), a rare harm signal, or a subgroup effect reversal.

---

## 2. Current Practice: Formal Tools vs. Prompting Frontier Models

Rapid reviews in 2025–2026 operate across two practices, and any new method must benchmark against *both*:

1. **Formal protocol-driven practice (Cochrane, NICE, HTA, & RAISE governance):**
   * **Tools:** Covidence, Rayyan, ASReview, EPPI-Reviewer, DistillerSR, Laser AI, Nested Knowledge.
   * **Workflow:** Lock a reproducible search denominator (PRISMA), apply operational shortcuts under deadlines (**hard cutoffs** on date, language, abstract completeness, or study design; single-reviewer screening), and run priority screening (`max`, `max_random`) with human verification under **RAISE**.
2. **Informal frontier-model & AI-search practice ("Just prompt Claude / Gemini / Deep Research"):**
   * **Tools:** Claude, Gemini Deep Research, ChatGPT Deep Research, Elicit, Undermind.
   * **Strengths:** Fast semantic orientation and strong structured text extraction with human verification.
   * **Recent 2026 benchmarks:** In **SciConBench** (Jung et al., 2026), the best deep research agent reached factual F1 = 0.337 under clean-room synthesis. In **CESS** (Xiao et al., 2026), adaptive evidence selection skewed conclusions over fixed pools—plain sequential IPW was worse than the uncorrected average (0.188 vs 0.174), while CESS's stabilized, model-assisted correction cut error by 9.2% against the raw average (0.158).

**Positioning:** Use LLMs (or classifiers) to **extract declared clinical facets** and score relevance over a **locked, reproducible pool**—while `evidence-aperture` governs **bounded anytime interleaving, residual recall lower bounds, and relevance-conditioned bias auditing**.

---

## 3. Metric Formulation & Principled Choice of Utility

In [Millard, Flach, & Higgins (2014)](https://link.springer.com/chapter/10.1007/978-3-662-44851-9_25), `rAUC` integrates recall over a budget prior $p(r)$ because **the stopping budget $r$ is unknown beforehand**. With subgroups, a single subgroup has a fixed size and suits only one budget; **interleaving** turns subgroups into an **anytime stream $\pi$** whose prefixes $S_r(\pi)$ transfer across budgets.

### Two distinct utility forms (and our pre-specified choice)
For a **single disjoint partition** $G = \{g_1, \dots, g_m\}$ (one facet at a time, deduplicated to **distinct trials** so multiple papers/commentaries from one trial don't inflate counts; multi-facet scores are averaged across facets):

1. **Early-discovery utility — Rate-weighted $\alpha$-nDCG** (Clarke et al., 2008; integrated over $p(r)$):
   $$U^{\alpha\text{-nDCG}}_{q^*}(S_r) = \sum_{g \in G^+} q_g^* \, \frac{1 - (1 - \alpha)^{x_g(S_r)}}{1 - (1 - \alpha)^{n_g}}$$
   *Answers:* **"Have we discovered at least 1–3 studies from each subgroup?"** Saturates rapidly after the first few exemplars per subgroup.
2. **Depth/distribution utility — Unified Hölder/Rényi $\text{rU}_{q^*, \gamma}$:**
   $$U_{q^*, \gamma}(S_r) = \frac{\sum_{g \in G^+} (q_g^*)^{1 - \gamma}\, x_g(S_r)^\gamma}{\sum_{g \in G^+} (q_g^*)^{1 - \gamma}\, n_g^\gamma}, \qquad \text{rU}_{q^*, \gamma}(\pi) = \int_0^1 U_{q^*, \gamma}\!\left(S_r(\pi)\right)\, p(r)\, dr$$
   *Answers:* **"Have we built depth across subgroups matching target $q^*$ as budget grows?"**
   * **Exact properties (per disjoint facet):**
     - Unique interior optimum at $K$ finds is $x_g = K \cdot q_g^*$ for every $\gamma \in (0, 1)$ (zero small-group size inversion).
     - Exact `rAUC` nesting at $\gamma = 1$ for every target $q^*$.
     - Exact Rényi/Bhattacharyya factorization when $q_g^* = n_g / N_+$: $(\text{Recall})^\gamma \cdot \exp(-(1-\gamma) D_\gamma(\hat{q}\,\|\,q^*))$.
   * **Important caveats:**
     - **Partition dependence:** Tempered ($q_g^* \propto p_g^{0.5}$) and equal ($q_g^* = 1/m$) targets depend on how categories are split (splitting a large group increases its combined share); only proportional ($q_g^* = p_g$) is partition-invariant.
     - **Single-facet scope:** When facets overlap across multiple one-hot columns, $\sum_g x_g \ne K$, so the exact identities apply per facet (and we normalize $q^*$ within each facet, then average across facets).

### Pre-specified metric choice (chosen before opening held-out reviews)
Because $\alpha$-nDCG and power-law $\text{rU}_{q^*, \gamma}$ can disagree on real reviews (in a 29-review SYNERGY+ check, simple turn-taking beat greedy under $\alpha$-nDCG by `+0.020` [95% CI `0.007` to `0.036`] while losing under power-law $\gamma=0.5$ by `-0.020`), we fix the hierarchy in advance:
* **Unified Go/No-Go primary benchmark metric:** **Trial-level** mean recall across published evidence strata ($\ge 3$ distinct trials) **averaged over $K \in \{25, 50, 100\}$** (excluding seed trials), **plus a separate pooled count of small strata (1–2 trials) missed entirely** (and reporting formal pre-specified subgroup axes separately).
* **Secondary rate-weighted curve utilities:** **$\alpha$-nDCG ($\alpha = 0.5$, early discovery)** and power-law **$\text{rU}_{q^*, 0.5}$** (tempered $\alpha = 0.5$ and equal $\alpha = 0$), alongside post-screening **"share of information found"** per subgroup where outcome data exist.

---

## 4. How Algorithms Solve This in Rapid Reviews: Stage 1 First, Then Discovery & Interleaving

Unlike a retrospective benchmark where all relevance labels $y$ are already known, a live rapid review starts with only the **review protocol**, 1–2 seed studies, and thousands of unread titles and abstracts. **Important reality check from our 5-review diagnostic:** **Stage 1 (finding what is relevant at all)** is currently the dominant bottleneck—a weak TF-IDF ranker learns the seed drug name rather than the clinical question. **Stages 2 & 3 (subgroup discovery + interleaving)** only earn their keep if they improve subgroup coverage *on top of a strong Stage 1 ranker* (evaluated in a 2×2 design).

1. **Stage 1 — Broad relevance map (breaking the 1-seed tunnel):**
   Training a bag-of-words classifier on a single seed study (e.g., one `umeclidinium/vilanterol` trial) makes it blind to lexically distant clinical subgroups (`tiotropium/olodaterol` or `Hodgkin's lymphoma`). A stronger protocol-grounded ranker (e.g., a **frozen zero-shot LLM scorer** reading protocol criteria + abstracts) must be tested first—both as a stronger Stage 1 and as the mandatory comparator.
2. **Stage 2 — Candidate subgroups *inside* the relevant evidence (extracted facets first; DSSD for unnamed gaps):**
   * **Start with protocol/LLM-extracted clinical facets** (drug/intervention, population, comparator, setting) extracted blindly from abstracts without seeing ground-truth labels.
   * **Reserve DSSD (van Leeuwen & Knobbe, 2012)** for the harder case where nobody knew which facet to ask for—e.g., prompting a human reviewer with coherent unscreened pockets (*"you have read no lymphoma trials; does this group belong?"*) rather than clustering 95% irrelevant noise.
3. **Stage 3 — Bounded Adaptive-Yield Interleaving (`run_aperture_search`):**
   Given declared or extracted facets, `run_aperture_search` interleaves records down an unknown budget—structurally close to **xQuAD** (Santos et al., 2010) with a **concave power + Empirical-Bayes yield novelty term**:
   $$\text{score}(d) = \hat{p}_t(y_d = 1 \mid x_d) \cdot \Big[(1 - w) + w \cdot \text{bonus}(d)\Big], \qquad \text{bonus}(d) = \frac{\Delta U^{\text{yield}}_{q^*, \gamma}(d \mid S_t)}{\text{gain\_cap}} \in [0, 1]$$
   * **Bounded `[0, 1]` bonus (`gain_cap` = maximum unthrottled marginal gain of any record in the pool at $c_g = 0$):** At default $w = 0.50$, a tagged high-need record receives at most $2\times$ the weight of an untagged record—preventing the sparse-facet failure mode of median normalization (which crashed recall from 65% to 17% when $<50\%$ of records were tagged) while preserving genuine decay as subgroups saturate or throttle.
   * **Per-facet normalization:** $q^*$ is normalized within each declared facet (`<facet>=<level>`) and averaged equally across facets so a 5-level facet never outweighs a 2-level facet.
   * **Cumulative Empirical-Bayes yield throttling:** Tracks hits and attempts per facet (`(prior * global_mu + cum_pos) / (prior + cum_att)`, default `yield_decay = 1.0`) so dead or exhausted facets lose turns smoothly toward `yield_floor`.
4. **Stratified Synthesis, Study Weights, & Budgeted Random Audit (`estimate_missed_relevant`):**
   * Report **subgroup-stratified findings weighted by meta-analytic precision $1/(v_i + \tau^2)$ and RoB/GRADE** alongside each subgroup's pool share—not unweighted counts or fragile step-level sequential IPW. (Two-phase design-based probability sampling removes most bias in simulation, but at 5–10% budgets only 2–3 relevant studies land in the probability sample, giving high RMSE and poor interval coverage.)
   * When certifying residual missed evidence with a separate random sample (Lewis, Yang, & Frieder, 2021), **charge the audit sample $m$ against total screening budget** and **lead with the 95% lower bound on recall** rather than the point estimate.
5. **Relevance-Conditioned FDR Bias Auditor (`audit_selection_bias` & `audit_external_shortlist`):**
   * Conditions strictly on `y == 1` with two-sided Fisher exact tests + Benjamini-Hochberg FDR ($q \le 0.05$). Verified to produce 0 false flags on an oracle screener and calibrated FPR on random screening.
   * **Power caveat:** At $N_+ \approx 40$ relevant studies, Fisher+BH detects a real 30%-vs-70% recall gap only ~20% of the time; when $N_+ < 20$ or missed positives $< 5$, `audit_selection_bias` returns an empty table with `df.attrs["underpowered"] = True` and `df.attrs["power_note"]` set so callers do not mistake low power for absence of bias.

---

## 5. Inside the Simulation: Causal Diagram (DAG) & Exact Assumptions

Because synthetic benchmarks encode their own assumptions, we make the exact data-generating process of [`simulator.py`](src/evidence_aperture/simulator.py) explicit as a causal DAG (cf. Millard et al., 2023 on selection-bias DAGs):

```mermaid
flowchart LR
    Y["Latent Relevance Y<br/>(P(Y=1) = 4%, N = 2,000)"]
    G["Latent Subgroup G<br/>(60% HIC RCT · 22% Cohort<br/>12% LMIC RCT · 6% Elusive)"]
    D["Exogenous Dead Facets<br/>(Stress test: 20% of pool,<br/>0% relevant)"]
    Seed["Initial Seed S_0<br/>(2 pos from Dominant HIC<br/>+ 4 random neg)"]

    X["Observed Text Embedding X ∈ R^24<br/>(Signal strength: 2.5 / 1.9 / 1.4 / 1.0<br/>+ Gaussian noise; 6 distractor clusters)"]
    F["Observed Facets F_obs<br/>(setting, design w/ 10% flip noise;<br/>stochastic rob & reporting)"]
    E["Held-Out Effect E & Polarity O<br/>(+0.45 / +0.25 / -0.10 / -0.25)<br/>UNOBSERVED BY ALL RANKERS"]

    S["Selection / Screening S_r ∈ {0,1}<br/>(Collider conditioned on at budget r)"]

    Y --> G
    Y --> X
    G --> X
    Y --> F
    G --> F
    Y -.-> E
    G -.-> E
    Y --> D

    X --> S
    F --> S
    D -.-> S
    Seed --> S

    style E fill:#fff0f3,stroke:#be123c,stroke-dasharray: 5 5
    style S fill:#fef6e4,stroke:#b45309,stroke-width:2px
    style D fill:#f4f2ee,stroke:#64748b,stroke-dasharray: 4 4
```

### Exact subgroup parameters (`default_mona_lisa_specs()`)

| Ground-Truth Subgroup $G$ | Share of $Y=1$ | Embedding Signal | True Effect $E$ (Held-Out) | Polarity $O$ (Held-Out) | `setting` (10% flip) | `design` (10% flip) | $P(\text{Low RoB})$ | $P(\text{Structured})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dominant_hic_rct` | 60% | `2.5` | `+0.45 ± 0.12` | `positive` | `HIC` | `RCT` | 0.80 | 0.82 |
| `secondary_cohort` | 22% | `1.9` | `+0.25 ± 0.18` | `positive` | `HIC` | `Observational` | 0.45 | 0.65 |
| `minority_lmic_conflicting` | 12% | `1.4` | `-0.10 ± 0.20` | `null_or_harm` | `LMIC` | `RCT` | 0.55 | 0.60 |
| `elusive_poorly_reported` | 6% | `1.0` | `-0.25 ± 0.22` | `null_or_harm` | `LMIC` | `CaseSeries` | 0.25 | 0.35 |

### Why selection bias happens in this DAG—and what the simulator assumes
* **Mechanism:** $G$ simultaneously lowers embedding separability (`2.5 → 1.0`), shifts observed facets $F_{\text{obs}}$, and reverses the held-out clinical effect $E$ (`+0.45 → -0.25`), while screening starts from `Seed` $S_0$ inside the dominant HIC cluster. Conditioning on $S_r = 1$ under greedy ranking, hard cutoffs, or salience proxies therefore under-samples LMIC and elusive strata even though **no observed facet deterministically leaks $E$ or $O$**.
* **Explicit limitations:** (1) Subgroup effects $E$ are strongly tied to observable facets $F_{\text{obs}}$; (2) text embeddings are synthetic unit-normalized Gaussian mixtures rather than real biomedical abstracts; (3) passing a simulator test only checks algorithmic sanity (e.g., boundedness, dead/sparse-facet safety)—it **never** proves real-world clinical benefit.

---

## 6. Evaluation: Honest Status & Pre-Specified 2×2 Go/No-Go Protocol

### A. Fresh-Seed Synthetic Sanity Check (40 untouched seeds `1000..1039`, `N=2000`, `prev=4%`, bounded `w=0.50`)

All single-start methods receive identical seeds (`2` dominant pos + `4` neg); `per_facet_greedy` receives `1` positive per `setting` stratum. All Aperture presets hold `gamma=0.45` and `diversity_weight=0.50` fixed so only `alpha` varies. **Honest reading of the table:** the default **`tempered` shows no gain over `greedy_max`** on these 40 fresh seeds (`Δ Mean Sub = -0.0004`, `Δ α-nDCG = +0.0051` [CI crosses 0]), and **`equal` gains about the same as `xQuAD`** (`Δ α-nDCG = +0.0189` vs `+0.0205`).

| Strategy | `rAUC@0.20` | `rU_aNDCG@0.20` (Primary) | `rU_temp@0.20` (Sens.) | `Recall@10%` | `Mean Sub@10%` | `Δ Recall vs Greedy` [95% CI] | `Δ Mean Sub vs Greedy` [95% CI] | `Δ α-nDCG vs Greedy` [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hard_filter_max` | 0.4945 | 0.6264 | 0.5989 | 0.5575 | 0.3451 | — | — | — |
| `llm_popularity_proxy` | 0.5074 | 0.5154 | 0.5668 | 0.5725 | 0.3052 | — | — | — |
| `greedy_max` | 0.5597 | 0.7240 | 0.6548 | 0.6316 | 0.4352 | ref | ref | ref |
| `embedding_mmr(0.65)` | 0.5198 | 0.7256 | 0.6290 | 0.6081 | 0.4303 | `-0.0234 [-0.033, -0.014]` | `-0.0049 [-0.022, +0.012]` | `+0.0017 [-0.016, +0.020]` |
| `xquad (w=0.50)` | 0.5542 | 0.7445 | 0.6574 | 0.6312 | 0.4392 | `-0.0003 [-0.009, +0.008]` | `+0.0040 [-0.007, +0.015]` | **`+0.0205 [+0.007, +0.034]`** |
| `aperture:proportional (α=1)` | 0.5616 | 0.7328 | 0.6594 | 0.6331 | 0.4353 | `+0.0016 [-0.004, +0.008]` | `+0.0001 [-0.006, +0.007]` | `+0.0089 [-0.002, +0.019]` |
| `aperture:tempered (α=0.5)` | 0.5613 | 0.7290 | 0.6574 | 0.6362 | 0.4348 | `+0.0047 [-0.001, +0.011]` | `-0.0004 [-0.009, +0.008]` | `+0.0051 [-0.002, +0.012]` |
| `aperture:equal (α=0)` | 0.5567 | 0.7429 | 0.6586 | 0.6338 | 0.4469 | `+0.0022 [-0.004, +0.008]` | **`+0.0117 [+0.001, +0.022]`** | **`+0.0189 [+0.006, +0.032]`** |
| `aperture:lens_equity_lmic` | 0.5530 | 0.7678 | 0.6619 | 0.6294 | 0.4575 | `-0.0022 [-0.009, +0.005]` | **`+0.0223 [+0.008, +0.037]`** | **`+0.0439 [+0.026, +0.062]`** |

### B. Dead-Facet & Sparse-Facet Stress Tests (40 fresh seeds; single-variable throttle ablation)

| Stress Test | Strategy | `rAUC@0.20` | `rU_aNDCG@0.20` | `rU_temp@0.20` | `Recall@10%` | `Mean Sub@10%` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **+2 Dead Facets** (20% of pool, 0% rel) | `greedy_max` (ignores facets) | **0.5597** | 0.7240 | 0.6548 | **0.6316** | 0.4352 |
| | `xquad (+2 dead)` | 0.5514 | **0.7421** | 0.6547 | 0.6312 | **0.4427** |
| | `aperture:tempered` (no throttle) | 0.5382 | 0.7323 | 0.6437 | 0.6141 | 0.4334 |
| | `aperture:tempered` (+ yield throttle) | 0.5558 | 0.7341 | **0.6554** | 0.6294 | 0.4354 |
| | `aperture:equal` (no throttle) | 0.5351 | 0.7384 | 0.6433 | 0.6078 | 0.4298 |
| | `aperture:equal` (+ yield throttle) | 0.5508 | 0.7380 | 0.6535 | 0.6209 | 0.4374 |
| **2 Sparse Facets** (`LMIC` + `CaseSeries`, <50% tagged) | `greedy_max` | **0.5597** | 0.7240 | **0.6548** | **0.6316** | 0.4352 |
| | `xquad (2 sparse)` | 0.5352 | 0.7634 | 0.6451 | 0.6206 | 0.4598 |
| | `aperture:tempered_bounded` | 0.5386 | **0.7728** | 0.6508 | 0.6228 | **0.4712** |

*(Before replacing median normalization with bounded `gain_cap`, declaring only `setting=LMIC` + `design=CaseSeries` crashed recall to `~17%`.)*

* **Controlled Causal Realistic-Abstract Benchmark ([`benchmarks/synth_realistic_v1/`](benchmarks/synth_realistic_v1/README.md), `1,600` locally generated PubMed-style titles & abstracts, `CC-BY-4.0`):** Because Gaussian vectors in `simulator.py` cannot run real text rankers or blind Subgroup Discovery (DSSD) from prose, `src/evidence_aperture/synthetic_papers.py` + `experiments/generate_synthetic_corpus.py` sample structured clinical study cards from 4 explicit causal DAGs (`400` records each: `40` relevant across planted subgroups, `100` hard near-miss PICOS distractors, `260` background) and render them locally via Apple Silicon MLX (`mlx-community/Qwen2.5-7B-Instruct-4bit`, `0` template fallbacks, `0` schema-token leaks). Scenarios test unnamed Spiero sparse-reporting bias (`SYN01`), declared multi-arm imbalance (`SYN02`), unnamed elderly-CKD harm reversal + 2-trial pediatric stratum (`SYN03`), and RCT study-design bias + orthogonal surface distractors (`SYN04`). On baseline checks (`baseline_diagnostic.json`), `TF-IDF greedy` hits **`0.0%` worst-subgroup recall at `K=25` on all 4/4 scenarios** (`2.80 mmHg` pooled error in `SYN01`; elderly-CKD harm reversal missed in `SYN03`), and `MedCPT-CE` reproduces its real-world RCT preference (`94.4%` RCT vs `0.0%` all other designs at `K=50` in `SYN04`). *(Anti-circularity rule: evaluate distinct model families — never `Qwen2.5` — as screeners/DSSD on `synth_realistic_v1`.)*

### C. Real SYNERGY+ Reviews (v4.0, `synergy-dataset==2.3`): Honest Status
* **No version of Aperture beats plain `greedy_max` on real SYNERGY+ bibliographic facets yet.**
* In an independent 43-review SYNERGY+ v4.0 sweep (2 seeds each, `gamma` and `diversity_weight` held fixed across `alpha`, all 30–34 bibliographic facets), `greedy_max` achieved `58.3%` recall@10% and `0.631 rU_eq`, versus `proportional` (`57.0% / 0.617`), `tempered` (`56.4% / 0.626`), `equal` (`53.3% / 0.621`), and `xquad` (`55.2% / 0.616`). Tempered beat equal by `+3.1` pts recall (95% CI `1.4` to `4.8`), and curating down to `era`/`region`/`topic` on 46 reviews did not rescue equal (`-6.1` pts recall vs greedy); bounded scoring narrowed the gap to `-0.008` on `rU_eq` vs greedy without closing it.
* Meanwhile, simple turn-taking over `era`/`region`/`topic` *did* beat greedy on 29 reviews under **$\alpha$-nDCG** (`+0.020`, 95% CI `0.007` to `0.036`) while losing under power-law $\gamma=0.5$ (`-0.020`).
* SYNERGY+ facets are **bibliographic** (era, region, OpenAlex topic), and small individual reviews (`Appenzeller-Herzog_2019`: 8 pos; `Bos_2018`: 6 pos; `Walker_2018`: 64 pos at 95% greedy recall) are too small or too easy to test clinical subgroup harm or run powered selection-bias audits.

### D. First 5-Review Clinical Subgroup Diagnostic (CLEF TAR Training/Intervention Split; Testing Split Untouched)

Existing TAR benchmarks (`CLEF TAR`, `SYNERGY+`, `SIGIR 2017`) were not constructed with trial-level pre-specified clinical subgroup labels—so part of building a valid benchmark is constructing transparent PMID-keyed trial codings. For our 5-review diagnostic on the **CLEF TAR 2019 Training/Intervention** split (8,301/8,306 PubMed abstracts), we committed our author-coded PMID-keyed paper + approximate trial groupings in [`experiments/clef_train_subgroups.json`](experiments/clef_train_subgroups.json) and the reproducible runner in [`experiments/run_clef_killtest.py`](experiments/run_clef_killtest.py) (10 dominant-seed runs, seeds strictly excluded):

| Cochrane Review (Training) | Pool / Papers+ / ~Trials+ | Author-Coded Clinical Groupings (Protocol Source Note) | TF-IDF `greedy_max` Post-Seed Trial Recall (`dominant_seed`) | Takeaway |
| :--- | :---: | :--- | :--- | :--- |
| **`CD012930`** (LABA/LAMA COPD) | 740 / 19 / 17 | `UMEC/VI` (8p/8t), `QVA149` (5p/5t), `tiotropium/olodaterol` (6p/4t) *(author-coded; CLEF protocol extract names ICS use)* | **@5%:** `95.7%` UMEC/VI vs `0.0%` tio/olo & `2.0%` QVA149; **@10%:** `100%` vs `60%` & `60%` | TF-IDF greedy missed these subgroups in this review |
| **`CD008018`** (GnRH ovarian failure) | 739 / 13 / 12 | Breast (`other` 5p/5t, `goserelin` 3p/3t, `triptorelin` 3p/2t) vs `hodgkin_lymphoma` (2p/2t) *(author-coded; protocol covers malignant/non-malignant)* | **@10%:** `80–100%` breast vs `0.0%` `hodgkin_lymphoma` *(note: independent rebuild got 10–20% depending on settings)* | TF-IDF greedy missed rare Hodgkin subgroup in this review |
| **`CD005139`** (Anti-VEGF AMD) | 5,392 / 68 / 27 | `bev vs ran` (32p/11t), `ran vs ctrl` (23p/9t), `pegaptanib` (10p/5t), `bev vs ctrl` (3p/2t) *(agent/comparison from protocol)* | **@5%:** `60–73%` ran/bev vs `36%` pegaptanib trials & `50%` bev/ctrl; **@10%:** `73–80%` vs `56%` & `55%` | Trial deduplication matters: 68 papers = ~27 distinct trials/reports |
| **`CD012347`** (Psychotherapy COPD) | 1,098 / 11 / 10 | `CBT` (5p/5t), `non-CBT` (4p/4t), `telephone CBT` (2p/1t) *(author-coded; telephone CBT is 1 trial)* | **@5%:** `75–100%` CBT vs `37.5%` non-CBT; **@10%:** `100%` vs `75%` | Moderate gap @5%; small review (10 trials) |
| **`CD010778`** (Chondrosarcoma) | 339 / 18 / 18 | `resection vs curettage` (8), `phenol/alcohol` (4), `cement/other` (4), `cryosurgery` (2) *(surgical/adjuvant from protocol)* | **@5%:** `10–43%`; **@10%:** `71–83%` ($\ge 3$ trials) vs `45%` cryosurgery (2 trials) | Small review; shared vocabulary |

**Key lesson (why Stage 1 vs Stage 2/3 must be separated in a 2×2 design):**
* **This diagnostic shows a *weak TF-IDF ranker* misses subgroups—it does not yet prove a diversity algorithm is needed.** An independent third-round check showed that a simple protocol-criteria keyword filter followed by ordinary `greedy_max` reached `100%` recall in both `CD012930` and `CD008018` at 10% budget without declaring any subgroups (and MedCPT protocol similarity alone found 100% of `CD008018` at 10%, though 0% of `CD012930`).
* **Encouraging signal at tight budgets (5%)—level with `xQuAD`:** On `CD012930` and `CD008018` at 5% budget with clean drug/cancer facets, bounded Aperture (`64–65%` full pool, `77%` after filter on `CD012930`; `70–85%` after filter on `CD008018`) improved over `greedy_max` (`33%`/`70%` and `34%`/`62%`), performing roughly level with `xQuAD` (`52%`/`75%` and `47%`/`89%`). Meanwhile, purely unsupervised TF-IDF clustering still lost to `greedy_max` on the 5-review macro-average (`trial_msub_ge3@10%`: `76.4%` vs `78.4%`; `trial_rec@10%`: `73.9%` vs `76.2%`).

### E. Candidate 31-Review Strictly `CC-BY-4.0` Clinical Evidence-Strata Benchmark (`benchmarks/ccby_v1/`, `v1.2-test-expanded`) & Dev-6 LLM Probe

An audit of all 38 CLEF TAR 2019 Intervention Cochrane reviews found **`0 / 38` strictly `CC-BY`** (`2 / 38` `CC-BY-NC`, `36 / 38` copyrighted Wiley/Cochrane archive), and all 38 date from 2013–2019. We constructed and XML-audited **[`benchmarks/ccby_v1/`](benchmarks/ccby_v1/README.md)** directly from Europe PMC / NCBI PMC strictly `CC-BY-4.0` JATS XMLs and reconstructed NCBI PubMed pools:

* **Scale, XML Verification, & Honest Scope (`v1.2-test-expanded`, candidate under audit):**
  * **31 strictly `CC-BY-4.0` clinical systematic reviews** (`10 pre_cutoff` 2022–2024 Cochrane + `21 post_cutoff` 2025–2026: 1 Cochrane + 20 non-Cureus peer-reviewed journals), spanning **43,596 PubMed pool records** (`43,294 / 43,294` unique PubMed records retrieved locally: `39,719` with abstract, `3,575` without abstract; median $N=1,146$) and **660 in-pool trials** (`660 / 709` PubMed-indexed = `93.1%`, range `80.0%–100.0%`; `660 / 757` all included trials = `87.2%`, range `63.2%–100.0%`).
  * **Locked Dev / Test split (`6 Dev` / `25 Test`, with `16` post-cutoff Test reviews):**
    * **`dev_6_probed` (`6` reviews):** the 6 reviews previously probed with single-pass `flash_lite`.
    * **`test_14_unseen_by_llm` (`14` reviews; `9` pre-cutoff, `5` post-cutoff):** original XML-repaired reviews unseen by any LLM (TF-IDF diagnostics were previously run on the original 20).
    * **`test_2026_untouched` (`11` reviews; `11` post-cutoff 2026):** freshly curated 2026 `CC-BY-4.0` reviews (`10,286` pool records, median $N=1,002$; `164/169` PubMed-indexed trials = `97.0%`; `164/174` all trials = `94.3%`; `166/166` XML-verified links) with **zero ranker runs (neither TF-IDF nor LLM)** — reserved strictly for the single-shot 2×2 Go/No-Go evaluation.
  * **XML-verified links & published evidence strata:** All 31 reviews are verified directly against their source JATS XMLs (**`843 / 843` in-pool trial–PMID links verified, `0` unverified** via `experiments/verify_ccby_against_xml.py`; `21/21` pytest checks passing). Each primary axis is explicitly typed in `manifest.json` with a verbatim `source_sentence`: **4 formal pre-specified subgroup axes with interaction/moderation tests** (`CD013456` $P<0.001$, `PMC13833929` $P=0.004$, `PMC13853989` $p=0.011$, `PMC13846325` $p=0.0115$), **5 exploratory subgroups**, **10 published subgroup analyses**, **1 methodological stratification** (`PMC13739964`), and **11 comparison / treatment-arm evidence strata** (`2/31` reviews carry exact XML 2×2 outcome data: `PMC13739964` and `PMC13610895`).
  * **Important confounds disclosed upfront:** (1) `pre_cutoff` (`10/10` Cochrane, median $N=1,720$) vs `post_cutoff` (`1` Cochrane + `20` non-Cochrane, median $N=1,002$) is confounded with journal style and pool size, so percentage-budget pre/post contrasts should not be read as memorization; (2) `protocol` PICOS fields were written from the finished reviews and name primary-axis values in `22/31` reviews (`9/31` do not), so facets extracted from them are **declared facets shared across all methods**, not blind discovery.
* **Original 20-Review TF-IDF Baseline Diagnostic (`dev_6_probed` + `test_14_unseen_by_llm`; `10 seeds/review`, `experiments/run_ccby_benchmark_diagnostic.py`, which excludes `test_2026_untouched` by default; `worst_ge3` strictly counts qualifying $\ge 3$-trial strata):**
  * **Primary unknown-budget composite (`K_avg(25,50,100)`):** `greedy_max` reaches `55.2%` trial recall `[45.6, 64.1]` and `53.0%` `sub_ge3` `[43.3, 62.3]` (`55.1%` pre vs `50.9%` post), versus `protocol+greedy` (`48.2%`) and `protocol_tfidf` (`37.4%`).
  * **At fixed human budgets (`greedy_max`):** `K=25`: `sub_ge3 = 28.9%` (`worst_ge3 < 25%` in `14/20`); `K=50`: `52.8%` (`55.3%` pre vs `50.2%` post; `worst_ge3 < 25%` in `8/20`); `K=100`: `77.4%` (`5/20`). At relative budgets: `5%` → `55.8%` `sub_ge3` (`worst_ge3 < 25%` in `7/20`); `10%` → `78.8%` (`3/20`).
* **20-Review Title-Only Recognition Probe Scored Against Included Trials:**
  * `pre_cutoff` (2022–2024 Cochrane): `flash_lite` self-reported familiar on `2/10` (`CD015207`: `2/26` truth trials matched; `CD012623`: `1/10` matched); `flash` self-reported familiar on `2/10` (`CD015207`: `8/26` matched; `CD004065`: `15/41` matched). `post_cutoff` (2025–2026): `0/10` familiar / `0` recalled trials for both models. *(Caveat: this tests review-level recognition only and does not rule out primary-trial memorization, since post-cutoff reviews mostly cite pre-cutoff trials.)*
* **Dev-6 Single-Pass `flash_lite` Probe (`9,985 / 10,000` repaired pool records scored; PMID-only score maps committed under `benchmarks/ccby_v1/dev_flash_lite_scores/`, recomputed via `experiments/rescore_dev_llm_summary.py`):**

| Dev Review (`Split`, $N$) | Top Group $\ge 90$ (`pos / distinct`) | `avgK(25,50,100)` `sub_ge3` | `5%` (`sub_ge3`, worst $\ge 3$) | `K=25` (`sub_ge3`, worst $\ge 3$) | `K=50` (`sub_ge3`, worst $\ge 3$) | `K=100` (`sub_ge3`, worst $\ge 3$) |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `PMC13567361` (`post`, 341) | 16 (9/9) | **100.0%** | 100.0% (100%) | 100.0% (100%) | 100.0% (100%) | 100.0% (100%) |
| `PMC13853989` (`post`, 2,313) | 61 (9/9) | 84.2% | 100.0% (100%) | 60.5% (`India`: 55%) | 92.2% (`India`: 88%) | 100.0% (100%) |
| `PMC13739964` (`post`, 286) | 45 (23/27) | 86.5% | 50.0% (`retro`: 29%) | 75.3% (`retro`: 57%) | 89.8% (`prosp`: 80%) | 94.2% (`prosp`: 88%) |
| `CD015443` (`pre`, 3,046) | 106 (26/27) | 64.9% | 100.0% (100%) | 33.1% (`cytotoxic`: 22%) | 63.7% (`cytotoxic`: 52%) | 98.1% (`cytotoxic`: 97%) |
| `PMC13765097` (`post`, 454) | 63 (20/48) | 39.7% | 19.5% (`curcumin`: 0%) | 22.5% (`curcumin`: 0%) | 37.9% (`omega_3`: 25%) | 58.6% (`omega_3`: 45%) |
| `CD015364` (`post`, 3,560) | 314 (124/137) | 34.4% | 87.1% (`4v`: 70%) | 17.5% (`cecolin_2v`: 2%) | 30.6% (`cecolin_2v`: 18%) | 55.1% (`4v`: 43%) |

**What this Dev-6 probe actually shows (and what it does not):**
* **Observation, not a universal law:** Single-pass `flash_lite` ties many records at $\ge 90$, and tight budgets cut into those ties. When *every* relevant record scores $\ge 90$, reading the whole top group finds them all (`PMC13567361`, `PMC13853989`). When relevant records sit *outside* the top group, reading past $M_{90}$ still misses them (`PMC13765097`: only 57% of trials found at $K=100$ despite $M_{90}=63$, because 28/48 positives scored $<90$ — a Stage 1 ranking failure).
* **Uneven coverage depends on the ranker:** On `PMC13765097`, curcumin came late under `flash_lite` (`0%` at $K=25$, `32%` at $K=50$, best-found at `73%` by $K=100$), whereas an independent Round 4 MedCPT cross-encoder check found curcumin early (`36%` at $K=25$) and left omega-3 at `0%` instead. On `PMC13739964`, both `flash_lite` and MedCPT ranked RCTs ahead of retrospective cohorts early (though RCTs number only 3–4 trials).
* **Magnitude of Stage 1 ranker gap on Dev-6 (note unequal seeds/feedback: zero-shot LLM vs 1-seed active TF-IDF):** `flash_lite` minus `greedy_max` on `sub_ge3` averaged **`+25.2` pts** (range `0.0` to `+46.2`) at `5%`, **`+22.8`** (`+12.5` to `+47.9`) at `K=25`, **`+20.7`** (`0.0` to `+32.3`) at `K=50`, and **`+13.0`** (`0.0` to `+39.7`) at `K=100` — confirming why Stage 1 ranker strength must be held fixed in a 2×2 test.

* **Step 3 Dev-6 Stronger-Ranker & Shuffled Multi-Pass Check (`dev_step3_ranker_comparison.json`; strictly `dev_6_probed` only, 0 of 25 Test reviews touched):**

| Stage-1 Ranker (Dev-6 Macro, $N=6$) | `AvgK(25,50,100)` `sub_ge3` | `AvgK` Trial Rec | `K=25` `sub_ge3` | `K=50` `sub_ge3` | `K=100` `sub_ge3` | `K=25` Worst $\ge 3$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `medcpt_ce_title` (open neural, title-only) | 32.8% | 30.7% | 12.7% | 34.2% | 51.5% | 4.2% |
| `bge_reranker_v2_m3` (open neural, PICOS) | 37.2% | 35.5% | 27.9% | 35.3% | 48.3% | 17.5% |
| `medcpt_ce_picos` (open neural, PICOS) | 43.2% | 43.0% | 24.1% | 42.5% | 63.1% | 7.5% |
| `tfidf_greedy_max` (1-seed active learning) | 49.4% | 52.2% | 28.6% | 48.3% | 71.3% | 18.3% |
| `g35_flash_lite_1pass_full` (bare API, 0 missing) | 67.6% | 66.1% | 50.6% | 66.5% | 85.8% | 38.2% |
| `flash_lite_1pass_550c` (2026-12-25 probe) | 68.3% | 68.4% | 51.5% | 69.0% | 84.3% | 39.3% |
| `g35_flash_lite_best_avail` (3p×3, 2p×2, 1p×1) | **71.8%** | **70.9%** | 52.9% | **73.4%** | **89.1%** | 37.7% |
| `flash_lite_550c + medcpt_ce` (exact tie-break) | **72.2%** | **73.2%** | **58.4%** | 73.2% | 85.1% | **40.6%** |

  * **Shuffled multi-pass averaging monotonically improves bare-API `gemini-3.5-flash-lite` (`0 / 197` trials memorized, 0 missing records):** On the 5 Dev reviews with $\ge 2$ passes, `1-pass → 2-pass` lifts `AvgK Sub` **`72.1% → 76.1%` (`+4.0 pts`; `K=50` `+7.1 pts`)**; on the 3 small post-cutoff reviews with 3 passes, `1-pass → 2-pass → 3-pass` rises **`68.5% → 72.4% → 74.0%` (`+5.5 pts`, `+8.2 pts` on the two non-ceiling reviews)** while multiplying unique top-100 score levels 2–4×.
  * **Open neural cross-encoders fail standalone on multi-criterion Cochrane pools (`0%–8.7%` on `CD015443` / `CD015364`), even with `title_only` queries (`32.8%`).** Breaking ties inside multi-pass `gemini-3.5-flash-lite` with MedCPT *hurt* (`71.8% → 69.8%`) because weak neural scores degrade well-calibrated LLM scores on `CD015364`.
  * **Stronger frontier model (`gemini-3.5-flash`, bare API, 20 RPD Free Tier cap):** Completed Pass 1 on `PMC13739964` (`286/286`, `0/29` memorized) and jumped to **`93.0%` `AvgK Sub`** (`K=50` & `K=100`: **`100.0%`**) vs `73.8%` for 3-pass `gemini-3.5-flash-lite` (`+19.2 pts`).
  * **Remaining gaps justify testing interleaving in Step 4:** Small-trial reviews hit 100% at $K \ge 50$ once ranked well (`PMC13567361`, `PMC13853989`, `PMC13739964` under `gemini-3.5-flash`), but tight budgets ($K=25$) and trial-dense reviews keep large stratum disparities even after multi-pass/frontier ranking: `PMC13765097` 3-pass (`K=50`: `resveratrol` 73.3% vs **`omega_3` 22.5%**), `CD015443` 2-pass (`K=25`: `ivig`/`s1p` 100% vs **`cytotoxic` 5.0%**), `CD015364` (`K=100`: `9v` 100% vs **`2v_cervarix` 38.4%**), and `gemini-3.5-flash` on `PMC13739964` at `K=25` (`RCT` 100% vs **`prospective_cohort` 53.0%**).

* **Unified Evidence Aperture vs. Official `pysubgroup` 2.0.0 (`ps.DSSD`, `ps.BeamSearch`) & Classic SD across All 5 Representation Tracks & All Metrics (`synth_realistic_v1` & Real `ccby_v1` Dev-6; 0 / 25 Test reviews touched):**
  Because classical tabular DSSD (van Leeuwen & Knobbe, 2012) operates on fixed tables and outputs an unordered rule set rather than a budget-transferable ranking, we built and benchmarked the full **Evidence Aperture** pipeline in [`src/evidence_aperture/propositionalize.py`](src/evidence_aperture/propositionalize.py) and [`src/evidence_aperture/dssd.py`](src/evidence_aperture/dssd.py):
  1. **Soft Transformer Wordification (`soft_transformer_wordify` + `MedCPTBiEncoder`):** Inspired by Wordification and [`transformer_propositionalization`](https://github.com/samwalrus/transformer_propositionalization), embeds documents (`ncbi/MedCPT-Article-Encoder`) and bare clinical witems (`ncbi/MedCPT-Query-Encoder`), semantically merges synonyms within open clinical facets (cosine $\ge 0.86$), and computes self-calibrated continuous soft memberships $m_{d,c} \in [0, 1]$ across all $N$ records (plus an imputed tabular `hard_df` that also upgrades classical `pysubgroup.DSSD`).
  2. **Scale-Normalized Soft Language Bias (`SoftBiasLens`):** Adapts [`soft-bias-sd`](https://github.com/samwalrus/soft-bias-sd) via a prevalence-invariant multiplicative log-prior $\exp(-\lambda_{\text{facet}} c(g) - \lambda_{\text{repeat}} \max(0, r_a - 1) - \lambda_{\text{depth}}(|g|-1))$ — yielding an exact finite override ratio (e.g., `1.53×` for `sample_size_bin` vs `intervention_substance`) that never collapses into a hard filter at low prevalence.
  3. **Direct Expected-`rU` Discovery & Anytime Ranking (`discover_soft_aperture_subgroups` + `rank_direct_expected_ru` + `active_evidence_aperture_screen`):** Directly maximizes row-normalized expected marginal gain under our continuous curve utilities (`rU_aNDCG` or Hölder `rU_{q*, gamma}`) with Bayesian dead-subgroup decay, evaluated on exact trial-level continuous curves (`evaluate_trial_utility_curves` in `benchmark.py`, nesting Millard's `rAUC` at $\gamma=1$).

  **A. Head-to-Head Across Official `pysubgroup` 2.0.0, Classic SD, and Evidence Aperture (`N=4` `synth_realistic_v1` & `N=6` Real Dev-6):**

| Method (Equalized Active & 0-Feedback; Blind — Zero Hidden Labels) | Synth (`soft_hybrid_medcpt`) `AvgK Sub` | Synth `rU_aNDCG` | Synth `rU_temp` | Synth `K=25 Wst` | Real Dev-6 (`soft_clinical_medcpt`) `AvgK Sub` | Real `rU_aNDCG` | Real `rU_temp` | Real `K=25 Wst` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage1_alone` (strong Stage-1 ranker alone) | 51.5% | 0.6283 | 0.6366 | 0.0% | 71.8% | **0.8370** | **0.7482** | 36.1% |
| `embed_kmeans_rr` (MedCPT spherical k-means) | 47.4% | 0.6450 | 0.6104 | 0.0% | 70.4% | 0.8211 | 0.7299 | **45.5%** |
| `pysubgroup_beam_rr` (official `ps.BeamSearch`) | 52.1% | 0.6322 | 0.6407 | 0.0% | 70.3% | **0.8416** | 0.7449 | 31.2% |
| `pysubgroup_dssd_rr` (official `ps.DSSD`, full pool) | 51.2% | 0.6244 | 0.6357 | 0.0% | 68.7%* | 0.8040 | 0.7237 | 31.8% |
| `pysubgroup_dssd_plaus_rr` (`ps.DSSD`, plausible slice) | 52.3% | 0.6255 | 0.6386 | 0.0% | 70.0% | 0.8217 | 0.7338 | 33.5% |
| `active_greedy` (equalized active feedback) | 66.0% | 0.7118 | 0.7362 | 0.0% | 71.7% | 0.7932 | 0.7443 | 32.5% |
| `active_pysubgroup_dssd` (official `ps.DSSD`, active) | 68.3% | 0.7115 | 0.7365 | 0.0% | 70.2%* | 0.7915 | 0.7357 | 38.1% |
| `active_dssd_doc_aperture` (hard 2-scale Doc-DSSD) | 66.5% | 0.7571 | 0.7334 | 9.2% | 71.0%† | 0.8163 | 0.7336 | 30.4% |
| **`active_ea_soft_andcg`** (Evidence Aperture, `α-nDCG`, clinical lens) | 65.6% | **0.7770** | 0.7241 | 8.7% | **73.1%** | 0.8010 | 0.7252 | **40.9%** |
| **`active_ea_soft_holder`** (Evidence Aperture, Hölder `rU`, clinical lens) | **68.9%** | **0.7656** | **0.7554** | **12.5%** | 69.6% | 0.7852 | 0.7268 | 38.9% |
| **`active_ea_soft_flat`** (Evidence Aperture, flat lens ablation $\lambda=0$) | 63.4% | 0.7564 | 0.7169 | 7.3% | **72.7%**† | **0.8319** | **0.7406** | 37.1% |
| `oracle_axis_rr` (hidden-axis upper bound) | 91.7% | 0.9418 | 0.8663 | 39.2% | 93.2% | 0.9500 | 0.8858 | 69.0% |

  *\*On raw un-wordified `llm_clinical` (3,000+ `"unknown"` rows), official `pysubgroup.DSSD` crashed to `64.9%` (`0-fb`) and `64.4%` (`active`; `K=25 Sub 43.0%`, `K=25 Wst 19.2%`). MedCPT Soft Wordification rescued official `active_pysubgroup_dssd` by `+5.8 pts` to `70.2%` (`K=25 Sub +11.9 pts`, `K=25 Wst +18.9 pts`). †On `llm_clinical` (`TfidfSvd` soft wordification), `active_dssd_doc_aperture` reached `73.3%` (`rU_aNDCG 0.8303`, `K=25 Sub 59.0%`), `active_ea_soft_flat` reached `73.5%`, and `active_ea_soft_andcg` reached `45.2%` `K=25 Worst`.*

  **B. All 5 Representation Tracks on `synth_realistic_v1` (Consistent 5-for-5 Evidence Aperture Win) + Meta-Analysis Impact:**

| Representation Track (`synth_realistic_v1`, `N=4`) | `active_greedy` (`AvgK Sub / rU_aNDCG / rU_temp / K=25 Wst`) | `active_pysubgroup_dssd` (`ps.DSSD`) | **`active_ea_soft_holder` (Evidence Aperture)** | `SYN01` Pooled Error @ `K=25` (`stage1 / active_greedy / EA`) |
| :--- | :---: | :---: | :---: | :---: |
| `tfidf_concepts` (zero-LLM hard concepts) | `67.2% / 0.7015 / 0.7320 / 0.0%` | `66.5% / 0.7103 / 0.7299 / 0.0%` | **`70.1% / 0.7510 / 0.7445 / 7.1%`** | — |
| `soft_tfidf_medcpt` (zero-LLM MedCPT Soft Wordif.) | `65.7% / 0.6932 / 0.7253 / 0.0%` | `65.9% / 0.6873 / 0.7169 / 0.0%` | **`68.7% / 0.7571 / 0.7448 / 9.7%`** | — |
| `llm_clinical` (9-col `Llama-3.1` + TfidfSvd soft) | `66.0% / 0.6918 / 0.7231 / 0.0%` | `67.3% / 0.7137 / 0.7319 / 0.0%` | **`69.1% / 0.7674 / 0.7466 / 17.4%`** | `2.99 / 2.56 /` **`0.09 mmHg`** |
| `soft_clinical_medcpt` (9-col + MedCPT Soft Wordif.) | `65.4% / 0.6921 / 0.7231 / 0.0%` | `66.3% / 0.7037 / 0.7261 / 0.0%` | **`68.8% / 0.7512 / 0.7415 / 6.2%`** | — |
| `soft_hybrid_medcpt` (9-col + TF-IDF + MedCPT) | `66.0% / 0.7118 / 0.7362 / 0.0%` | `68.3% / 0.7115 / 0.7365 / 0.0%` | **`68.9% / 0.7656 / 0.7554 / 12.5%`** | `2.99 / 2.93 /` **`1.53–2.04 mmHg`** |

  * **Honest synthesis of findings & limitations (Dev-6 & `synth_realistic_v1`):**
    1. **Consistent synthetic gain across all 5 tracks (including zero-LLM!):** `active_ea_soft_holder` beats both `active_greedy` and official `pysubgroup.DSSD` on all 5/5 representation tracks (`+2.9` to `+3.4 pts` `AvgK Sub`, `+0.050` to `+0.076` `rU_aNDCG`, `+0.013` to `+0.024` `rU_temp`, `6.2%–17.4%` vs `0.0%` `K=25 Worst`) with virtually zero `rAUC@100` loss (`0.7000` vs `0.7015` on `soft_hybrid_medcpt`) and slashes `SYN01` pooled blood-pressure error at `K=25` from `2.99` (`stage1`) / `2.56 mmHg` (`active_greedy`) down to **`0.09 mmHg`**.
    2. **Real Dev-6 (`N=6`) rescues monoculture collapse & improves tight-budget floors, but gains over frozen `stage1_alone` are still modest:** Active greedy loses `-0.042` on `rU_aNDCG` vs `stage1_alone` (`0.7947` vs `0.8370`) and collapses on `CD015364` (`45.3% → 30.7%–35.2%`); Evidence Aperture rescues `CD015364` (`49.1%` `active_ea_soft_flat`, `46.5%` `active_dssd_doc_aperture`), lifts `CD015443` (`67.7% → 75.4%–79.5%`), breaks the `PMC13765097` single-column pileup (`48.1% → 50.4%–52.9%`), and raises `K=25 Worst` to `40.9%–45.2%` (vs `32.5%` `active_greedy` / `36.1%` `stage1_alone`). However, zero-LLM TF-IDF tracks (`tfidf_concepts`, `soft_tfidf_medcpt`) still trail `stage1_alone` on real Dev-6 (`66%–71%` vs `71.8%`), every blind method misses the 2-trial `SYN03` pediatric stratum at $K \le 50$ (`min_plaus_mass = 2.5`), and soft-bias vs flat-lens trade-offs differ between noisy synthetic Stage-1 (`clinical_default` wins by `+1.6` to `+2.2 pts`) and high-precision real Dev-6 (`flat` wins `rU_aNDCG`, `clinical_default` wins `K=25 Worst`). Nothing is proven until the single-shot 25-review Test run.

### F. Pre-Specified 2×2 Go/No-Go Benchmark Protocol (Next Milestones)
Algorithm tuning remains paused. Work proceeds in three strict steps:

1. **Untouched Test set expanded (`Done` in `v1.2-test-expanded`):** Kept the 6 probed reviews as **`dev_6_probed`**, kept the 14 LLM-unseen reviews untouched (`test_14_unseen_by_llm`), and added **11 fresh strictly `CC-BY-4.0` 2026 reviews** (`test_2026_untouched`, zero TF-IDF or LLM runs) under our XML-verified pipeline (`843/843` verified links, `0` unverified) — giving **25 unseen Test reviews (`16` post-cutoff)** with real statistical power.
2. **Dev-only stronger-ranker & multi-pass check (`Done` on `dev_6_probed`):** Tested `MedCPT-Cross-Encoder` (PICOS & `title_only`), `BAAI/bge-reranker-v2-m3`, bare-API shuffled full-abstract multi-pass `gemini-3.5-flash-lite` (zero missing, `0/197` memorized), and `gemini-3.5-flash` Pass 1 (`PMC13739964`: `93.0%`). Confirmed multi-pass LLM averaging beats hybrid neural tie-breaking and that meaningful stratum disparities persist at tight budgets / trial-dense reviews (`K=25`, `PMC13765097`, `CD015443`, `CD015364`).
3. **Single-shot unconfounded 2×2 Go/No-Go test on Test (Next):**
   * **Equalized cells:** Every method in the 2×2 (`{Weak TF-IDF ranker, Strong LLM ranker} × {No interleaving, Declared facets + interleaving}`) uses **identical starting seeds, seed exclusions, and label-feedback rules** (never mixing a zero-shot fixed order against a seeded active learner).
   * **Essential baselines Aperture must beat:**
     1. **Same strong ranker alone** (shuffled multi-pass averaged scores, zero facets).
     2. **Plain turn-taking over the same declared facets** (take the top-scoring remaining record from each facet in round-robin order — isolates whether Aperture's scoring rule adds anything over simple turn-taking).
     3. **One LLM query per declared facet + turn-taking** (fixes ranking and coverage together).
     4. **`xQuAD`** over the same declared facets (plus optional LLM + active label feedback).
   * **Unified primary metric (matching the unknown-budget goal):** **Trial-level mean stratum recall ($\ge 3$ trials) averaged across $K \in \{25, 50, 100\}$**, excluding seed trials — reported alongside pooled 1–2 trial small-stratum misses, formal pre-specified subgroup axes separately, and post-cutoff reviews separately. (Rate-weighted $\alpha$-nDCG and power-law $\text{rU}_{q^*, 0.5}$ are reported as secondary curve metrics.)
   * **Locked Go / Stop rule:** Paired 95% CI for **Strong ranker + Aperture minus the same strong ranker alone** on the primary metric strictly $> 0$ **with a minimum worthwhile mean gain of $\ge +5$ percentage points**, **and** lower bound of 95% CI on overall trial recall diff $> -5$ pts. **Stopping clauses:** (a) if plain turn-taking matches or beats Aperture, stop algorithm building and publish **plain turn-taking** as the recommendation; (b) if neither beats the strong ranker alone by the Go threshold, stop algorithm building and publish the XML-verified `CC-BY-4.0` benchmark, ranker audit, metric analysis, and bias auditor.

---

## 7. Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,synergy]"

# Run unit & benchmark-integrity tests (34 tests: rAUC identity, Holder/Renyi + tempered optimum,
# sparse-facet boundedness, yield throttling, conditioned audit, DerSimonian-Laird, standalone NCBI XML parser,
# strict zero-missing LLM evaluator, Step-3 rate-limiter/tie-break helpers, zero-Test-peeking guard,
# 31-review ccby_v1 gates, 1,600-abstract synth_realistic_v1 checks, official pysubgroup 2.0 DSSD/BeamSearch,
# Soft Transformer Wordification, scale-normalized SoftBiasLens, & Direct Expected-rU Evidence Aperture)
pytest

# Run the unified Evidence Aperture vs pysubgroup 2.0 DSSD comparative study (soft_clinical_medcpt / soft_hybrid_medcpt / soft_tfidf_medcpt / llm_clinical / tfidf_concepts)
python experiments/run_dssd_document_study.py \
  --benchmark-dir benchmarks/ccby_v1 \
  --records-cache data/ccby_v1_cache/pubmed_records.json \
  --scores-dir benchmarks/ccby_v1/dev_gemini35_flash_lite_multipass_scores \
  --clinical-tables-dir benchmarks/ccby_v1/dev_llama31_8b_clinical_tables \
  --prop-mode soft_clinical_medcpt \
  --include-lens-ablation \
  --output-json benchmarks/ccby_v1/dev_dssd_soft_clinical_medcpt_study.json

# Audit & run baselines on the local realistic synthetic-abstract benchmark (MLX / Ollama / template)
python experiments/run_synth_realistic_baseline.py --with-medcpt

# Fetch PubMed titles & abstracts locally via standalone NCBI E-utilities (zero hardcoded paths)
python experiments/fetch_ccby_pilot_abstracts.py \
  --benchmark-dir benchmarks/ccby_v1 \
  --cache-file data/ccby_v1_cache/pubmed_records.json

# Verify every in-pool trial-PMID link against source Europe PMC CC-BY-4.0 JATS XMLs
python experiments/verify_ccby_against_xml.py \
  --benchmark-dir benchmarks/ccby_v1 \
  --cache-file data/ccby_v1_cache/pubmed_records.json \
  --download-missing

# Run the 20-review CC-BY-4.0 TF-IDF baseline diagnostic (10 seeds/review; K_avg, 5%, 10%, K=25/50/100)
python experiments/run_ccby_benchmark_diagnostic.py

# Recompute Dev-6 LLM summary directly from committed PMID-only score maps (zero abstract text)
python experiments/rescore_dev_llm_summary.py

# Recompute unified Step-3 Dev-6 multi-ranker comparison from committed PMID-only score maps
python experiments/summarize_step3_dev.py

# Run standalone shuffled multi-pass zero-shot LLM screening on any dev_6_probed review (OpenAI, Gemini, Ollama)
python experiments/run_llm_ranker.py --provider gemini --model gemini-3.5-flash-lite --n-passes 3 --rpm 10 --review-id PMC13765097 --output data/llm_out.json

# Run the 40-fresh-seed synthetic benchmark + dead-facet & sparse-facet stress tests
python experiments/run_synthetic_demo.py --n-total 2000 --n-seeds 40 --seed-offset 1000

# Run the single-review SYNERGY+ v4.0 diagnostic (pinned synergy-dataset==2.3)
python experiments/run_synergy_audit.py --datasets Appenzeller-Herzog_2019 Bos_2018 Walker_2018 --n-seeds 3
```

---

## 8. Origins & Selected References

### Origins & Companion Projects
* Millard, L. A. C., Flach, P. A., & Higgins, J. P. T. (2014). *Rate-Constrained Ranking and the Rate-Weighted AUC*. ECML PKDD. [Springer](https://link.springer.com/chapter/10.1007/978-3-662-44851-9_25)
* Millard, L. A. C., Flach, P. A., & Higgins, J. P. T. (2016). *Machine learning to assist risk-of-bias assessments in systematic reviews*. *Int. J. Epidemiol.*, 45(1), 266–277. [IJE](https://academic.oup.com/ije/article/45/1/266/2363602)
* Millard, L. A. C. Doctoral thesis, University of Bristol. [EThOS 690900](https://ethos.bl.uk/concern/thesis_or_dissertations/690900)
* Millard, L. A. C., et al. (2023). *Exploring the impact of selection bias in observational studies of COVID-19*. *Int. J. Epidemiol.*, 52(1), 44–57. [IJE](https://academic.oup.com/ije/article/52/1/44/6874795)
* van Leeuwen, M., & Knobbe, A. (2012). *Diverse subgroup set discovery*. *Data Mining and Knowledge Discovery*, 25, 208–242. [Springer](https://link.springer.com/article/10.1007/s10618-012-0273-y)
* Companion repositories: [`UKDRI/ga_gpu_dssd`](https://github.com/UKDRI/ga_gpu_dssd), [`samwalrus/transformer_propositionalization`](https://github.com/samwalrus/transformer_propositionalization), [`samwalrus/soft-bias-sd`](https://github.com/samwalrus/soft-bias-sd), [`samwalrus/gocam-sd`](https://github.com/samwalrus/gocam-sd).

### Rapid Reviews, TAR, & AI Evidence Synthesis Auditing
* Attenberg, J., & Provost, F. (2010). *Why label when you can search? Alternatives to active learning for applying human resources to build classification models under extreme class imbalance*. *ACM KDD*. [DOI](https://doi.org/10.1145/1835804.1835859)
* Cormack, G. V., & Grossman, M. R. (2015). *Multi-Faceted Recall of Continuous Active Learning*. *ACM SIGIR*. [DOI](https://doi.org/10.1145/2766462.2767771)
* Dasgupta, S., & Hsu, D. (2008). *Hierarchical sampling for active learning*. *ICML*. [DOI](https://doi.org/10.1145/1390156.1390183)
* DerSimonian, R., & Laird, N. (1986). *Meta-analysis in clinical trials*. *Controlled Clinical Trials*, 7(3), 177–188. [DOI](https://doi.org/10.1016/0197-2456(86)90046-2)
* Garritty, C., et al. (2021, *J. Clin. Epidemiol.*; 2024, *BMJ*). Cochrane Rapid Reviews Methods Group guidance.
* Glasziou, P., Sanders, S., & Hoffmann, T. (2020). *Waste in covid-19 research*. *BMJ*.
* Jung, H., et al. (2026). *Can AI Agents Synthesize Scientific Conclusions? (SciConBench)*. [arXiv:2606.11337](https://arxiv.org/abs/2606.11337)
* Kossen, J., et al. (2021). *Active Testing: Sample-Efficient Model Evaluation*. *ICML*. [arXiv:2103.05331](https://arxiv.org/abs/2103.05331)
* Lewis, D. D., Yang, E., & Frieder, O. (2021). *Certifying One-Phase Technology-Assisted Reviews*. *ACM CIKM*. [DOI](https://doi.org/10.1145/3459637.3482415)
* Marchant, N. G., & Rubinstein, B. I. P. (2017). *In Search of an Entity Resolution OASIS: Optimal Asymptotic Sequential Importance Sampling*. *VLDB*. [DOI](https://doi.org/10.14778/3137628.3137642)
* Marshall, I. J., Marshall, R., Wallace, B. C., Brassey, J., & Thomas, J. (2019). *Rapid reviews may produce different results to systematic reviews: a meta-epidemiological study*. *J. Clin. Epidemiol.*, 109, 30–41. [DOI](https://doi.org/10.1016/j.jclinepi.2018.12.015)
* Norman, C. R., Leeflang, M. M. G., Porcher, R., & Névéol, A. (2019). *Measuring the impact of screening automation on meta-analyses of diagnostic test accuracy*. *Systematic Reviews*. [DOI](https://doi.org/10.1186/s13643-019-1162-x)
* Repke, T., et al. (2025/2026). *Don't Stop Me Now, 'Cause I'm Having a Good Time Screening*.
* Spiero, I., et al. (2025). *Write your abstracts carefully—The impact of abstract reporting quality on findability by semi-automated title-abstract screening tools*. *J. Clin. Epidemiol.*, 188, 111987.
* Tricco, A. C., et al. (2020). *Rapid review methods more challenging during COVID-19*. *J. Clin. Epidemiol.*
* Wallace, B. C., et al. (2010). *Active learning for biomedical citation screening*. *ACM KDD*. [DOI](https://doi.org/10.1145/1835804.1835829)
* Xiao, S., et al. (2026). *Search Shapes Conclusions: Auditing Evidence Selection Bias in Deep Research Agents (CESS)*. [arXiv:2609.39026](https://arxiv.org/abs/2609.39026)

### Search Diversification, Proportionality, Calibration, & Cross-Domain Sensemaking
* Agrawal, R., Gollapudi, S., Halverson, A., & Ieong, S. (2009). *Diversifying Search Results (IA-Select)*. *ACM WSDM*. [DOI](https://doi.org/10.1145/1498759.1498766)
* Brehmer, M., Ingram, S., Stray, J., & Munzner, T. (2014). *Overview: Visual Document Mining for Investigative Journalists*. *IEEE TVCG*.
* Carbonell, J., & Goldstein, J. (1998). *The use of MMR, diversity-based reranking*. *ACM SIGIR*.
* Clarke, C. L. A., et al. (2008). *Novelty and Diversity in Information Retrieval Evaluation (α-nDCG)*. *ACM SIGIR*. [DOI](https://doi.org/10.1145/1390334.1390446)
* Dang, V., & Croft, W. B. (2012). *Diversity by Proportionality: An Election-Based Approach to Search Result Diversification*. *ACM SIGIR*. [DOI](https://doi.org/10.1145/2348283.2348296)
* Ding, W., Govindaraj, D., & Vishwanathan, S. V. N. (2019). *Whole Page Optimization with Global Constraints*. *ACM KDD*.
* Gomez-Uribe, C. A., & Hunt, N. (2015). *The Netflix Recommender System*. *ACM TMIS*.
* Grossman, M. R., & Cormack, G. V. (2013, 2015). Technology-Assisted Review and Early Case Assessment in e-Discovery.
* Santos, R. L. T., Macdonald, C., & Ounis, I. (2010). *Exploiting Query Reformulations for Web Search Result Diversification (xQuAD)*. *WWW*. [DOI](https://doi.org/10.1145/1772690.1772780)
* Steck, H. (2018). *Calibrated Recommendations*. *ACM RecSys*.
* Teo, C. H., et al. (2016). *Adaptive, Personalized Diversity for Visual Discovery*. *ACM RecSys*.
* Tsaparas, P., Ntoulas, A., & Terzi, E. (2011). *Selecting a Comprehensive Set of Reviews*. *ACM KDD*.
* Wilhelm, M., et al. (2018). *Practical Diversified Recommendations on YouTube with Determinantal Point Processes*. *ACM CIKM*.
* Zhai, C., Cohen, W. W., & Lafferty, J. (2003). *Beyond Independent Relevance: Methods and Evaluation Metrics for Subtopic Retrieval*. *ACM SIGIR*. [DOI](https://doi.org/10.1145/860435.860440)
