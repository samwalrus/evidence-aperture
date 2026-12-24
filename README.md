# Evidence Aperture

### **[Interactive Companion & Visual Explainer → samwalrus.github.io/evidence-aperture](https://samwalrus.github.io/evidence-aperture/)**

> **Status: Pre-Go/No-Go Research Prototype.** This repository formalizes rate-weighted subgroup utilities ($\alpha$-nDCG and unified $\text{rU}_{q^*, \gamma}$), implements a bounded anytime interleaved screening rule (structurally close to `xQuAD` with a concave power + Empirical-Bayes yield novelty term), compares against strong IR and practice baselines, and provides relevance-conditioned FDR bias auditing. **Important caveat:** on real bibliographic SYNERGY+ reviews (v4.0), **no version of Aperture beats plain greedy screening yet**. See [Section 6](#6-evaluation-honest-status--pre-registered-gono-go-protocol) for the 40-fresh-seed synthetic results, real-review status, and the Cochrane clinical-subgroup benchmark required before further development.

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
* **Why study weight matters at three places in `evidence-aperture`:**
  1. **Synthesis (no naive vote-counting):** Even when interleaving deliberately brings rare subgroups into the human reading budget, a 1,000-patient low-RoB RCT and a 15-patient pilot case series do **not** get equal weight. Within each subgroup, inverse-variance weighting ($1/(v_i + \tau^2)$) plus RoB/GRADE naturally governs precision; across heterogeneous subgroups, meta-analysis tests for between-subgroup heterogeneity ($I^2, \tau^2$) and reports **subgroup-stratified forest plots** rather than collapsing distinct populations or drugs into one misleading average.
  2. **Order *within* a subgroup:** Inside each discovered subset (e.g., *anti-VEGF: ranibizumab vs. bevacizumab*), humans want the pivotal Phase III trials (`n = 600–1,185`) read before a 2-page commentary letter—using observable precision/design proxies as a **soft bias** without hard-excluding small, rare safety signals.
  3. **Information-weighted evaluation:** In $\text{rU}_{q^*, \gamma}$, subgroup coverage $x_g(S_r) = \sum_{d \in S_r \cap \mathcal{R}} w_d m_g(d)$ generalizes seamlessly from unweighted counts ($w_d = 1$) to study-precision / sample-size weights ($w_d$), penalizing missed landmark trials more heavily than tiny duplicates while still protecting rare subgroups (whose studies carry 100% of the information for *that* subgroup).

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

### Two distinct utility forms (and our pre-registered choice)
For a **single disjoint partition** $G = \{g_1, \dots, g_m\}$ (one facet at a time, where $\sum_{g} x_g(S_r) = K$ total relevant finds; multi-facet scores are averaged across facets):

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

### Pre-registered metric choice (chosen before the real Cochrane benchmark)
Because $\alpha$-nDCG and power-law $\text{rU}_{q^*, \gamma}$ can disagree on real reviews (in a 29-review SYNERGY+ check, simple turn-taking beat greedy under $\alpha$-nDCG by `+0.020` [95% CI `0.007` to `0.036`] while losing under power-law $\gamma=0.5$ by `-0.020`), we fix the hierarchy in advance:
* **Go/No-Go primary clinical endpoint:** Mean recall across Cochrane's pre-specified clinical subgroups ($\ge 3$ included studies) at 10% budget (excluding seed papers).
* **Primary rate-weighted utility:** **$\alpha$-nDCG ($\alpha = 0.5$, equal subgroup weights, integrated over $p(r)$)** — chosen on principle because the core rapid-review failure mode is *completely missing a rare subgroup, harm signal, or reversal* at tight budgets.
* **Pre-specified sensitivity check:** Power-law **$\text{rU}_{q^*, 0.5}$** (tempered $\alpha = 0.5$ and equal $\alpha = 0$) reported alongside on every run.

---

## 4. How Algorithms Solve This in Rapid Reviews: Discovery, Interleaving, & Auditing

Unlike a retrospective benchmark where all relevance labels $y$ are already known, a live rapid review starts with only the **pre-registered PICO protocol**, 1–2 seed studies, and thousands of unread titles and abstracts. A complete rapid-review algorithm couples **three stages**:

1. **Stage 1 — Broad relevance map (breaking the 1-seed tunnel):**
   Training a bag-of-words classifier on a single seed study (e.g., one `umeclidinium/vilanterol` trial) makes it blind to lexically distant clinical subgroups (`tiotropium/olodaterol` or `Hodgkin's lymphoma`). A broad initial relevance estimate $\hat{p}_0(d)$—scoring abstracts against the pre-registered protocol via **dense biomedical embeddings** or a **zero-shot LLM scorer**, updated online as humans screen—exposes all plausible clinical sub-modes before screening stops.
2. **Stage 2 — Inventing diverse subsets *inside* the relevant evidence (DSSD):**
   Because real pools do not come pre-labeled with subgroups, candidate subsets $\{G_1, \dots, G_k\}$ must be invented *inside* the predicted/observed relevant mass (not across the 95% irrelevant haystack):
   * **Clinical-attribute DSSD:** Extract interpretable clinical descriptors (drug/intervention, population, comparator, setting, study design) and run cover-weighted WRAcc targeting $\hat{p}_t$ with a soft bias downweighting generic trial boilerplate (`"randomized"`, `"placebo"`) so one broad inclusion rule doesn't swallow all subgroups.
   * **Residual "blind-spot" DSSD:** Inside the broadly plausible pool ($\hat{p}_t$ above a floor), target **`unscreened` ($1 - S_t$)** to surface coherent pockets of plausible studies that the active learner has ignored so far.
   * **Plausible-slice semantic clustering (lightweight fallback):** Cluster *only* the top semantically plausible records rather than the full irrelevant pool.
3. **Stage 3 — Bounded Adaptive-Yield Interleaving (`run_aperture_search`):**
   Given declared or discovered facets, `run_aperture_search` interleaves records down an unknown budget—structurally close to **xQuAD** (Santos et al., 2010) with a **concave power + Empirical-Bayes yield novelty term**:
   $$\text{score}(d) = \hat{p}_t(y_d = 1 \mid x_d) \cdot \Big[(1 - w) + w \cdot \text{bonus}(d)\Big], \qquad \text{bonus}(d) = \frac{\Delta U^{\text{yield}}_{q^*, \gamma}(d \mid S_t)}{\text{gain\_cap}} \in [0, 1]$$
   * **Bounded `[0, 1]` bonus (`gain_cap` = maximum unthrottled marginal gain of any record in the pool at $c_g = 0$):** At default $w = 0.50$, a tagged high-need record receives at most $2\times$ the weight of an untagged record—preventing the sparse-facet failure mode of median normalization (which crashed recall from 65% to 17% when $<50\%$ of records were tagged) while preserving genuine decay as subgroups saturate or throttle.
   * **Per-facet normalization:** $q^*$ is normalized within each declared facet (`<facet>=<level>`) and averaged equally across facets so a 5-level facet never outweighs a 2-level facet.
   * **Cumulative Empirical-Bayes yield throttling:** Tracks hits and attempts per facet (`(prior * global_mu + cum_pos) / (prior + cum_att)`, default `yield_decay = 1.0`) so dead or exhausted facets lose turns smoothly toward `yield_floor`.
4. **Stratified Synthesis, Study Weights, & Budgeted Random Audit (`estimate_missed_relevant`):**
   * Report **subgroup-stratified findings weighted by meta-analytic precision $1/(v_i + \tau^2)$ and RoB/GRADE** alongside each subgroup's pool share—not unweighted counts or fragile step-level sequential IPW. (Two-phase design-based probability sampling removes most bias in simulation, but at 5–10% budgets only 2–3 relevant studies land in the probability sample, giving high RMSE and poor interval coverage.)
   * When certifying residual missed evidence with a separate random sample (Lewis, Yang, & Frieder, 2021), **charge the audit sample $m$ against total screening budget** and **lead with the 95% lower bound on recall** rather than the point estimate.
5. **Relevance-Conditioned FDR Bias Auditor (`audit_selection_bias` & `audit_external_shortlist`):**
   * Conditions strictly on `y == 1` with two-sided Fisher exact tests + Benjamini-Hochberg FDR ($q \le 0.05$). Verified to produce 0 false flags on an oracle screener and calibrated FPR on random screening.
   * **Power caveat:** At $N_+ \approx 40$ relevant studies, Fisher+BH detects a real 30%-vs-70% recall gap only ~20% of the time; on reviews with $<20$ positives or $<5$ missed positives, the auditor reports *"underpowered / too few missed positives to test"* rather than claiming absence of bias.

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

## 6. Evaluation: Honest Status & Pre-Registered Go/No-Go Protocol

### A. Fresh-Seed Synthetic Sanity Check (40 untouched seeds `1000..1039`, `N=2000`, `prev=4%`, bounded `w=0.50`)

All single-start methods receive identical seeds (`2` dominant pos + `4` neg); `per_facet_greedy` receives `1` positive per `setting` stratum (`2` total, one per stratum). All Aperture presets hold `gamma=0.45` and `diversity_weight=0.50` fixed so only `alpha` varies.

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

### C. Real SYNERGY+ Reviews (v4.0, `synergy-dataset==2.3`): Honest Status
* **No version of Aperture beats plain `greedy_max` on real SYNERGY+ bibliographic facets yet.**
* In an independent 43-review SYNERGY+ v4.0 sweep (2 seeds each, `gamma` and `diversity_weight` held fixed across `alpha`, all 30–34 bibliographic facets), `greedy_max` achieved `58.3%` recall@10% and `0.631 rU_eq`, versus `proportional` (`57.0% / 0.617`), `tempered` (`56.4% / 0.626`), `equal` (`53.3% / 0.621`), and `xquad` (`55.2% / 0.616`). Tempered beat equal by `+3.1` pts recall (95% CI `1.4` to `4.8`), and curating down to `era`/`region`/`topic` on 46 reviews did not rescue equal (`-6.1` pts recall vs greedy); bounded scoring narrowed the gap to `-0.008` on `rU_eq` vs greedy without closing it.
* Meanwhile, simple turn-taking over `era`/`region`/`topic` *did* beat greedy on 29 reviews under **$\alpha$-nDCG** (`+0.020`, 95% CI `0.007` to `0.036`) while losing under power-law $\gamma=0.5$ (`-0.020`).
* SYNERGY+ facets are **bibliographic** (era, region, OpenAlex topic), and small individual reviews (`Appenzeller-Herzog_2019`: 8 pos; `Bos_2018`: 6 pos; `Walker_2018`: 64 pos at 95% greedy recall) are too small or too easy to test clinical subgroup harm or run powered selection-bias audits.

### D. First 5-Review Clinical Subgroup Kill Test (CLEF TAR Training/Intervention Split; Testing Split Untouched)

To test whether `greedy_max` actually misses *clinical* (not bibliographic) subgroups in real Cochrane intervention reviews, we fetched 8,301/8,306 PubMed abstracts for 5 **CLEF TAR 2019 Training/Intervention** reviews, coded objective clinical subgroups for all 129 included studies **strictly for hidden evaluation** (seeds excluded from post-seed recall, 10 seeds each):

| Cochrane Review (Training) | Pool / Incl. | Hidden Clinical Subgroups | `greedy_max` Post-Seed Recall (`dominant_seed`) | Takeaway |
| :--- | :---: | :--- | :--- | :--- |
| **`CD012930`** (LABA/LAMA COPD) | 740 / 19 | `UMEC/VI` (8), `tiotropium/olodaterol` (6), `QVA149` (5) | **@5%:** `95.7%` UMEC/VI vs **`0.0%` tio/olo (10/10 0-hit)** & **`2.0%` QVA149 (9/10 0-hit)**; **@10%:** `100%` vs `40%` & `60%` | **Real clinical blind spot** (distinct drug names) |
| **`CD008018`** (GnRH ovarian failure) | 739 / 13 | Breast cancer (11 across 3 agents) vs `hodgkin_lymphoma` (2) | **@10%:** `80–100%` breast cancer vs **`0.0%` `hodgkin_lymphoma` in 10/10 dominant (and 9/10 random) seeds** | **Real clinical blind spot** (misses rare negative population) |
| **`CD005139`** (Anti-VEGF AMD) | 5,392 / 68 | `bev vs ran` (32), `ran vs ctrl` (23), `pegaptanib` (10), `bev vs ctrl` (3) | **@5%:** `82%` ran/bev vs `53%` pegaptanib & `60%` bev vs ctrl; **@10%:** `91%` vs `78%` & `70%` | Moderate early gap; recovers mostly by 10% |
| **`CD012347`** (Psychotherapy COPD) | 1,098 / 11 | `CBT` (5), `non-CBT` (4), `telephone CBT` (2) | **@5%:** `75–100%` CBT vs `37.5%` non-CBT; **@10%:** `100%` vs `75%` | Moderate early gap |
| **`CD010778`** (Chondrosarcoma) | 339 / 18 | 4 surgical/adjuvant subgroups (8, 4, 4, 2) | **@10%:** `70–80%` across all 4 subgroups | No gap (shared clinical vocabulary) |

**What our first blind discovery checks showed (honest diagnostic):**
* **The clinical blind spot is real** (`CD012930`, `CD008018`, early `CD005139` / `CD012347`), **but bag-of-words TF-IDF subgroup discovery still loses to `greedy_max` on the 5-review macro-average** (`mean_sub@10%`: `72.5–72.6%` vs `76.1%` dominant / `77.6%` random).
* **Exact diagnosis:** (1) Unsupervised full-pool TF-IDF clustering put 60–80% of clusters on irrelevant noise (`8/10` dead clusters on `CD010778` and `CD012347`); (2) protocol-TF-IDF filtering beat greedy by **`+6.7` to `+7.8` pts** on `CD005139` (`89.4–90.0%` vs `82.2–82.8%`, `0/5` dead clusters!) because the protocol explicitly named the drugs, **but failed on `CD012930`** because bag-of-words TF-IDF doesn't know `tiotropium/olodaterol` is a `LABA/LAMA`; (3) naive raw-word WRAcc DSSD swallowed all subgroups in one generic inclusion rule (`"placebo AND primary"`, `"controlled"`, `"trial"`). This points directly to **Stage 1 + Stage 2 above: semantic/LLM protocol relevance + clinical-attribute DSSD** as the candidate to test before touching the held-out Testing split.

### E. Pre-Registered Go/No-Go Benchmark Protocol (Next Milestone)
Before writing any further engine or UI code, we test whether semantic/clinical-attribute DSSD + bounded interleaving beats greedy on held-out Cochrane intervention reviews:
1. **Develop only on Training/Diagnostic splits; touch Testing/Intervention once:** Complete clinical-attribute DSSD + LLM zero-shot ranker development on the 5 Training reviews (above) and diagnostic topics, keeping `CLEF-TAR 2019 Testing/Intervention` untouched.
2. **Data & licensing:** Combine **CLEF eHealth TAR** intervention topics (MIT license; 14 topics with $\ge 10$ included studies and $\ge 300$ records; diagnostic topics reserved for development only) topped up from the **SIGIR 2017 SysRev collection** (confirm license with authors; distribute PMIDs + PubMed fetcher, not abstract text). Request Cochrane permission before bulk reuse of RevMan subgroup/effect tables (or publish independent two-person coding keyed by PMID if permitted).
3. **Locked protocol:**
   * **Unit of analysis:** The review (average over seeds within each review, then paired comparison across reviews; ~20 reviews for ~5-pt power at 80%, ~50 reviews for 3-pt power).
   * **Primary outcome:** Mean recall across Cochrane's pre-specified clinical subgroups ($\ge 3$ included studies) at 10% budget, **excluding seed papers**. Secondary: $\alpha$-nDCG, power-law $\text{rU}_{q^*, 0.5}$, 5% budget, study-precision-weighted subgroup coverage, and subgroup effect direction.
   * **Two arms:** Subgroups declared to the method vs. subgroups hidden from it (testing invented/discovered subgroups).
   * **Fair starts & fixed comparator:** Identical seed papers for every method (excluded from finds). Fixed primary comparator: **`greedy_max`**. Named secondary comparators: **`xquad`**, **`LLM zero-shot ranker`** (frozen model/prompt/date, title + protocol criteria, 3 repeats, plus training-data recall/memorization leakage check and post-cutoff reviews), and an **`LLM + greedy` hybrid**.
   * **Go rule:** 95% CI for paired difference in primary subgroup recall strictly $> 0$, **and** lower bound of 95% CI for overall recall difference $> -5$ percentage points.

---

## 7. Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,synergy]"

# Run unit tests (13 tests: rAUC identity, Holder/Renyi + tempered optimum, sparse-facet boundedness, yield throttling, conditioned audit, anti-leakage)
pytest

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
