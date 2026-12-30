# Evidence Aperture

### **[Interactive Companion → samwalrus.github.io/evidence-aperture](https://samwalrus.github.io/evidence-aperture/)** · **[Preprint PDF](https://samwalrus.github.io/evidence-aperture/paper/evidence-aperture-rsm-draft.pdf)** · **[Supplementary PDF](https://samwalrus.github.io/evidence-aperture/paper/evidence-aperture-supplementary.pdf)** · **[LaTeX Source](paper/rsm_manuscript.tex)** · **[Corrections & Post-Hoc Log](CORRECTIONS_AND_POSTHOC_LOG.md)**

> **Status: Pre-Registered Test-25 Complete + Post-Hoc Diagnostics & Ablations (`X1`–`X3`) — Clean `NO_WORTHWHILE_GAIN` on Confirmatory Strong-LLM Arm (OSF [`10.17605/OSF.IO/9FDWR`](https://doi.org/10.17605/OSF.IO/9FDWR) [`2026-12-28 13:48:55 UTC`] · Pre-Lock Tag `v1.3-pre-test-lock` [`ad122d9`, `13:25:39 UTC`] · Pre-Eval Hash Lock [`6506502`, `20:31:35 UTC`] · Results [`0d21882`, `22:52:13 UTC`] · `130/130` Artifact SHA-256 Hashes Verified · `38/38` Tests Passing).**
> Across **25 held-out `CC-BY-4.0` clinical reviews** (`14` with earlier TF-IDF diagnostics and metadata-assisted recognition probes; `11` untouched 2026 reviews; `100,788` uniform 3-pass `gemini-3.5-flash-lite` scorings [March 2026 cutoff]; [`test25_locked_protocol_results.json`](benchmarks/ccby_v1/test25_locked_protocol_results.json), [`paper/merged_revision_audit.json`](paper/merged_revision_audit.json), [`CORRECTIONS_AND_POSTHOC_LOG.md`](CORRECTIONS_AND_POSTHOC_LOG.md)):
> 1. **Whole-Stratum Omission Is a Tight-Budget Finding:** `0/500` Stage-1 runs at $`K \in \{25,50,100\}`$ combined $`\ge 80\%`$ overall recall with a missing stratum; omission occurred at tight budgets (`78.0%` missing a stratum at $`K=5`$, `42.8%` at $`K=10`$, `4.0%` at $`K=100`$).
> 2. **Confirmatory Verdict (`NO_WORTHWHILE_GAIN`):** No zero-feedback method beat uniform 3-pass `stage1_alone` (`76.7%`) on Primary `AvgK Sub >=3`. `declared_aperture_holder` (honest facets, local `Llama-3.1-8B` tags) scored **`76.3%`** (**`-0.38 pts [-2.30, +1.55]`**, excluding `+5.0`, Wilcoxon $`p=0.87`$; post-March-2026 sensitivity `n=15`: `+0.27 [-2.41, +2.95]`), and plain `turn_taking_plus_gen` (`77.3%`, `+0.57`) matched it (Turn-Taking clause `False`). Lead secondary `Early Breadth` ($`K=5..20`$) was `+2.98 [-3.05, +9.02]` (`15/25`, $`p=0.424`$).
> 3. **Lexical Retrieval Gains vs. Query Expansion (`X2`), Click Workflow, & Blind DSSD (`X3`):** Static lexical Aperture (`+5.08` equal-strata vs `+5.31` equal-study) proved to be a retrieval rather than balancing gain: concatenating review title + all facet terms into **one flat TF-IDF query with no interleaving** jumped to **`33.5%` (`+15.04 [+8.61, +21.46]` vs `tfidf_alone`, beating Aperture by `+9.96`)**. Fair-start `active_tfidf_aperture` gained `+3.01 [+0.82, +5.20]`. Adding simulated per-paper click feedback (`active_greedy`) lifted the frozen LLM prior from `76.7% → 80.2%` (`+3.48`; cadence-matched `active_greedy_batch10`: `79.2%`). Blind DSSD lost (`-2.89` to `-5.53` in 3 arms, `-1.30` n.s. in the 4th; both active arms lost `-3.78` and `-5.37` against cadence-matched batch-10 greedy).
> 4. **Post-Hoc Oracle Controls & Cross-Family `Qwen2.5-14B` Audit (`X1`):** Optimistic oracle-relevant-tag bounds carried a `+2.40` any-tag control gain (`+2.28` shared-oracle contrast vs turn-taking). Offline cross-family **`Qwen2.5-14B-Instruct-4bit`** (saved top-200 accuracy `63.0% → 69.9%`, median `58.3% → 75.0%`) showed exploratory Early Breadth increases **with published strata names only** (`turn_taking_plus_gen` `+5.47` [unadjusted $`p=0.020`$], `xQuAD` `+6.97` [$`p=0.052`$]; no clear Primary change; **none surviving Benjamini–Hochberg FDR**, smallest positive $`q=0.196`$). An additive-relevance Hölder ablation ($`w=0.30`$) removed Equation (2)'s Primary drop under conservative tagger abstention (`77.56%` honest, `77.67%` published). See [Section 6F](#f-pre-registered-single-shot-test-25-results-osf-1017605osfio9fdwr--tag-v13-pre-test-lock).

**Anytime, unknown-budget diverse evidence selection under explicit target lenses.**

*An aperture controls how much gets through a lens. Because the stopping budget in a rapid review is **unknown in advance** (the core lesson of Millard's `rAUC`), you need a single budget-transferable reading order whose early prefixes surface the full breadth of what exists (including rare, hard-to-score strata)—not just the abundant cluster easiest to score highly—while synthesizing with meta-analytic weights and auditing honestly against the underlying pool distribution.*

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

* **How a basic inverse-variance meta-analysis weights studies:** Each included study $i$ estimates a treatment effect $`\hat{\theta}_i`$ with within-study sampling variance $`v_i = \text{SE}_i^2`$ (roughly scaling as $`1 / N_i`$ with trial sample size / event count). A fixed-effect meta-analysis weights study $i$ by $`w_i = 1 / v_i`$; a **random-effects meta-analysis** (accounting for between-study heterogeneity $`\tau^2`$; DerSimonian & Laird, 1986; Higgins et al.) weights each study by:

  ```math
  w_i = \frac{1}{v_i + \tau^2}, \qquad \hat{\theta}_{\text{RE}} = \frac{\sum_i w_i \hat{\theta}_i}{\sum_i w_i}
  ```

* **Why study weight matters in synthesis—and why we keep it *out* of primary screening scores:**
  1. **Synthesis (no vote-counting):** Even when interleaving deliberately brings rare subgroups into the human reading budget, a 1,000-patient low-RoB RCT and a 15-patient pilot case series do **not** get equal weight. Within each subgroup, inverse-variance weighting ($`1/(v_i + \tau^2)`$) plus RoB/GRADE naturally governs precision; across heterogeneous subgroups, meta-analysis tests for between-subgroup heterogeneity ($`I^2, \tau^2`$) and reports **subgroup-stratified forest plots** rather than collapsing distinct populations or drugs into one misleading average.
  2. **Do not weight the primary screening score or reading order by precision yet:** Under fixed-effect weighting, small trials carry tiny weight (e.g., the 3 smallest of 13 trials can hold only ~5% of total weight, or ~9% at $`\tau^2 = 0.1`$), which would re-introduce bias against rare-harm or minority-population trials—and true variance $`v_i`$ and $`\tau^2`$ are unknown until full-text outcome extraction anyway. Deduplicating multiple papers into **distinct trials** already prevents secondary letters/commentaries from inflating counts without introducing sample-size bias.
  3. **Post-screening secondary reporting:** `utility_curve` could be extended to study weights ($`x_g(S_r) = \sum_{d \in S_r \cap \mathcal{R}} w_d m_g(d)`$), and a safer use after screening is reporting **"share of information found" per subgroup** alongside plain **trial-level recall**.

### Cross-domain scope
The same **unknown-budget** evidence-selection structure recurs across domains — spanning both **interactive screening** (where humans label records one by one) and **static one-shot selection** (where no relevance clicks are available before synthesis):
* **Medicine & public health (interactive rapid reviews):** urgent clinical/pandemic decisions (Tricco et al., 2020; Glasziou et al., 2020) under tools like ASReview, Covidence, or Rayyan where a pooled average alone can hide a missed patient population, rare adverse-event signal, or subgroup effect reversal.
* **AI Deep Research & RAG context-window packing (motivation — static, variable-length token budgets):** when an LLM deep-research or RAG pipeline can only fit ~20 full-text papers — or an **unknown number of papers** into a fixed token/context budget because PDFs vary widely in length — static anytime interleaving aims to ensure that wherever the token budget cuts off, the model's context holds a broad slice of distinct strata rather than 20 copies of the dominant cluster (cf. Xiao et al., 2026 *CESS*; Jung et al., 2026 *SciConBench*). *(Scope note: this repository does not yet measure PDF token lengths or downstream LLM synthesis quality; our `Early Breadth` metric over $K \in \{5, 10, 15, 20\}$ provides the first relevant screening evidence in that tight-cutoff regime.)*
* **E-commerce & streaming (static slates):** Amazon shopping slates (Teo et al., 2016; Ding et al., 2019), Netflix homepage calibration (Gomez-Uribe & Hunt, 2015; Steck, 2018), YouTube DPPs (Wilhelm et al., 2018), and comprehensive product review selection (Tsaparas et al., 2011).
* **Legal e-discovery & investigative journalism:** proportionality budgets / Early Case Assessment (Grossman & Cormack, 2013, 2015) and deadline-driven leak sensemaking or upfront briefing packets (*Overview*; Brehmer et al., 2014).

*(Conceptually cross-domain — motivating why we benchmark both static zero-click selection and interactive ASReview-style active screening — with empirical validation targeting medical systematic reviews first.)*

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

**Positioning:** Use LLMs (or classifiers) to **score relevance and tag declared clinical facets** over a **locked, reproducible pool**—while `evidence-aperture` governs **anytime interleaving** (either **static zero-click**, fitting AI Deep Research / RAG token-budget context packing and upfront shortlists, or **interactive active learning**, fitting ASReview-style human screening), **residual recall lower bounds**, and **relevance-conditioned bias auditing**.

---

## 3. Metric Formulation & Principled Choice of Utility

In [Millard, Flach, & Higgins (2014)](https://link.springer.com/chapter/10.1007/978-3-662-44851-9_25), `rAUC` integrates recall over a budget prior $`p(r)`$ because **the stopping budget $`r`$ is unknown beforehand**. With subgroups, a single subgroup has a fixed size and suits only one budget; **interleaving** turns subgroups into an **anytime stream $`\pi`$** whose prefixes $`S_r(\pi)`$ transfer across budgets.

### Two distinct utility forms (and our pre-specified choice)
For a **single disjoint partition** $`G = \{g_1, \dots, g_m\}`$ (one facet at a time, deduplicated to **distinct trials** so multiple papers/commentaries from one trial don't inflate counts; multi-facet scores are averaged across facets):

1. **Early-discovery utility — Rate-weighted $`\alpha`$-nDCG** (Clarke et al., 2008; integrated over $`p(r)`$):

   ```math
   U^{\alpha\text{-nDCG}}_{q^*}(S_r) = \sum_{g \in G^+} q_g^* \, \frac{1 - (1 - \alpha)^{x_g(S_r)}}{1 - (1 - \alpha)^{n_g}}
   ```

   *Answers:* **"Have we discovered at least 1–3 studies from each subgroup?"** Saturates rapidly after the first few exemplars per subgroup.

2. **Depth/distribution utility — Unified Hölder/Rényi $`\text{rU}_{q^*, \gamma}`$:**

   ```math
   U_{q^*, \gamma}(S_r) = \frac{\sum_{g \in G^+} (q_g^*)^{1 - \gamma}\, x_g(S_r)^\gamma}{\sum_{g \in G^+} (q_g^*)^{1 - \gamma}\, n_g^\gamma}, \qquad \text{rU}_{q^*, \gamma}(\pi) = \int_0^1 U_{q^*, \gamma}\!\left(S_r(\pi)\right)\, p(r)\, dr
   ```

   *Answers:* **"Have we built depth across subgroups matching target $`q^*`$ as budget grows?"**
   * **Exact properties (per disjoint facet):**
     - Unique interior optimum at $K$ finds is $`x_g = K \cdot q_g^*`$ for every $`\gamma \in (0, 1)`$ (zero small-group size inversion).
     - Reduces to rate-weighted expected recall at $`\gamma = 1`$ for every target $`q^*`$ (extending Millard et al., 2014 to clinical strata).
     - Exact Rényi/Bhattacharyya factorization when $`q_g^* = n_g / N_+`$: $`(\text{Recall})^\gamma \cdot \exp(-(1-\gamma)\, D_\gamma(\hat{q} \Vert q^*))`$.
   * **Important caveats:**
     - **Partition dependence:** Tempered ($`q_g^* \propto p_g^{0.5}`$) and equal ($`q_g^* = 1/m`$) targets depend on how categories are split (splitting a large group increases its combined share); only proportional ($`q_g^* = p_g`$) is partition-invariant.
     - **Single-facet scope:** When facets overlap across multiple one-hot columns, $`\sum_g x_g \ne K`$, so the exact identities apply per facet (and we normalize $`q^*`$ within each facet, then average across facets).

### Pre-specified metric choice (locked before opening Test-25)
Because $`\alpha`$-nDCG and power-law $`\text{rU}_{q^*, \gamma}`$ can disagree on real reviews (in a 29-review SYNERGY+ check, simple turn-taking beat greedy under $`\alpha`$-nDCG by `+0.020` [95% CI `0.007` to `0.036`] while losing under power-law $`\gamma=0.5`$ by `-0.020`), we lock the measure hierarchy in advance ([`PROTOCOL_LOCK.md`](benchmarks/ccby_v1/PROTOCOL_LOCK.md)):
* **Primary Go/No-Go benchmark metric (`AvgK Sub >=3`):** **Trial-level** mean recall across published evidence strata with $`\ge 3`$ distinct in-pool trials, **averaged over $`K \in \{25, 50, 100\}`$** (excluding seed trials), paired with an overall trial-recall safeguard (`AvgK Trial`).
* **Lead secondary pre-registered hypothesis (`Early Breadth` — cannot trigger `GO`):** Share of **all** published in-pool strata (including 1–2 trial rare strata) with $`\ge 1`$ trial found, **averaged over $`K \in \{5, 10, 15, 20\}`$**. Separates early breadth from depth in the tight rapid-review / ~20-paper Deep Research window. Discovered post-hoc on Dev-6, so it is treated strictly as a hypothesis to test on Test-25 (and attributed to declared facets only if Aperture beats both `stage1_alone` and `facet_identity_shuffled`).
* **Descriptive rate-weighted curve utilities (`evaluate_trial_utility_curves`) & counts:** **$`\alpha`$-nDCG ($`\alpha = 0.5`$)** over both all strata (`rU_aNDCG`) and $`\ge 3`$-trial strata (`rU_aNDCG_ge3`), power-law **$`\text{rU}_{q^*, 0.5}`$**, `K=25 Worst >=3`, and `SmMiss25` (pooled count of 1–2 trial small strata missed at $`K=25`$; descriptive only because Test-25 contains just `7` small strata across `6` reviews and `1` in Test-11). *Implementation note:* `evaluate_trial_utility_curves` normalizes by the full-pool utility ceiling rather than the best achievable utility at $K$, so it is a **full-pool coverage curve** rather than a strict per-$K$ normalized nDCG; both `evaluate_early_breadth` and `evaluate_trial_utility_curves` are strictly invariant to prefix truncation (`order[:105]` equals full-pool `order[:N]`).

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

   ```math
   \text{score}(d) = \hat{p}_t(y_d = 1 \mid x_d) \cdot \Big[(1 - w) + w \cdot \text{bonus}(d)\Big], \qquad \text{bonus}(d) = \frac{\Delta U^{\text{yield}}_{q^*, \gamma}(d \mid S_t)}{\text{gain\_cap}} \in [0, 1]
   ```

   * **Bounded `[0, 1]` bonus (`gain_cap` = maximum unthrottled marginal gain of any record in the pool at $`c_g = 0`$):** At default $`w = 0.50`$, a tagged high-need record receives at most $`2\times`$ the weight of an untagged record—preventing the sparse-facet failure mode of median normalization (which crashed recall from 65% to 17% when $`< 50\%`$ of records were tagged) while preserving genuine decay as subgroups saturate or throttle.
   * **Per-facet normalization:** $`q^*`$ is normalized within each declared facet (`<facet>=<level>`) and averaged equally across facets so a 5-level facet never outweighs a 2-level facet.
   * **Cumulative Empirical-Bayes yield throttling:** Tracks hits and attempts per facet (`(prior * global_mu + cum_pos) / (prior + cum_att)`, default `yield_decay = 1.0`) so dead or exhausted facets lose turns smoothly toward `yield_floor`.
4. **Stratified Synthesis, Study Weights, & Budgeted Random Audit (`estimate_missed_relevant`):**
   * Report **subgroup-stratified findings weighted by meta-analytic precision $`1/(v_i + \tau^2)`$ and RoB/GRADE** alongside each subgroup's pool share—not unweighted counts or fragile step-level sequential IPW. (Two-phase design-based probability sampling removes most bias in simulation, but at 5–10% budgets only 2–3 relevant studies land in the probability sample, giving high RMSE and poor interval coverage.)
   * When certifying residual missed evidence with a separate random sample (Lewis, Yang, & Frieder, 2021), **charge the audit sample $m$ against total screening budget** and **lead with the 95% lower bound on recall** rather than the point estimate.
5. **Relevance-Conditioned FDR Bias Auditor (`audit_selection_bias` & `audit_external_shortlist`):**
   * Conditions strictly on `y == 1` with two-sided Fisher exact tests + Benjamini-Hochberg FDR ($`q \le 0.05`$). Verified to produce 0 false flags on an oracle screener and calibrated FPR on random screening.
   * **Power caveat:** At $`N_+ \approx 40`$ relevant studies, Fisher+BH detects a real 30%-vs-70% recall gap only ~20% of the time; when $`N_+ < 20`$ or missed positives $`< 5`$, `audit_selection_bias` returns an empty table with `df.attrs["underpowered"] = True` and `df.attrs["power_note"]` set so callers do not mistake low power for absence of bias.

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
* **Mechanism:** $G$ simultaneously lowers embedding separability (`2.5 → 1.0`), shifts observed facets $`F_{\text{obs}}`$, and reverses the held-out clinical effect $E$ (`+0.45 → -0.25`), while screening starts from `Seed` $`S_0`$ inside the dominant HIC cluster. Conditioning on $`S_r = 1`$ under greedy ranking, hard cutoffs, or salience proxies therefore under-samples LMIC and elusive strata even though **no observed facet deterministically leaks $E$ or $O$**.
* **Explicit limitations:** (1) Subgroup effects $E$ are strongly tied to observable facets $`F_{\text{obs}}`$; (2) text embeddings are synthetic unit-normalized Gaussian mixtures rather than real biomedical abstracts; (3) passing a simulator test only checks algorithmic sanity (e.g., boundedness, dead/sparse-facet safety)—it **never** proves real-world clinical benefit.

---

## 6. Evaluation: Honest Status & Pre-Registered Test-25 Protocol Lock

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

* **Controlled Causal Realistic-Abstract Benchmark ([`benchmarks/synth_realistic_v1/`](benchmarks/synth_realistic_v1/README.md), `1,600` cleaned local PubMed-style titles & abstracts, `CC-BY-4.0`):** Because Gaussian vectors in `simulator.py` cannot run real text rankers or blind Subgroup Discovery (DSSD) from prose, `src/evidence_aperture/synthetic_papers.py` + `experiments/generate_synthetic_corpus.py` sample structured clinical study cards from 4 explicit causal DAGs (`400` records each: `40` relevant across planted subgroups, `100` hard near-miss PICOS distractors, `260` background) and render them locally via Apple Silicon MLX (`mlx-community/Qwen2.5-7B-Instruct-4bit`, `0` template fallbacks). **Pre-lock audit fixes:** scrubbed 10 trial acronyms (`SYN0X-...`) that originally leaked subgroup IDs into 10 relevant abstracts, deterministically shuffled pool row ordering AND randomly renumbered all numeric record IDs in lockstep across every file (mean relevant position `177–198` and mean relevant ID rank `179–223` of `400`), scrubbed all synthetic/Dev terms from the clinical extraction prompt, and added automated pytest guards in `tests/test_synthetic_papers.py` and `tests/test_dssd.py`. **Scope caveat:** `synth_realistic_v1` is a **debugging and mechanism-ablation benchmark, not clinical proof** — planted strata are trivially separable in embedding space (near-100% nearest-neighbor same-stratum rate vs 33%–89% on real Dev-6), and the 5 representation tracks share the same 4 pools and Stage-1 scores. *(Anti-circularity rule: evaluate distinct model families — never `Qwen2.5` — as screeners/DSSD on `synth_realistic_v1`.)*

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
  * **31 strictly `CC-BY-4.0` clinical systematic reviews** (`10 pre_cutoff` 2022–2024 Cochrane + `21 post_cutoff` 2025–2026: 1 Cochrane + 20 non-Cureus peer-reviewed journals; `15/16` Test-25 post-cutoff reviews published strictly after the March 2026 `gemini-3.5-flash-lite` cutoff), spanning **43,596 PubMed pool entries (`43,233` unique PMIDs; `33,596` entries / `33,275` unique PMIDs in Test-25)** and **660 in-pool studies** (`660 / 709` PubMed-indexed = `93.1%`, range `80.0%–100.0%`; `660 / 757` all included studies = `87.2%`, range `63.2%–100.0%`).
  * **Locked Dev / Test split (`6 Dev` / `25 Test`, with `16` post-cutoff Test reviews):**
    * **`dev_6_probed` (`6` reviews):** the 6 reviews previously probed with single-pass `flash_lite`.
    * **`test_14_unseen_by_llm` (`14` reviews; `9` pre-cutoff, `5` post-cutoff):** original XML-repaired reviews unseen by any LLM (TF-IDF diagnostics were previously run on the original 20).
    * **`test_2026_untouched` (`11` reviews; `11` post-cutoff 2026):** freshly curated 2026 `CC-BY-4.0` reviews (`10,286` pool records, median $N=1,002$; `164/169` PubMed-indexed trials = `97.0%`; `164/174` all trials = `94.3%`; `166/166` XML-verified links) with **zero ranker runs (neither TF-IDF nor LLM)** — reserved strictly for the single-shot 2×2 Go/No-Go evaluation.
  * **XML-verified links & published evidence strata:** All 31 reviews are verified directly against their source JATS XMLs (**`843 / 843` in-pool trial–PMID links verified, `0` unverified** via `experiments/verify_ccby_against_xml.py`, including hand-verification of `PMC13817145` XML Tables 2–3; `38/38` pytest checks passing). *(Verifier caveat: for 151 links in 7 non-Cochrane reviews without per-study bibliography sections, the script verifies membership against the article's full reference list; independent spot-checks found 0 errors.)* Each primary axis is explicitly typed in `manifest.json` with a verbatim `source_sentence`: **4 formal pre-specified subgroup axes with interaction/moderation tests** (`CD013456` $P<0.001$, `PMC13833929` $P=0.004$, `PMC13853989` $p=0.011$, `PMC13846325` $p=0.0115$), **5 exploratory subgroups**, **10 published subgroup analyses**, **1 methodological stratification** (`PMC13739964`), and **11 comparison / treatment-arm evidence strata** (`2/31` reviews carry exact XML 2×2 outcome data: `PMC13739964` and `PMC13610895`).
  * **Important confounds, provenance, & Test headroom disclosed upfront:** (1) `pre_cutoff` (`10/10` Cochrane, median $N=1,720$) vs `post_cutoff` (`1` Cochrane + `20` non-Cochrane, median $N=1,002$) is confounded with journal style and pool size; (2) Stage-1 `FROZEN_SCREEN_PROMPT` sends Title + `protocol` PICOS fields, which name primary-axis values in `22/31` reviews (`17/25` Test — shared identically across `stage1_alone` and all diversification methods); (3) blind honest facets ([`honest_declared_facets.json`](benchmarks/ccby_v1/honest_declared_facets.json)) were authored strictly from the verbatim CC-BY-4.0 review titles + Background/Objective excerpts committed in [`honest_facets_provenance.json`](benchmarks/ccby_v1/honest_facets_provenance.json), and an independent zero-context blind coder classified facet-axis alignment BEFORE Test scoring in [`facet_match_coding.json`](benchmarks/ccby_v1/facet_match_coding.json) (`3/3` Dev-6, `15/10` Test-25, `4/7` Test-11; facets were never edited afterward); (4) of the 25 Test reviews, `14` (`test_14_unseen_by_llm`) already have published TF-IDF results and appeared in the Gemini title-recognition probe, while **`11` (`test_2026_untouched`) are strictly untouched**; (5) **structural Test headroom:** `16/25` Test reviews have only 2 scored strata ($\ge 3$ trials), `10/25` have $\le 12$ in-pool trials, and only `5/25` carry `pre_specified: true` axes. At 70% overall trial recall, perfect subgroup rebalancing adds **`+6.5 pts`** on average across Test-25 (`< 5 pts` in `8/25`, `>= 8 pts` in `8/25`; vs `+8.8 pts` on Dev-6 and `+3.8 pts` on Test-11). With per-review SD $`\approx 5\text{--}8`$ pts, $`N=25`$ detects a true mean gain of $`\approx 3.0\text{--}4.6`$ pts at 80% power — so a `+5 pt` Go is structurally unlikely, while a clean `NO_WORTHWHILE_GAIN` (`95% CI` wholly `< +5 pts`) is well-powered and publishable.
* **Original 20-Review TF-IDF Baseline Diagnostic (`dev_6_probed` + `test_14_unseen_by_llm`; `10 seeds/review`, `experiments/run_ccby_benchmark_diagnostic.py`, which excludes `test_2026_untouched` by default; `worst_ge3` strictly counts qualifying $\ge 3$-trial strata):**
  * **Primary unknown-budget composite (`K_avg(25,50,100)`):** `greedy_max` reaches `55.2%` trial recall `[45.6, 64.1]` and `53.0%` `sub_ge3` `[43.3, 62.3]` (`55.1%` pre vs `50.9%` post), versus `protocol+greedy` (`48.2%`) and `protocol_tfidf` (`37.4%`).
  * **At fixed human budgets (`greedy_max`):** `K=25`: `sub_ge3 = 28.9%` (`worst_ge3 < 25%` in `14/20`); `K=50`: `52.8%` (`55.3%` pre vs `50.2%` post; `worst_ge3 < 25%` in `8/20`); `K=100`: `77.4%` (`5/20`). At relative budgets: `5%` → `55.8%` `sub_ge3` (`worst_ge3 < 25%` in `7/20`); `10%` → `78.8%` (`3/20`).
* **20-Review Metadata-Assisted Recognition Probe Scored Against Included Trials:**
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
* **Observation, not a universal law:** Single-pass `flash_lite` ties many records at $`\ge 90`$, and tight budgets cut into those ties. When *every* relevant record scores $`\ge 90`$, reading the whole top group finds them all (`PMC13567361`, `PMC13853989`). When relevant records sit *outside* the top group, reading past $`M_{90}`$ still misses them (`PMC13765097`: only 57% of trials found at $`K=100`$ despite $`M_{90}=63`$, because 28/48 positives scored $`< 90`$ — a Stage 1 ranking failure).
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
| `g35_flash_lite_3pass_uniform` *(uniform 3 passes × all 6 Dev)* | **70.7%** | **71.7%** | 53.1% | **70.3%** | **88.6%** | 37.5% |
| `flash_lite_550c + medcpt_ce` (exact tie-break) | **72.2%** | **73.2%** | **58.4%** | 73.2% | 85.1% | **40.6%** |

  * **Uniform 3-pass shuffled averaging (`gemini-3.5-flash-lite`, bare API, `0 / 197` trials memorized, `0` missing records across all 6 Dev reviews):** Bringing all 6 Dev reviews to a uniform 3 shuffled passes lifts `CD015364` (HPV) from `34.4%` (1-pass) to `40.7%` (3-pass, `+6.3 pts`) and lifts overall Dev-6 `AvgK Trial` to `71.7%` (`AvgK Sub = 70.7%`, `K=100 Sub = 88.6%`). Test-25 will use the exact same uniform 3-pass protocol (`685` reqs/pass × 3 = `2,055` reqs, scored one pass at a time).
  * **Open neural cross-encoders fail standalone on multi-criterion Cochrane pools (`0%–8.7%` on `CD015443` / `CD015364`), even with `title_only` queries (`32.8%`).** Breaking ties inside multi-pass `gemini-3.5-flash-lite` with MedCPT *hurt* (`71.8% → 69.8%`) because weak neural scores degrade well-calibrated LLM scores on `CD015364`.
  * **Stronger frontier model (`gemini-3.5-flash`, bare API, 20 RPD Free Tier cap):** Completed Pass 1 on `PMC13739964` (`286/286`, `0/29` memorized) and jumped to **`93.0%` `AvgK Sub`** (`K=50` & `K=100`: **`100.0%`**) vs `73.8%` for 3-pass `gemini-3.5-flash-lite` (`+19.2 pts`).
  * **Remaining gaps justify testing interleaving in Step 4:** Small-trial reviews hit 100% at $K \ge 50$ once ranked well (`PMC13567361`, `PMC13853989`, `PMC13739964` under `gemini-3.5-flash`), but tight budgets ($K=25$) and trial-dense reviews keep large stratum disparities even after multi-pass/frontier ranking: `PMC13765097` 3-pass (`K=50`: `resveratrol` 73.3% vs **`omega_3` 22.5%**), `CD015443` 2-pass (`K=25`: `ivig`/`s1p` 100% vs **`cytotoxic` 5.0%**), `CD015364` (`K=100`: `9v` 100% vs **`2v_cervarix` 38.4%**), and `gemini-3.5-flash` on `PMC13739964` at `K=25` (`RCT` 100% vs **`prospective_cohort` 53.0%**).

* **Pre-Lock Uniform 3-Pass Dev-6 Dress Rehearsal (`experiments/run_locked_protocol.py`, 20 Seeds, `dev_locked_protocol_rehearsal.json`; 0 / 25 Test Reviews Touched):**
  We ran the exact locked end-to-end Test pipeline (`score` → `tag` → `rank` → SHA-256 verification → `evaluate`) on `dev_6_probed` (`28/28` cryptographic SHA-256 lock hashes verified, uniform 3-pass `gemini-3.5-flash-lite`, exact top-200 `Llama-3.1-8B` tags, and repaired calibrated `xQuAD` with `coverage_decay=0.5`). We started this project with **blind DSSD** (`active_ea_soft_holder`, official `pysubgroup` 2.0.0) and learned on Dev-6 that *spreading attention is easy, while discovering which clinical subgroups matter from noisy abstracts without guidance is hard* — motivating our lean **Declared-Facet Evidence Aperture** core for confirmatory testing, while retaining blind `active_ea_soft_holder` as a single locked exploratory arm (zero say in Go/No-Go).

  **A. Uniform 3-Pass Dev-6 Dress Rehearsal (`N=6`, 20 Seeds, `dev_locked_protocol_rehearsal.json`):**

| Method (Uniform 3-Pass Dev-6, `N=6`, 20 Seeds) | `AvgK Sub` ($\ge 3$) | `Δ Sub vs Ref` [95% CI] | `AvgK` Trial Rec | `Early Breadth` ($K=5..20$) | `Δ EB vs Ref` [95% CI] | `rU_aNDCG` ($\ge 3$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`stage1_alone`** (`gemini-3.5-flash-lite`, uniform 3p) | 70.7% | ref | **71.7%** | 73.1% | ref | 0.8298 |
| **`declared_aperture_holder`** *(honest — confirmatory)* | **71.0%** | `+0.3 [-4.2, +4.8]` | 70.0% | **78.5%** | **`+5.3 [+0.9, +9.7]`** | 0.8351 |
| `declared_aperture_andcg` *(honest, $\alpha$-nDCG)* | 70.7% | `-0.0 [-4.4, +4.3]` | 70.2% | 78.0% | **`+4.9 [+0.7, +9.0]`** | 0.8342 |
| `declared_turn_taking_plus_gen` *(honest, rival 1)* | 69.7% | `-1.0 [-3.7, +1.6]` | 70.4% | 75.3% | `+2.2 [-1.5, +5.8]` | 0.8306 |
| `declared_turn_taking_facets_only` *(honest, rival 2)* | 70.2% | `-0.5 [-6.0, +5.0]` | 69.3% | 76.4% | `+3.3 [-2.2, +8.7]` | 0.8366 |
| `declared_xquad` *(honest, calibrated $c=0.5, \lambda=0.5$)* | 70.6% | `-0.1 [-2.9, +2.8]` | 71.3% | 77.5% | **`+4.4 [+0.5, +8.2]`** | **0.8376** |
| `declared_per_facet_medcpt_rr` *(MedCPT per-facet + RR)* | 69.8% | `-0.9 [-2.6, +0.7]` | 69.5% | 70.7% | `-2.4 [-12.7, +7.9]` | 0.8207 |
| `declared_aperture_id_shuffled` *(control: same tagged, 5-pt bands)* | 70.9% | `+0.2 [-3.4, +3.9]` | 70.0% | 74.8% | `+1.7 [-3.4, +6.8]` | 0.8364 |
| `declared_aperture_any_tag` *(control: single "has any tag")* | **71.7%** | `+1.0 [-0.8, +2.9]` | 71.3% | 73.5% | `+0.3 [-1.2, +1.8]` | 0.8390 |
| `declared_aperture_full_shuffled` *(reference: top-200 shuffle)* | 62.9% | `-7.8 [-14.4, -1.2]` | 63.6% | 73.6% | `+0.5 [-5.3, +6.3]` | 0.8041 |
| `declared_aperture_published_llm_tagged` *(published names, 8B tags)* | 71.4% | `+0.7 [-2.4, +3.8]` | 70.5% | 82.0% | `+8.8 [-2.7, +20.3]` | 0.8387 |
| `declared_xquad_published_llm_tagged` *(published names, 8B tags)* | 71.4% | `+0.7 [-1.8, +3.3]` | 71.6% | 82.4% | `+9.3 [-2.5, +21.0]` | 0.8393 |
| **`declared_aperture_correct_tags_bound`** *(optimistic oracle bound)* | **75.9%** | `+5.3 [-4.4, +15.0]` | **73.2%** | **88.5%** | `+15.3 [-1.9, +32.5]` | **0.8815** |
| `declared_turn_taking_correct_tags_bound` *(optimistic oracle bound)* | 74.8% | `+4.1 [-4.7, +13.0]` | 72.1% | 83.4% | `+10.3 [-2.8, +23.4]` | 0.8697 |
| `tfidf_alone` *(static weak 2×2: title TF-IDF, zero LLM)* | 19.4% | ref | 19.2% | 15.6% | ref | 0.3639 |
| `tfidf_lex_turn_taking_plus_gen` *(static lexical facets)* | 26.2% | `+6.9 [-7.3, +21.0]` | 26.0% | 28.8% | `+13.2 [-7.2, +33.6]` | 0.4388 |
| `tfidf_lex_aperture_holder` *(static lexical facets)*\* | 27.2% | `+7.8 [-10.5, +26.2]` | 28.3% | 29.2% | `+13.5 [-7.8, +34.9]` | 0.4666 |
| `active_tfidf_greedy` *(secondary interactive: 20 starts, 1+5 seeds)* | **51.3%** | ref | **54.3%** | 41.4% | ref | 0.6157 |
| `active_tfidf_aperture` *(secondary interactive + Aperture)* | 50.4% | `-0.9 [-8.1, +6.2]` | 51.8% | 44.6% | `+3.2 [-2.3, +8.6]` | 0.6385 |
| `click_yield_aperture_honest` *(secondary interactive LLM clicks)* | 71.0% | `+0.4 [-4.2, +4.9]` | 69.7% | 71.4% | `-1.7 [-9.3, +5.9]` | 0.8074 |
| `ea_soft_holder_0fb` *(exploratory blind DSSD, 0-feedback)* | 68.0% | `-2.7 [-6.3, +0.9]` | 69.2% | 74.1% | `+0.9 [-8.3, +10.2]` | 0.8094 |
| `active_greedy` *(exploratory per-paper active LR on LLM)* | 68.8% | `-1.8 [-7.8, +4.0]` | 72.1% | 72.3% | `-0.9 [-8.3, +6.6]` | 0.7780 |
| `active_pysubgroup_dssd` *(exploratory official `ps.DSSD`)* | 68.0% | `-2.7 [-8.5, +3.1]` | 71.5% | 70.9% | `-2.2 [-8.4, +3.9]` | 0.7862 |
| `active_ea_soft_holder` *(exploratory locked blind DSSD)* | 68.1% | `-2.6 [-9.8, +4.6]` | 70.4% | 72.8% | `-0.3 [-9.9, +9.3]` | 0.8016 |

  *\*Notes on controls, bounds, and single-review outliers on Dev-6 ($N=6$):*
  1. **Controls separate facet identity from tag preference:** On Primary `AvgK Sub`, `declared_aperture_id_shuffled` (`70.9%`) and `declared_aperture_any_tag` (`71.7%`) match or edge `declared_aperture_holder` (`71.0%`), showing no facet-identity gain on `AvgK Sub` on Dev-6. On **`Early Breadth`**, however, `any_tag` does nothing (`73.5%` vs `73.1%` Stage-1) while `declared_aperture_holder` reaches **`78.5%` (`+5.3 pts [+0.95, +9.69]`, up in `5/6`, tied at 100% on the 6th)** and leads `id_shuffled` (`74.8%`) by `+3.63 pts [-1.32, +8.57]` — making `Early Breadth` vs both `stage1_alone` and `id_shuffled` our lead secondary hypothesis for Test-25.
  2. **Tagging accuracy vs. interleaving ceiling (`correct_tags_bound`):** Local `Llama-3.1-8B` exact multi-label accuracy on relevant papers against published strata names is `27.7%` on HPV (`CD015364`), `55.6%` on `PMC13567361`, `70.4%` on `PMC13739964`, `77.8%` on `CD015443`, `83.3%` on `PMC13765097`, and `100%` on `PMC13853989`. Replacing noisy 8B tags with exact ground-truth strata on relevant papers (`correct_tags_bound`) lifts `CD015364` from `40.7% → 64.5%` (`+23.8 pts`) and lifts Dev-6 macro to **`75.9%` (`+5.3 pts`) Primary** and **`88.5%` (`+15.3 pts`) Early Breadth** (ahead of turn-taking `74.8% / 83.4%`), pinpointing tagger noise as a major bottleneck.
  3. **Calibrated `xQuAD` (`coverage_decay=0.5`) is a genuine rival:** Fixing the raw-probability saturation bug turns `declared_xquad` into a close competitor (`77.5%` Early Breadth, `+4.4 pts [+0.5, +8.2]`, `0.8376` `aNDCG>=3`). Plain turn-taking (`facets_only`: `76.4%`, `plus_gen`: `75.3%`) is also close enough that Dev-6 fails the Turn-Taking recommendation clause (`recommend_aperture_over_turn_taking = False`).
  4. **Weak-ranker & interactive cautions:** Static weak-ranker `tfidf_lex_aperture_holder` (`+7.8 pts [-10.5, +26.2]`) is driven by one 9-trial review (`PMC13567361`, `+40.8 pts`; mean across the other 5 reviews is `+1.2 pts`, and `PMC13739964` loses `-10.2 pts`). With fair 20 random starts (1 relevant + 5 irrelevant, seeds excluded), interactive `active_tfidf_aperture` (`50.4%`) shows no detectable gain over `active_tfidf_greedy` (`51.3%`; `-0.9 [-8.1, +6.2]`, Early Breadth `+3.2 [-2.3, +8.6]`). Descriptive `SmMiss25` across the 2 Dev reviews that have 1–2 trial strata (40 review×seed runs) drops from `0.80` (`stage1_alone`) to `0.25` (`declared_aperture_holder`).

  **Pre-Registered Moderator Hypotheses (To Be Populated by Test-25; Six Dev Reviews Cannot Settle This):**
  Rather than claiming a proven regime map from $N=6$ Dev reviews, we pre-register four moderators to be filled in by Test-25:
  * **Facet-axis alignment (`facet_match_coding.json`, `15` matched vs `10` orthogonal on Test-25):** On Dev-6, `facet_match=True` ($n=3$) averaged `+2.0 pts` Primary / `+6.9 pts [+0.7, +13.1]` Early Breadth (`3/3` up), whereas `facet_match=False` ($n=3$) averaged `-1.5 pts` Primary / `+3.8 pts` Early Breadth (hurt on `PMC13739964` `-7.1 pts` Primary where an orthogonal `14%`-precision device facet bumped 2 of 3 RCTs past `K=25`).
  * **Structural rebalancing headroom (`rebal_ge_8pts`, `8` reviews on Test-25):** On Dev-6, the 4 reviews with $\ge 8$ pts headroom averaged `+7.7 pts [+3.6, +11.7]` Early Breadth (`4/4` up), while saturated small reviews (`PMC13567361`, `PMC13853989`) have zero room to improve.
  * **Stage-1 ranker strength (static 2×2: `tfidf_alone` vs uniform 3-pass `gemini-3.5-flash-lite`):** Tests whether diversification adds more when Stage-1 is weak than when Stage-1 is strong (while `active_tfidf` is tested separately as a secondary interactive arm with no detectable Dev-6 effect).
  * **Facet tagger accuracy (`published_llm_tagged` vs `correct_tags_bound`):** Quantifies how much headroom is lost to local 8B tagging errors versus the interleaving algorithm itself.

  **B. Historical Pre-Lock Exploratory Blind DSSD Ablation (20 Seeds, Scrubbed Prompt, `llm_clinical` Track; Earlier Mixed-Pass Dev-6 Reference & Cleaned Synthetic):**
  *(Demoted to exploratory/appendix status in the main paper narrative: blind DSSD adds substantial complexity and trails frozen Stage-1 on real Dev-6 across every representation track; `active_ea_soft_holder`, `active_pysubgroup_dssd`, `active_greedy`, `ea_soft_holder_0fb`, and `pysubgroup_dssd_rr_0fb` remain included in the Test-25 runner strictly as exploratory rows with zero say in Go/No-Go.)*

| Method (`llm_clinical` Track, 20 Seeds, Scrubbed Prompt) | Synth (`N=4`) `AvgK Sub` | Synth `aNDCG` ($\ge 3$ / All) | Synth `K=25 Wst` | Real Dev-6 (`N=6`) `AvgK Sub` | Real `Δ vs S1` [95% CI] | Real `aNDCG` ($\ge 3$ / All) | Real `aNDCG` (`K1..25` / `25..100`) | Real `SmMiss25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage1_alone` (frozen multi-pass LLM on Dev-6) | 51.4% | 0.656 / 0.628 | 0.0% | **71.8%** | ref | **0.835 / 0.837** | 0.533 / **0.938** | 1.35 |
| `embed_kmeans_rr` (spherical k-means) | 47.8% | 0.676 / 0.648 | 0.5% | 68.8% | `-3.0 [-6.3, +0.2]` | 0.821 / 0.819 | 0.514 / 0.920 | 2.10 |
| `pysubgroup_beam_rr` (official `ps.BeamSearch`) | 50.8% | 0.653 / 0.625 | 0.0% | 70.0% | `-1.8 [-6.1, +2.5]` | 0.832 / 0.827 | 0.526 / 0.927 | 1.45 |
| `pysubgroup_dssd_rr` (official `ps.DSSD`, full pool)* | 53.5% | 0.669 / 0.640 | 0.0% | 66.9% | `-4.9 [-10.8, +1.1]` | 0.804 / 0.803 | 0.484 / 0.910 | 0.80 |
| `pysubgroup_dssd_plaus_rr` (`ps.DSSD`, plausible) | 51.5% | 0.633 / 0.605 | 0.0% | 68.7% | `-3.1 [-5.8, -0.3]` | 0.809 / 0.801 | 0.506 / 0.899 | 2.00 |
| `pysubgroup_dssd_direct_ru_0fb` (`ps.DSSD` + Aperture rank) | 53.4% | 0.655 / 0.627 | 0.0% | 69.9% | `-1.9 [-3.6, -0.2]` | 0.810 / 0.807 | 0.460 / 0.922 | 1.85 |
| `ea_soft_holder_0fb` (Aperture soft rules, 0-feedback) | 51.6% | 0.667 / 0.641 | 3.0% | 69.2% | `-2.6 [-11.0, +5.8]` | **0.836 / 0.840** | 0.527 / **0.944** | 1.80 |
| `active_greedy` *(per-paper feedback update)* | 69.3% | 0.744 / 0.709 | 0.0% | 69.1% | `-2.7 [-10.5, +5.1]` | 0.788 / 0.784 | 0.525 / 0.870 | 0.95 |
| `active_greedy_batch10` *(batch-of-10 reference)* | 65.2% | 0.723 / 0.689 | 0.0% | 70.4% | `-1.4 [-7.2, +4.4]` | 0.797 / 0.794 | 0.529 / 0.883 | 0.80 |
| `active_pysubgroup_dssd` (official `ps.DSSD` + RR) | 66.5% | 0.736 / 0.702 | 0.0% | 69.6% | `-2.2 [-6.7, +2.3]` | 0.801 / 0.798 | 0.506 / 0.895 | 0.65 |
| `active_pysubgroup_dssd_direct_ru` (`ps.DSSD` + direct-rU) | 66.2% | 0.735 / 0.700 | 0.5% | 66.8% | `-5.0 [-15.8, +5.9]` | 0.786 / 0.786 | 0.459 / 0.894 | 0.55 |
| `active_dssd_doc_aperture` (hard 2-scale Doc-DSSD) | 67.8% | **0.782 / 0.748** | 3.1% | 68.9% | `-2.9 [-8.8, +3.1]` | 0.824 / 0.820 | 0.532 / 0.916 | **0.45** |
| **`active_ea_soft_holder`** (locked blind candidate) | **70.2%** | 0.772 / 0.735 | **4.9%** | 69.7% | `-2.1 [-7.2, +3.1]` | 0.821 / 0.820 | **0.540** / 0.913 | **0.60** |
| `active_ea_soft_andcg` (Aperture, `α-nDCG`, clinical lens) | 62.9% | 0.754 / 0.721 | 3.2% | 68.2% | `-3.6 [-10.5, +3.2]` | 0.808 / 0.806 | 0.489 / 0.911 | 1.20 |
| `active_ea_soft_flat` (flat lens ablation $\lambda=0$) | 65.4% | 0.772 / 0.740 | 2.3% | 68.9% | `-2.9 [-10.6, +4.8]` | 0.824 / 0.817 | 0.524 / 0.915 | 1.45 |
| `active_ea_soft_rules_rr` (Aperture rules + RR ablation) | 66.8% | 0.762 / 0.728 | 1.0% | 69.2% | `-2.6 [-8.4, +3.2]` | 0.815 / 0.808 | 0.515 / 0.906 | 1.05 |
| `active_ea_soft_holder_shuffled` (negative control) | 58.9% | 0.749 / 0.716 | 5.2% | 65.7% | `-6.1 [-10.5, -1.6]` | 0.794 / 0.785 | 0.487 / 0.884 | 1.45 |
| `oracle_axis_rr` (hidden-axis upper bound) | 91.7% | 0.942 / 0.942 | 39.2% | 93.4% | `+21.6 [+5.1, +38.0]` | 0.946 / 0.949 | 0.800 / 0.999 | 0.00 |

  *\*Note on `pysubgroup.DSSD` missing-data behavior:* Because local `Llama-3.1-8B` extracts attributes only for the top-200 Stage-1 papers per review, remaining rows carry `"unknown"`; `pysubgroup_dssd_rr` scored lower (`66.9%` `0-fb`) when attributes are missing for most rows, rising to `69.3%` under MedCPT Soft Wordification (`soft_clinical_medcpt`). Across all 5 Dev-6 tracks (20 seeds), `active_ea_soft_holder` scored `65.3%` (`tfidf_concepts`), `69.1%` (`soft_tfidf_medcpt`), `69.7%` (`llm_clinical`), `69.3%` (`soft_clinical_medcpt`; `active_ea_soft_flat`: `71.1%`), and `68.3%` (`soft_hybrid_medcpt`) — always trailing frozen `stage1_alone` (`71.8%`) on `AvgK Sub`, while consistently beating shuffled facets (`+1.1` to `+5.9 pts`) and beating `active_greedy` on `rU_aNDCG` (`+0.015` to `+0.042`).

  **C. Cleaned 20-Seed `synth_realistic_v1` Summary Across All 5 Representation Tracks (4 Shared Scenarios) & Full Meta-Analysis Errors (`K=25 / K=50 / K=100`):**

| Representation Track (`synth_realistic_v1`, 4 Shared Scenarios, 20 Seeds) | `active_greedy` (per-paper) (`AvgK Sub / aNDCG All / K25 Wst`) | `active_pysubgroup_dssd` (`ps.DSSD`) | **`active_ea_soft_holder`** (`Shuffled` control) |
| :--- | :---: | :---: | :---: |
| `tfidf_concepts` (zero-LLM hard concepts) | `69.9% / 0.722 / 0.0%` | `66.5% / 0.709 / 0.0%` | `69.4% /` **`0.753 / 4.2%`** (`60.9%`) |
| `soft_tfidf_medcpt` (zero-LLM MedCPT Soft Wordif.) | `69.5% / 0.717 / 0.0%` | `64.7% / 0.681 / 0.0%` | `69.2% /` **`0.755 / 9.3%`** (`60.1%`) |
| `llm_clinical` (cleaned 9-col `Llama-3.1` + TfidfSvd) | `69.3% / 0.709 / 0.0%` | `66.5% / 0.702 / 0.0%` | **`70.2% / 0.735 / 4.9%`** (`58.9%`) |
| `soft_clinical_medcpt` (cleaned 9-col + MedCPT) | `68.5% / 0.708 / 0.0%` | `66.0% / 0.694 / 0.0%` | `68.2% /` **`0.720`** `/ 0.0%` (`59.4%`) |
| `soft_hybrid_medcpt` (cleaned 9-col + TF-IDF + MedCPT) | `70.9% / 0.728 / 0.0%` | `66.7% / 0.697 / 0.2%` | `70.0% /` **`0.751 / 3.4%`** (`61.0%`) |

  *Full 20-seed Meta-Analysis Absolute Effect Error (`llm_clinical` track, all 4 scenarios, `K=25 / K=50 / K=100`):*
  - `stage1_alone`: `SYN01 3.00/1.88/0.43` · `SYN02 0.30/0.17/0.03` · `SYN03 0.22/0.17/0.08` · `SYN04 0.15/0.14/0.06`
  - `active_greedy` (per-paper): `SYN01 2.62/0.79/0.00` · `SYN02 0.17/0.01/0.00` · `SYN03 0.18/0.14/0.01` · `SYN04 0.15/0.08/0.00`
  - `active_pysubgroup_dssd`: `SYN01 2.53/0.76/0.23` · `SYN02 0.22/0.11/0.00` · `SYN03 0.17/0.14/0.01` · `SYN04 0.15/0.07/0.00`
  - `active_ea_soft_holder`: `SYN01 2.22/0.45/0.00` · `SYN02 0.25/0.02/0.00` · `SYN03 0.23/0.10/0.01` · `SYN04 0.15/0.08/0.00` *(helps `SYN01` at `K=25/50` and `SYN03` at `K=50`, worse than greedy on `SYN02`/`SYN03` at `K=25`)*

  * **Honest synthesis of Phase-1 findings:**
    1. **Prompt-leakage removal mattered:** Scrubbing `curcumin` / `omega_3` from `CLINICAL_PROPOSITION_PROMPT` and averaging 20 seeds moved blind Dev-6 `llm_clinical` Aperture from slightly above `stage1_alone` (`72.6%–72.9%` on 10 leaked seeds) to `-2.1 pts` below (`69.7%` vs `71.8%`). On real Dev-6, logistic-regression feedback degrades well-calibrated multi-pass LLM scores late (`K=25..100` `rU_aNDCG` falls from `0.938` to `0.870` for `active_greedy` and `0.913` for `active_ea_soft_holder`).
    2. **Declared-facet zero-feedback Aperture is the clean confirmatory candidate — and Dev-6 does NOT predict a `+5 pt` Go on `AvgK Sub`:** Even with `published_llm_tagged` strata names, zero-feedback declared Aperture is `+0.7 pts [-2.4, +3.8]` on uniform 3-pass `AvgK Sub` (`+0.3 pts [-4.2, +4.8]` on blind honest facets; `+5.3 pts` only under exact `correct_tags_bound`). Its strongest Dev-6 signal is **`Early Breadth` over $K=5,10,15,20$** (`73.1% → 78.5%`, `+5.3 pts [+0.95, +9.69]`, up in `5/6`, vs `73.5%` `any_tag`, `74.8%` `id_shuffled`, and `77.5%` calibrated `xQuAD`), which is locked strictly as a secondary hypothesis for Test-25.
    3. **Cleaned synthetic debugging results:** After removing trial acronyms, shuffling pools, renumbering IDs, and equalizing per-paper `active_greedy`, `active_ea_soft_holder` beats `active_pysubgroup_dssd` across all 5 tracks (`+2.2` to `+4.5 pts`), drops `-8.5` to `-11.3 pts` under shuffled facets, matches/edges per-paper `active_greedy` on `llm_clinical` (`70.2%` vs `69.3%`), and improves `rU_aNDCG` (`+0.012` to `+0.038`) and `K=25 Worst` (`3.4%–9.3%` vs `0.0%`) on 4/5 tracks.

### F. Pre-Registered Single-Shot Test-25 Results (OSF [`10.17605/OSF.IO/9FDWR`](https://doi.org/10.17605/OSF.IO/9FDWR) · Tag `v1.3-pre-test-lock`)

Executed strictly per [`benchmarks/ccby_v1/PROTOCOL_LOCK.md`](benchmarks/ccby_v1/PROTOCOL_LOCK.md) with **zero post-lock code edits**:
- **Pre-registration & tag:** Tag `v1.3-pre-test-lock` (`ad122d9`) posted publicly to OSF ([`https://osf.io/9fdwr`](https://osf.io/9fdwr), DOI `10.17605/OSF.IO/9FDWR`) before scoring any Test review.
- **Pass-by-pass uniform Stage-1 scoring (`0` missing, `0` content refusals):** `33,596` Test-25 records × 3 shuffled passes = `100,788` `gemini-3.5-flash-lite` scorings (`25/25` memorization probes).
- **Pre-evaluation cryptographic freeze:** Local MLX `Llama-3.1-8B` tagged exact top-200 honest facets, top-200 published strata names, and 260-row exploratory clinical tables across all 25 reviews; the **19 zero-label static rankings** (`test25_locked_rankings.json.gz`, `sha256=0794af70b500e7ba`) and [`test25_lock_manifest.json`](benchmarks/ccby_v1/test25_lock_manifest.json) (**130 artifact SHA-256 hashes** + 5 prompt hashes) were committed and pushed to GitHub at **`6506502`** *before* ground-truth labels were joined once (`104/104` verified programmatically at `evaluate`; all `130/130` verified against committed files; the 8 label-dependent arms — 2 oracle-relevant-tag bounds, `click_yield`, 2 active TF-IDF, 3 cold-start active LLM/DSSD — are necessarily evaluated at `evaluate` time → [`test25_locked_protocol_results.json`](benchmarks/ccby_v1/test25_locked_protocol_results.json)).

#### 1. Complete Test-25 Results Table (All 27 Pre-Registered Arms + 2 Post-Hoc Leak Controls, `N=25`, 20 Seeds)

| Method (Test-25, Uniform 3-Pass, `N=25`, 20 Seeds) | Info / Lock | `AvgK Sub` ($`\ge 3`$) | `Δ Sub vs Ref` [95% CI] | `AvgK` Trial Rec | `Early Breadth` ($`K=5..20`$) | `Δ EB vs Ref` [95% CI] | `rU_aNDCG` ($`\ge 3`$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`stage1_alone`** (`gemini-3.5-flash-lite`, uniform 3p) | Zero-FB / Lock | 76.7% | ref | 77.0% | 78.3% | ref | 0.8648 |
| **`declared_aperture_holder`** *(honest — confirmatory)* | Zero-FB / Lock | 76.3% | `-0.4 [-2.3, +1.6]` | 75.8% | **81.2%** | `+3.0 [-3.0, +9.0]` | 0.8677 |
| `declared_aperture_andcg` *(honest, $`\alpha`$-nDCG)* | Zero-FB / Lock | 75.8% | `-0.9 [-3.0, +1.1]` | 75.3% | 81.5% | `+3.3 [-3.3, +9.8]` | 0.8668 |
| **`declared_turn_taking_plus_gen`** *(honest, rival 1)* | Zero-FB / Lock | **77.3%** | `+0.6 [-0.9, +2.0]` | 77.3% | 79.4% | `+1.1 [-3.0, +5.3]` | **0.8705** |
| `declared_turn_taking_facets_only` *(honest, rival 2)* | Zero-FB / Lock | 76.5% | `-0.2 [-1.8, +1.4]` | 76.2% | 79.7% | `+1.4 [-3.6, +6.4]` | 0.8660 |
| **`declared_xquad`** *(honest, calibrated $`c=0.5, \lambda=0.5`$)* | Zero-FB / Lock | **77.3%** | `+0.6 [-0.6, +1.8]` | **77.4%** | 80.5% | `+2.3 [-3.4, +8.0]` | 0.8686 |
| `declared_per_facet_medcpt_rr` *(MedCPT per-facet + RR)* | Zero-FB / Lock | 74.8% | `-1.9 [-3.9, +0.1]` | 74.5% | 73.9% | `-4.3 [-10.7, +2.1]` | 0.8393 |
| `declared_aperture_id_shuffled` *(control: 5-pt bands)* | Zero-FB / Lock | 74.3% | `-2.4 [-3.9, -0.9]` | 74.2% | 75.8% | `-2.5 [-6.0, +1.0]` | 0.8535 |
| `declared_aperture_any_tag` *(control: single "has any tag")* | Zero-FB / Lock | 76.5% | `-0.2 [-1.3, +0.8]` | 76.4% | 76.4% | `-1.9 [-5.4, +1.6]` | 0.8640 |
| `declared_aperture_full_shuffled` *(reference: top-200 shuffle)* | Zero-FB / Lock | 69.7% | `-7.0 [-8.5, -5.5]` | 69.8% | 76.7% | `-1.5 [-4.6, +1.6]` | 0.8411 |
| `declared_aperture_published_llm_tagged` *(published, 8B tags)* | Zero-FB / Lock | 74.9% | `-1.8 [-4.5, +0.9]` | 74.9% | 82.3% | `+4.1 [-1.6, +9.7]` | 0.8681 |
| `declared_turn_taking_published_llm_tagged` *(published, 8B)* | Zero-FB / Lock | 76.5% | `-0.2 [-1.8, +1.4]` | 76.7% | 82.5% | `+4.2 [-1.3, +9.8]` | 0.8662 |
| `declared_xquad_published_llm_tagged` *(published, 8B)* | Zero-FB / Lock | 76.8% | `+0.1 [-0.8, +1.0]` | 76.9% | 82.6% | `+4.4 [-0.2, +8.9]` | 0.8696 |
| `ea_soft_holder_0fb` *(exploratory blind DSSD, 0-feedback)* | Zero-FB / Lock | 71.2% | `-5.5 [-7.7, -3.3]` | 71.9% | 77.2% | `-1.1 [-7.4, +5.2]` | 0.8468 |
| `pysubgroup_dssd_rr_0fb` *(exploratory official `ps.DSSD`)* | Zero-FB / Lock | 71.5% | `-5.2 [-7.1, -3.2]` | 71.7% | 73.5% | `-4.8 [-10.4, +0.9]` | 0.8408 |
| `tfidf_alone` *(static weak 2×2: title TF-IDF, zero LLM)* | Zero-FB / Lock | 18.4% | ref | 18.3% | 16.7% | ref | 0.3177 |
| `tfidf_lex_turn_taking_plus_gen` *(static lexical facets)* | Zero-FB / Lock | 21.3% | `+2.9 [+0.1, +5.7]` | 21.3% | **20.8%** | `+4.2 [+0.2, +8.1]` | 0.3737 |
| **`tfidf_lex_aperture_holder`** *(static lexical facets)* | Zero-FB / Lock | **23.5%** | **`+5.1 [+1.8, +8.4]`** | **23.8%** | **20.3%** | **`+3.7 [+0.6, +6.8]`** | **0.4009** |
| `tfidf_per_facet_rr` *(static per-facet TF-IDF RR)* | Zero-FB / Lock | 21.8% | `+3.4 [+0.3, +6.4]` | 21.4% | 19.3% | `+2.7 [-1.7, +7.1]` | 0.3756 |
| `active_tfidf_greedy` *(secondary interactive: 20 starts, 1+5)* | Clicks / Eval | 53.7% | ref | 53.8% | 46.0% | ref | 0.6710 |
| **`active_tfidf_aperture`** *(secondary interactive + Aperture)* | Clicks / Eval | **56.7%** | **`+3.0 [+0.8, +5.2]`** | **56.4%** | **50.4%** | `+4.5 [-0.1, +9.0]` | **0.7043** |
| `click_yield_aperture_honest` *(secondary interactive clicks)* | Clicks / Eval | 75.2% | `-1.5 [-3.6, +0.6]` | 75.2% | 78.3% | `+0.1 [-5.2, +5.3]` | 0.8555 |
| **`active_greedy`** *(cold-start hybrid: LLM + per-paper LR)* | Clicks / Eval | **80.2%** | **`+3.5 [+1.4, +5.6]`** | **80.0%** | 78.3% | `+0.1 [-1.1, +1.2]` | **0.8772** |
| `active_pysubgroup_dssd` *(cold-start active `ps.DSSD`)* | Clicks / Eval | 75.4% | `-1.3 [-3.7, +1.1]` | 75.3% | 75.5% | `-2.8 [-8.3, +2.8]` | 0.8634 |
| `active_ea_soft_holder` *(cold-start locked blind DSSD)* | Clicks / Eval | 73.8% | `-2.9 [-5.5, -0.3]` | 74.2% | 75.8% | `-2.4 [-9.2, +4.4]` | 0.8493 |
| `oracle_bound_id_shuffled` *(post-hoc oracle leak ctrl)* | Oracle / Post-hoc | 77.8% | `+1.1 [-0.3, +2.6]` | 77.9% | 79.5% | `+1.3 [-0.2, +2.7]` | — |
| `oracle_bound_any_tag` *(post-hoc oracle leak ctrl)* | Oracle / Post-hoc | 79.1% | `+2.4 [+1.3, +3.5]` | 79.4% | 79.3% | `+1.0 [+0.4, +1.7]` | — |
| `declared_turn_taking_correct_tags_bound` *(optimistic oracle)* | Oracle / Eval | 79.5% | `+2.8 [+1.3, +4.2]` | 79.1% | 88.7% | `+10.5 [+5.3, +15.6]` | 0.8877 |
| **`declared_aperture_correct_tags_bound`** *(optimistic oracle)* | Oracle / Eval | **81.7%** | **`+5.1 [+3.4, +6.7]`** | **80.8%** | **89.5%** | **`+11.2 [+5.9, +16.5]`** | **0.8996** |

#### 2. Pre-Registered Subsets & Moderator Breakdown (Test-25)

| Pre-Registered Subset | $N$ | Mean Headroom | Verdict (`Ap - S1`) | Primary `Δ Sub` [95% CI] | `Early Breadth Δ` [95% CI] | `Ap - IDSh` (EB) [95% CI] | `Active TF-IDF Δ` [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Test-25** | **25** | **6.5%** | **`NO_WORTHWHILE_GAIN`** | `-0.4 [-2.3, +1.6]` | `+3.0 [-3.0, +9.0]` (`15/25`, $`p=0.424`$) | **`+5.5 [+1.1, +9.9]`** | **`+3.0 [+0.8, +5.2]`** |
| `test_2026_untouched` | 11 | 3.9% | `NO_WORTHWHILE_GAIN` | `-0.6 [-4.1, +2.9]` | `-0.8 [-12.6, +10.9]` (`6/11`) | `+3.8 [-4.3, +11.8]` | `+3.0 [-0.3, +6.2]` |
| `mem_unfamiliar` *(0/16 post-cutoff)* | 16 | 5.6% | `NO_WORTHWHILE_GAIN` | `-0.5 [-3.6, +2.5]` | `+1.7 [-7.5, +10.8]` (`9/16`) | `+4.5 [-1.9, +10.8]` | **`+2.6 [+0.4, +4.8]`** |
| `facet_match_true` | 15 | 7.1% | `NO_WORTHWHILE_GAIN` | `-0.9 [-3.9, +2.1]` | `+3.7 [-4.2, +11.5]` (`9/15`) | **`+5.9 [+0.1, +11.8]`** | **`+3.5 [+0.4, +6.5]`** |
| `facet_match_false` | 10 | 5.6% | `NO_WORTHWHILE_GAIN` | `+0.5 [-2.0, +2.9]` | `+1.9 [-9.5, +13.4]` (`6/10`) | `+4.8 [-3.2, +12.8]` | `+2.3 [-1.4, +6.1]` |
| `rebal_ge_8pts` *(underpowered)* | 8 | 12.0% | `NO_WORTHWHILE_GAIN` | `-1.5 [-6.3, +3.4]` | `+3.5 [-10.1, +17.1]` (`5/8`) | `+7.7 [-0.4, +15.9]` | `+2.1 [-1.8, +6.0]` |
| `pre_specified` *(underpowered)* | 5 | 5.1% | `INCONCLUSIVE` | `+1.8 [-2.7, +6.3]` | `+6.2 [-9.2, +21.6]` (`4/5`) | `+7.3 [-6.2, +20.8]` | `+2.6 [-1.4, +6.6]` |

#### 3. Empirical Regime Map (Populated by Test-25 & Post-Hoc Diagnostics / Ablations `X1`–`X3`)
1. **Confirmatory strong-LLM arm (`NO_WORTHWHILE_GAIN`, Turn-Taking simpler):** No zero-feedback method beat `stage1_alone` (`76.7%`) on Primary (`Aperture`: `-0.38 [-2.30, +1.55]`; post-March-2026 sensitivity `n=15`: `+0.27 [-2.41, +2.95]`; `turn_taking_plus_gen`: `+0.57 [-0.89, +2.04]`; calibrated `xQuAD`: `+0.61 [-0.58, +1.80]`). Whole-stratum omission was a tight-budget finding (`0/500` Stage-1 runs combined $`\ge 80\%`$ recall with a missing stratum; omission `78.0%` at $`K=5`$, `42.8%` at $`K=10`$, `4.0%` at $`K=100`$). Plain turn-taking also missed fewer small strata (`SmMiss25`: `1.55` vs `2.00` Aperture vs `3.75` Stage-1).
2. **Lexical TF-IDF retrieval gains vs. flat query expansion (`X2`):** Static lexical Aperture (`+5.08 [+1.79, +8.37]` equal-strata vs `+5.31 [+1.97, +8.64]` equal-study over $`\ge 3`$-study strata; diff `-0.23 [-0.52, +0.07]`) reflected lexical retrieval rather than balancing: flat query expansion combining title + all facet terms with **zero interleaving** (`tfidf_expanded_query_alone`) reached **`33.46%` (`+15.04 [+8.61, +21.46]` vs `tfidf_alone`, beating Aperture by `+9.96`, $`p=0.0002`$)**. Fair-start `active_tfidf_aperture` gained `+3.01 [+0.82, +5.20]` (`+2.66` equal-study).
3. **Oracle controls, cross-family `Qwen2.5-14B` audit, & additive ablation (`X1`):** Recomputed from saved 200-record tag maps (`paper/merged_revision_audit.json`), `Llama-3.1-8B` averaged `63.0%` exact accuracy (median `58.3%`, Spearman $`\rho=0.312, p=0.129`$; all-pool `60.1%`, $`\rho=0.267`$) and `Qwen2.5-14B` averaged `69.9%` (median `75.0%`, $`\rho=0.414, p=0.040`$, non-sig in `8/25` LOO runs; all-pool `66.9%`, $`\rho=0.381`$). Optimistic oracle bounds carried a `+2.40 [+1.33, +3.47]` any-tag control gain and a `+2.28 [+1.07, +3.49]` shared-oracle contrast vs turn-taking. Under `Qwen2.5-14B`, multiplicative `aperture_holder` still lost on Primary (`-1.79` honest / `-1.27` published; `any_tag` `-1.85 / -1.70`, Primary residual `+0.06 / +0.43`); raising multiplicative $`\beta \in [0,1]`$ did not remove the drop (`-1.46` / `-1.07`), whereas **additive-relevance Hölder (`w=0.30`)** recovered Primary (`77.56%` honest, `77.67%` published). Early Breadth rose with **published strata names only** (`turn_taking_plus_gen` `+5.47` [unadjusted $`p=0.020`$], `xQuAD` `+6.97` [$`p=0.052`$], additive Hölder `+6.67` [$`p=0.018`$]; no clear Primary change; **none survived Benjamini–Hochberg FDR across 40 core contrasts**, smallest positive $`q=0.196`$).
4. **Simulated human-click workflow & cadence-matched blind DSSD (`X3`):** Separating regimes isolates the LLM prior (`53.7% → 76.7%`) from simulated per-paper click feedback (`active_greedy`: **`80.2%`**, `+3.48 [+1.38, +5.57]`; cadence-matched `active_greedy_batch10`: `79.2%`, `+2.48 [+0.55, +4.40]`). Blind DSSD lost across 3/4 arms (`-2.89` to `-5.53`; `active_pysubgroup_dssd` `-1.30` n.s. vs Stage-1), and **both** active DSSD arms lost significantly against cadence-matched `active_greedy_batch10` (`-3.78 [-5.79, -1.76]` and `-5.37 [-7.47, -3.26]`).
5. **Metadata-assisted recognition probe (`FROZEN_MEM_PROMPT`):** Supplies review ID, title, journal, and publication date. `gemini-3.5-flash-lite` self-reported familiarity on `9/9` pre-cutoff Cochrane reviews vs `0/16` post-cutoff reviews (`0/340`). Hand audit confirmed `17/220` (`7.7%`) genuine included studies across those 9 reviews (noting a year-suffix regex quirk in `CD004065` where `Dellon 2022` paired to `Dellon 2021b` and `Straumann 2013` to `Straumann 2010b`, though both recalled studies exist in truth). Self-reported familiarity does not establish training-set membership, and pre-cutoff status is collinear with Cochrane provenance.

#### 4. Post-Hoc Cross-Family Stronger-Tagger Audit (`Qwen2.5-14B-Instruct-4bit`) & Additive Ablation (`X1`)

| Facet Set & Tagger (Saved Top-200 Rel / Irrel Tagged) | Method | Primary `Sub >=3` | `Δ Prim vs S1` [95% CI] | `Early Breadth` | `Δ EB vs S1` [95% CI] | Unadj. Wilc. $`p`$ (EB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Honest · `Qwen2.5-14B`** (88.9% / 61.0%) | `aperture_holder` ($`\beta=0.08`$) | 74.89% | `-1.79 [-5.03, +1.44]` | 82.43% | `+4.17 [-1.49, +9.83]` | 0.132 |
| | `turn_taking_plus_gen` | 76.82% | `+0.14 [-1.61, +1.89]` | 78.92% | `+0.66 [-4.35, +5.67]` | 0.903 |
| | `xquad` (calibrated) | 77.15% | `+0.46 [-0.71, +1.63]` | 82.44% | `+4.18 [-0.63, +8.99]` | 0.097 |
| | `any_tag` (ctrl) | 74.83% | `-1.85 [-5.07, +1.37]` | 77.34% | `-0.92 [-5.03, +3.19]` | 0.256 |
| | *Additive Hölder (`w=0.30`, X1)* | 77.56% | `+0.87 [-0.73, +2.48]` | 82.28% | `+4.02 [-0.95, +9.00]` | 0.108 |
| **Published · `Qwen2.5-14B`** (saved-200 acc 69.9%, med 75.0%; 83.7% / 54.0%) | `aperture_holder` ($`\beta=0.08`$) | 75.42% | `-1.27 [-5.22, +2.68]` | 84.44% | `+6.18 [-1.23, +13.60]` | 0.056 |
| | `turn_taking_plus_gen` | 76.91% | `+0.22 [-1.32, +1.77]` | 83.73% | `+5.47 [+0.20, +10.74]` | 0.020 ($`q_{40}=0.196, q_{44}=0.173`$) |
| | `xquad` (calibrated) | 77.39% | `+0.70 [-0.34, +1.74]` | 85.23% | `+6.97 [+0.09, +13.86]` | 0.052 |
| | `any_tag` (ctrl) | 74.98% | `-1.70 [-5.27, +1.86]` | 79.42% | `+1.16 [-2.88, +5.20]` | 0.093 |
| | *Additive Hölder (`w=0.30`, X1)* | 77.67% | `+0.99 [-1.03, +3.00]` | 84.93% | `+6.67 [+0.52, +12.82]` | 0.018 ($`q_{44}=0.173`$) |

#### 5. Worked Meta-Analytic Reanalysis & UK DRI Neurodegeneration Spotlight ([`paper/item9_neuro_summary.json`](paper/item9_neuro_summary.json), [`paper/merged_revision_audit.json`](paper/merged_revision_audit.json))
* **Worked DerSimonian–Laird reanalysis (`PMC13610895` vs `PMC13739964` — illustrative only, does not estimate prevalence):**
  * **`PMC13610895` (Andreev et al., 2026, *Pathogens*):** `12/20` in-pool studies report comparative $`2\times 2`$ outcomes (`6` vonoprazan, `5/7` tegoprazan, `1` keverprazan). Published review reported pooled RR `1.42 [1.14, 1.76]` ($`I^2=82\%`$), vonoprazan `1.78 [1.55, 2.04]`, tegoprazan `1.26 [1.04, 1.54]`. Our study-level reanalysis (aggregating multi-arm trials + `0.5` Haldane–Anscombe zero-cell correction) yields full-pool RR `1.41 [1.17, 1.70]` ($`I^2=77.4\%`$; Cochrane Handbook §10.11 $`Q_{\text{between}}=6.21, p=0.045`$). At $`K=25`$, `stage1_alone` finds a non-comparative tegoprazan cohort in `20/20` seeds but `0/20` comparative tegoprazan or keverprazan studies (missing usable comparative evidence; reanalyzed pooled RR `1.60`, `1.84` at $`K=15`$), whereas honest Aperture surfaces keverprazan in `20/20` seeds (reanalyzed RR `1.45` at $`K=25`$, `1.48` at $`K=15`$).
  * **`PMC13739964` (Shiomi da Cruz et al., 2026, *World J Urol*):** `22/27` in-pool studies (`24/29` overall; published pooled RR `0.43 [0.34, 0.53]`, $`I^2=0\%`$) contribute postoperative fever counts (reanalysis full-pool RR `0.44 [0.35, 0.56]`, $`Q_{\text{between}}=1.98, p=0.372`$). At $`K=25`$, `stage1_alone` gives `0.42` despite missing prospective cohorts in `5/20` seeds.
* **All three neurodegeneration reviews among the 11 untouched 2026 reviews (Primary `Sub >=3` / Early Breadth %):**
  * **`PMC13233350` (MCI → Dementia & Alzheimer's disease, 1,110 / 17):** `Stage-1` `69.9 / 87.5` → locked `Aperture (8B)` **`74.7 / 100.0`**, `active_tfidf` `39.0 → 48.0` (`+9.0`), `active_greedy` `73.8`, blind DSSD `56.4`.
  * **`PMC13215817` (Parkinson's exercise, 945 / 20):** `Stage-1` `70.8 / 95.0` → `Aperture (8B)` `72.0 / 94.4`, post-hoc `Qwen2.5-14B` honest `Aperture` **`75.3 / 100.0`** & `Turn-Taking` **`77.8 / 97.5`**, `active_tfidf` `36.9 → 47.5` (`+10.6`), `active_greedy` `74.8`, blind DSSD `64.6`.
  * **`PMC13281054` (Parkinson's art modalities, 1,848 / 21):** `Stage-1` `70.7 / 88.8` → honest `Aperture (8B)` `62.5 / 62.1` (`-8.2` failure mode) & `Qwen-14B` `60.2 / 61.7`, `Turn-Taking` `68.8 / 83.8`, `active_greedy` **`73.7` (`+3.0`)**, blind DSSD `60.7`.

> **Licensing & Funding:** Software and scripts are MIT-licensed; benchmark metadata (`benchmarks/ccby_v1/`, `benchmarks/synth_realistic_v1/`) is `CC-BY-4.0` ([`LICENSE`](LICENSE)). Supported by the **UK Dementia Research Institute** at Cardiff University [award number to be inserted], through UK DRI Ltd, principally funded by the UK Medical Research Council. See [`CORRECTIONS_AND_POSTHOC_LOG.md`](CORRECTIONS_AND_POSTHOC_LOG.md) for empty-diff verification commands and all dated clarifications.

---

## 7. Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,synergy]"

# Run unit & benchmark-integrity tests (38 tests: rAUC identity, Holder/Renyi + tempered optimum,
# Early Breadth + truncated-prefix invariance, 3-outcome protocol decision + Turn-Taking clause,
# sparse-facet boundedness, yield throttling, calibrated xQuAD, Round-6 identity-shuffled/any-tag/correct-tags controls,
# provenance & blind facet-match coding, strict Test-split guards, 31-review ccby_v1 gates,
# 1,600-abstract synth_realistic_v1 ID/order/acronym checks, official pysubgroup 2.0 DSSD, & SoftBiasLens)
pytest

# Re-run the complete locked Dev-6 dress rehearsal (zero-label rank -> SHA-256 verification -> label join)
python experiments/run_locked_protocol.py rank --split dev_6_probed --with-blind-dssd
python experiments/run_locked_protocol.py evaluate --split dev_6_probed

# Run the 20-seed blind Evidence Aperture vs pysubgroup 2.0 comparative study (llm_clinical / soft_clinical_medcpt / soft_hybrid_medcpt / soft_tfidf_medcpt / tfidf_concepts)
python experiments/run_dssd_document_study.py \
  --benchmark-dir benchmarks/ccby_v1 \
  --records-cache data/ccby_v1_cache/pubmed_records.json \
  --scores-dir benchmarks/ccby_v1/dev_gemini35_flash_lite_multipass_scores \
  --clinical-tables-dir benchmarks/ccby_v1/dev_llama31_8b_clinical_tables \
  --prop-mode llm_clinical \
  --n-seeds 20 \
  --output-json benchmarks/ccby_v1/dev_dssd_llm_clinical_study.json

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
