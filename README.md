# Evidence Aperture

### **[Interactive Companion & Visual Explainer → samwalrus.github.io/evidence-aperture](https://samwalrus.github.io/evidence-aperture/)**

> **Status: Active Research Prototype (Pre-Go/No-Go Benchmark).** This repository formalizes rate-weighted target-distribution utility ($\text{rU}_{q^*, \gamma}$), implements clean practice & IR baselines, and provides relevance-conditioned selection-bias auditing. See [Section 6 (Current Status & Go/No-Go Gate)](#6-evaluation-current-findings--gono-go-gate) for honest results so far and the real-data Cochrane/TAR benchmark required before scaling the tool.

**Budgeted, representative evidence selection under explicit target lenses.**

*An aperture controls how much gets through a lens. When you have a fixed budget of time, money, or attention to review evidence, you want that fixed budget to reflect the underlying distribution (or declared target breadth) of the evidence—not just the subset that happens to be easiest to score highly.*

---

## 1. The Core Problem (Cross-Domain Framing)

If you run an image search for *"Mona Lisa"*, you don't want 9 near-identical copies of the painting in the Louvre—you want your finite screen space to represent the breadth of what exists: the original, pop art, cartoon, Banksy stencil, Van Gogh, cubist, woodblock, origami.

| Greedy Top-*k* (Pure `rAUC` Monoculture) | Evidence Aperture (Representative / Diverse Coverage) |
| :---: | :---: |
| ![Redundant Mona Lisa search results](docs/assets/mona_lisa_redundant.jpg) | ![Diverse Mona Lisa search results](docs/assets/mona_lisa_diverse.jpg) |
| *9/9 relevant hits, 1/9 perspectives — tunnel vision* | *9/9 relevant hits, 9/9 distinct styles — full breadth* |

The exact same budgeted-decision structure recurs across domains:
* **Medicine & public health:** rapid reviews under tight deadlines (e.g., 1–2 week pandemic policy decisions; Tricco et al., 2020; Glasziou et al., 2020) where a pooled average alone can hide a missed patient population, adverse-event signal, or subgroup effect reversal.
* **E-commerce & streaming:** Amazon shopping slates (Teo et al., 2016; Ding et al., 2019), Netflix homepage calibration (Gomez-Uribe & Hunt, 2015; Steck, 2018), YouTube DPPs (Wilhelm et al., 2018), and comprehensive product review selection (Tsaparas et al., 2011).
* **Legal e-discovery & investigative journalism:** proportionality budgets / Early Case Assessment (Grossman & Cormack, 2013, 2015) and deadline-driven leak sensemaking (*Overview*; Brehmer et al., 2014).

*(Conceptually cross-domain; our empirical benchmarks focus on medical systematic/rapid reviews first.)*

### What the evidence actually says about harm (important nuance)
Meta-epidemiological simulations show that **pooled averages alone are not where the strongest harm lives**:
* **Norman et al. (2019)** (48 Cochrane diagnostic reviews) found ~1.3% average estimation error at ~70% recall under priority screening (within the ~2% replication tolerance).
* **Marshall et al. (2019)** (2,512 Cochrane reviews) found that rapid shortcuts frequently change effect estimates substantially, but showed **no systematic directional bias** in the pooled average.
* **Cormack & Grossman (2015)** showed that continuous active learning rarely misses facets of relevance *at high recall*.

Where budgeted screening *does* bite is **at genuinely tight rapid-review cutoffs (e.g., 5–10%)**—specifically, **what an average hides**: missing a pre-specified population, a sparse/poorly reported clinical stratum (Spiero et al., 2025), a harm signal, or a subgroup where the treatment effect reverses.

---

## 2. Current Practice: Formal Tools vs. Prompting Frontier Models

Rapid reviews in 2025–2026 operate across two distinct practices, and any new method must benchmark directly against *both*:

1. **Formal protocol-driven practice (Cochrane, NICE, HTA, & RAISE governance):**
   * **Tools:** Covidence, Rayyan, ASReview, EPPI-Reviewer, DistillerSR, Laser AI, Nested Knowledge.
   * **Workflow:** Lock a reproducible search denominator (PRISMA), apply operational shortcuts under deadlines (**hard cutoffs** on date, language, abstract completeness, or study design; single-reviewer screening), and run priority screening (`max`, `max_random`) with human verification under **RAISE** (*Responsible AI in Evidence Synthesis*).
   * **Limitations:** Hard cutoffs create 0%-override blind spots; standard priority screening optimizes pointwise recall rather than subgroup representation.
2. **Informal frontier-model & AI-search practice ("Just prompt Claude / Gemini / Deep Research"):**
   * **Tools:** Claude, Gemini Deep Research, ChatGPT Deep Research, Elicit, Undermind.
   * **Strengths:** Fast semantic orientation and strong structured extraction from text (~88–90% with human verification).
   * **Limitations:** Non-reproducible shifting retrieval paths, no locked denominator, hidden citation/visibility bias, and still weak clean-room synthesis (**SciConBench**, Jung et al., 2026: best deep research agent reached factual F1 = 0.337 under clean-room conditions; **CESS**, Xiao et al., 2026: adaptive search skews conclusions over a fixed pool).

**Positioning:** Don't compete with frontier LLMs at reading abstracts. Use LLMs (or lightweight classifiers) to **extract practitioner-declared facets** and score relevance on a **locked, reproducible pool**—while `evidence-aperture` governs **rate-constrained target allocation, random-sample residual estimation, and statistically calibrated bias auditing**.

---

## 3. Formalizing the Metric: Unified Rate-Weighted Utility ($\text{rU}_{q^*, \gamma}$)

Let $\mathcal{D}$ be a finite candidate pool of $N$ records with unknown binary relevance $y_d \in \{0, 1\}$ and relevant set $\mathcal{R}$ of size $N_+ = |\mathcal{R}|$. A screening strategy produces an ordering $\pi$ with prefix $S_r(\pi)$ at budget rate $r \in (0, 1]$, evaluated under a budget distribution $p(r)$ (following [Millard, Flach, & Higgins, 2014](https://link.springer.com/chapter/10.1007/978-3-662-44851-9_25)).

Let $G = \{g_1, \dots, g_m\}$ be evidence subgroups (disjoint or overlapping, with relevant totals $n_g = \sum_{d \in \mathcal{R}} m_g(d)$ and prefix hit counts $x_g(S_r) = \sum_{d \in S_r \cap \mathcal{R}} m_g(d)$), and let $q^* \in \Delta^{m-1}$ be a **declared target distribution** over subgroups.

We unify proportional calibration (Dang & Croft, 2012; Steck, 2018) and concave submodular coverage into a **single target-parameterized family**:

$$U_{q^*, \gamma}(S_r) \;=\; \frac{\sum_{g \in G^+} (q_g^*)^{1 - \gamma}\, x_g(S_r)^\gamma}{\sum_{g \in G^+} (q_g^*)^{1 - \gamma}\, n_g^\gamma}, \qquad \text{rU}_{q^*, \gamma}(\pi) \;=\; \int_0^1 U_{q^*, \gamma}\!\left(S_r(\pi)\right)\, p(r)\, dr$$

### Exact mathematical properties
1. **No small-group size inversion — exact target optimum for every $\gamma \in (0, 1)$:** Maximizing $\sum_g (q_g^*)^{1-\gamma} x_g^\gamma$ subject to $\sum_g x_g = K$ gives the unique interior optimum $x_g = K \cdot q_g^*$ (capped at $n_g$).
   * **`target="proportional"` ($q_g^* = n_g / N_+$):** optimum reflects the **true underlying distribution** of relevant evidence—never inverting subgroup sizes.
   * **`target="equal"` ($q_g^* = 1/m$):** optimum allocates **equal counts** per subgroup (Mona Lisa breadth).
   * **`target=q*_theta`:** explicit practitioner lens (e.g., upweighting safety or underrepresented strata).
2. **Exact Rényi / Bhattacharyya decomposition (for proportional $q_g^* = n_g / N_+$):**
   $$U_{\text{prop}, \gamma}(S_r) \;=\; \underbrace{\left(\frac{K}{N_+}\right)^\gamma}_{\text{recall}} \cdot \underbrace{\sum_{g \in G^+} (q_g^*)^{1-\gamma} \left(\frac{x_g}{K}\right)^\gamma}_{\text{Rényi fidelity} = \exp(-(1-\gamma) D_\gamma(\hat{q}\,\|\,q^*))}$$
   At $\gamma = 0.5$, the fidelity factor is the exact **Bhattacharyya coefficient** $\sum_g \sqrt{q_g^* \hat{q}_g}$ (squared Hellinger fidelity).
3. **Exact nesting of `rAUC` at $\gamma = 1$:** When $\gamma = 1$ over disjoint subgroups, $(q_g^*)^0 = 1$, so $U_{q^*, 1}(S_r) \equiv \text{TPR}(S_r)$ and $\text{rU}_{q^*, 1} \equiv \text{rAUC}$ identically for *any* target $q^*$.
4. **Monotone submodular in counts $x_g$** for all $\gamma \in (0, 1]$ (note: the classic $(1 - 1/e)$ greedy guarantee holds under known relevance, not when relevance is estimated online).

---

## 4. Lean Design: Search, Residual Estimation, & Conditioned Bias Auditing

Following an adversarial pre-Phase 3 peer review, we stripped out unnecessary complexity (dropping sequential LURE pooled-effect debiasing—which both our simulations and **Xiao et al., 2026 CESS** show loses to the plain mean at sparse exploration budgets—and keeping heavy relational SD machinery out of this repo unless a real benchmark proves it is needed):

1. **Expected-Gain Target Acquisition (`run_aperture_search`):**
   * Prior-calibrated relevance estimate $\hat{p}_t(y_d = 1 \mid \mathcal{H}_t)$ multiplied by the smooth marginal gain of $U_{q^*, \gamma}$ over declared/extracted facets (`proportional`, `equal`, or custom lens $q_\theta^*$).
   * Benchmarked directly against strong IR and practice baselines: `greedy_max` (ASReview `max`), `max_random`, `hard_filter_max`, `llm_popularity_proxy`, `cluster_rr`, `embedding_mmr` (Carbonell & Goldstein, 1998), `xquad` (Santos et al., 2010), and `per_facet_greedy` (independent greedy runs per stratum interleaved round-robin).
2. **Separate Random Audit Sample for Missed Evidence (`estimate_missed_relevant`):**
   * Instead of high-variance sequential IPW over an exploration floor, draw an independent random sample from the unscreened pool to compute exact Clopper-Pearson confidence intervals for missed relevant records and recall (following Lewis, Yang, & Frieder, CIKM 2021).
3. **Relevance-Conditioned, FDR-Controlled Selection-Bias Auditor (`audit_selection_bias` & `audit_external_shortlist`):**
   * Conditioning strictly on relevant records (`y == 1`) tests whether $P(\text{screened} \mid g, y = 1)$ differs significantly from $P(\text{screened} \mid y = 1)$ via two-sided Fisher exact tests with Benjamini-Hochberg FDR control ($q \le 0.05$).
   * Verified to produce **zero false bias flags on an oracle screener** (even when hundreds of irrelevant short abstracts are excluded) and calibrated false-positive rates on purely random screening—and works directly on external citation shortlists from Claude, Gemini Deep Research, or Elicit.

---

## 5. Origins & Related Work

* **Rate-constrained rapid reviews, risk-of-bias ML, & selection bias:**
  * Millard, L. A. C., Flach, P. A., & Higgins, J. P. T. (2014). *Rate-Constrained Ranking and the Rate-Weighted AUC*. ECML PKDD. [Springer](https://link.springer.com/chapter/10.1007/978-3-662-44851-9_25)
  * Millard, L. A. C., Flach, P. A., & Higgins, J. P. T. (2016). *Machine learning to assist risk-of-bias assessments in systematic reviews*. *Int. J. Epidemiol.*, 45(1), 266–277. [IJE](https://academic.oup.com/ije/article/45/1/266/2363602)
  * Millard, L. A. C. Doctoral thesis, University of Bristol. [EThOS 690900](https://ethos.bl.uk/concern/thesis_or_dissertations/690900)
  * Millard, L. A. C., et al. (2023). *Exploring the impact of selection bias in observational studies of COVID-19*. *Int. J. Epidemiol.*, 52(1), 44–57. [IJE](https://academic.oup.com/ije/article/52/1/44/6874795)
* **Subgroup discovery & companion projects (conceptual inspiration):**
  * van Leeuwen, M., & Knobbe, A. (2012). *Diverse subgroup set discovery*. *Data Mining and Knowledge Discovery*, 25, 208–242. [Springer](https://link.springer.com/article/10.1007/s10618-012-0273-y)
  * [`UKDRI/ga_gpu_dssd`](https://github.com/UKDRI/ga_gpu_dssd), [`samwalrus/transformer_propositionalization`](https://github.com/samwalrus/transformer_propositionalization), [`samwalrus/soft-bias-sd`](https://github.com/samwalrus/soft-bias-sd), [`samwalrus/gocam-sd`](https://github.com/samwalrus/gocam-sd).

---

## 6. Evaluation, Current Findings, & Go/No-Go Gate

### Honest results so far (after fixing simulator leakage and audit conditioning)
* **Non-leaky synthetic "Mona Lisa" suite (`N=2000`, 4% prevalence, 10 seeds):**
  * `hard_filter_max` (`0.02` elusive recall, `41.8%` budget to all subgroups) and `llm_popularity_proxy` (`0.04` elusive recall, `0.067` conflicting recall, `30.5%` budget) still show severe blind spots even without deterministic tag leakage.
  * `greedy_max` (`rAUC=0.573`, `rU_prop=0.699`, `recall@10%=65.0%`) and `xquad` (`rAUC=0.566`, `rU_prop=0.697`, `rU_eq=0.633`, `recall@10%=64.5%`) are strong baselines; the relevance-conditioned FDR audit still flags genuine over-sampling in `greedy_max` (`setting=HIC AND reporting=Structured`, `q=0.026`) while flagging zero significant bias in `aperture:equal_breadth`.
  * Current v0 `aperture` discovers elusive subgroups earlier (`budget_all_sub = 3.95%` vs `6.02%` for `greedy_max`; `elusive_rec = 0.48` vs `0.34`) and reduces calibration TV (`0.170` vs `0.207`), **but trades away overall recall (`57.5%` vs `65.0%`)**, trailing `greedy_max` and `xquad` on `rU_prop`.
* **Real single SYNERGY+ reviews (`Appenzeller-Herzog_2019`, `Bos_2018`, `Walker_2018`, 3 seeds):**
  * Once conditioned properly on `y == 1` with FDR control, none of these three small/homogeneous reviews exhibits statistically significant recall bias in `greedy_max` (earlier unconditioned short-abstract flags in `Appenzeller-Herzog_2019` were an artifact of all 183 short abstracts being irrelevant).
  * `greedy_max` already reaches `95–100%` recall @ 10% on `Bos_2018` and `Walker_2018`, and `per_facet_greedy` (separate seed per stratum) beats every single-seed method on `Appenzeller-Herzog_2019`.

### Next step: The Go/No-Go Real-World Benchmark (before any further engine build)
Merging unrelated SYNERGY reviews into artificial umbrellas is **not** a valid rapid review test, and small homogeneous reviews don't bind the budget. The decisive benchmark is:
* **Dataset:** Real Cochrane systematic reviews with both **candidate screening pools** (e.g., CLEF eHealth TAR linked to Cochrane review data) and **Cochrane's own pre-specified clinical subgroups & extracted effects**.
* **Primary outcome:** Recall of Cochrane's hidden pre-specified subgroups at 5% and 10% budget (plus change in pooled effect, heterogeneity, and subgroup effect direction).
* **Mandatory baselines:** `greedy_max`, multi-seed greedy, per-PICO-facet queries (`per_facet_greedy`), `xquad`, `embedding_mmr`, `llm_popularity_proxy`, and **LLM zero-shot screening**.
* **Pre-specified Go rule:** Beat the best simple baseline on hidden pre-specified subgroup recall (95% CI across reviews excluding zero) while losing $\le 5$ percentage points of overall recall. Otherwise, publish the honest audit and negative result.

---

## 7. Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,synergy]"

# Run unit tests (rAUC identity, Holder/Renyi decomposition, no size inversion, conditioned audit, anti-leakage)
pytest

# Run the non-leaky synthetic benchmark (10-15 seeds, all 12 strategies)
python experiments/run_synthetic_demo.py --n-total 2000 --n-seeds 10

# Run the relevance-conditioned SYNERGY+ single-review audit
python experiments/run_synergy_audit.py --datasets Appenzeller-Herzog_2019 Bos_2018 Walker_2018 --n-seeds 3
```

---

## 8. Selected References

### Rapid Reviews, TAR, & AI Evidence Synthesis Auditing
* Attenberg, J., & Provost, F. (2010). *Why label when you can search? Alternatives to active learning for applying human resources to build classification models under extreme class imbalance*. *ACM KDD*. [DOI](https://doi.org/10.1145/1835804.1835859)
* Cormack, G. V., & Grossman, M. R. (2015). *Autonomy and Reliability of Continuous Active Learning for Technology-Assisted Review*. *ACM SIGIR* / arXiv. [DOI](https://doi.org/10.1145/2766462.2767771)
* Dasgupta, S., & Hsu, D. (2008). *Hierarchical sampling for active learning*. *ICML*. [DOI](https://doi.org/10.1145/1390156.1390183)
* Garritty, C., et al. (2021, *J. Clin. Epidemiol.*; 2024, *BMJ*). Cochrane Rapid Reviews Methods Group guidance.
* Glasziou, P., Sanders, S., & Hoffmann, T. (2020). *Waste in covid-19 research*. *BMJ*.
* Jung, H., et al. (2026). *Can AI Agents Synthesize Scientific Conclusions? (SciConBench)*. [arXiv:2606.11337](https://arxiv.org/abs/2606.11337)
* Kossen, J., et al. (2021). *Active Testing: Sample-Efficient Model Evaluation*. *ICML*. [arXiv:2103.05331](https://arxiv.org/abs/2103.05331)
* Lewis, D. D., Yang, E., & Frieder, O. (2021). *Certifying One-Phase Technology-Assisted Reviews*. *ACM CIKM*. [DOI](https://doi.org/10.1145/3459637.3482415)
* Marchant, N. G., & Rubinstein, B. I. P. (2017). *In Search of an Entity Resolution OASIS: Optimal Asymptotic Sequential Importance Sampling*. *VLDB*. [DOI](https://doi.org/10.14778/3137628.3137642)
* Marshall, I. J., Marshall, R., Wallace, B. C., Brassey, J., & Thomas, J. (2019). *Rapid reviews may produce different results to systematic reviews: a meta-epidemiological study*. *J. Clin. Epidemiol.*, 109, 30–41. [DOI](https://doi.org/10.1016/j.jclinepi.2018.12.015)
* Millard, L. A. C., Flach, P. A., & Higgins, J. P. T. (2014). *Rate-Constrained Ranking and the Rate-Weighted AUC*. ECML PKDD.
* Millard, L. A. C., Flach, P. A., & Higgins, J. P. T. (2016). *Machine learning to assist risk-of-bias assessments in systematic reviews*. *Int. J. Epidemiol.*, 45(1), 266–277.
* Millard, L. A. C., et al. (2023). *Exploring the impact of selection bias in observational studies of COVID-19*. *Int. J. Epidemiol.*, 52(1), 44–57.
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
* van Leeuwen, M., & Knobbe, A. (2012). *Diverse subgroup set discovery*. *Data Mining and Knowledge Discovery*, 25, 208–242.
* Wilhelm, M., et al. (2018). *Practical Diversified Recommendations on YouTube with Determinantal Point Processes*. *ACM CIKM*.
* Zhai, C., Cohen, W. W., & Lafferty, J. (2003). *Beyond Independent Relevance: Methods and Evaluation Metrics for Subtopic Retrieval*. *ACM SIGIR*. [DOI](https://doi.org/10.1145/860435.860440)
