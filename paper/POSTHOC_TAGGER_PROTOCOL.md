# Post-Hoc Mechanistic Extension Protocol: Non-Oracle Stronger-Tagger Audit (`Item 8`)

> **Status & Scope Disclosure:** Explicitly **POST-HOC** mechanistic follow-up written **prior to executing any new tagging calls**. It is strictly separated from the OSF-pre-registered single-shot Test-25 confirmatory evaluation (DOI `10.17605/OSF.IO/9FDWR`, Git tag `v1.3-pre-test-lock`, commit `6506502`) and **cannot alter the locked confirmatory verdict (`NO_WORTHWHILE_GAIN`)**.

## 1. Scientific Question
In Round-7 post-hoc leak controls (`paper/round7_diagnostics.json`), the optimistic `oracle-relevant-tag bound` (`81.74%`) combined `+2.40 pts [+1.33, +3.47]` of relevance leakage (`oracle_any_tag` `79.09%`) with a genuine leak-free facet gain (`+2.28 [+1.07, +3.49]` over identical-tag oracle turn-taking; `+2.65` to `+3.92` Primary residual; `+9.93` to `+10.16` Early Breadth residual). Meanwhile, local 4-bit `Llama-3.1-8B` achieved only `60.1%` exact multi-label accuracy on relevant papers.

This post-hoc experiment tests the **clean, deployable, zero-leakage version** of that hypothesis: when **all** top-200 Stage-1 records (relevant and irrelevant identically) are tagged by a stronger non-oracle model under the exact same locked prompt:
1. How much does exact multi-label tag accuracy on relevant papers increase above `Llama-3.1-8B`'s `60.1%`?
2. Under **blind honest facets** and under **published strata names** (non-oracle axis ceiling, zero relevance leakage), does zero-feedback `declared_aperture_holder` improve Primary `AvgK Sub >=3` or `Early Breadth` ($K \in \{5,10,15,20\}$) over `stage1_alone`, `declared_turn_taking_plus_gen`, calibrated `declared_xquad`, and the negative controls (`id_shuffled`, `any_tag`)?

## 2. Stronger Cross-Family Tagger Design (Mitigating Ranker–Tagger Family Correlation)
The stronger tagger receives the **exact same frozen Stage-1 top-200 PMIDs** (`test25_gemini35_flash_lite_3pass_scores/`), **exact same locked prompt** (`BATCH_DECLARED_TAG_PROMPT`, SHA-256 `24c548ac0dfa2c58...`, 1,000-char abstract snippet), and **exact same facet definitions** (`honest_declared_facets.json` and published strata names), with `temperature=0.0` and zero access to ground-truth labels:

- **Execution amendment (logged prior to generating any post-hoc tags):** Initial execution of `gemini-3.5-flash` halted on request 1 with `HTTP 402` (prepaid Gemini API credit depleted by the 100,788 Test-25 scorings; 0 records tagged). Per author decision, we run the genuinely stronger, **cross-family** open-weight model **`mlx-community/Qwen2.5-14B-Instruct-4bit`** locally on Apple Silicon (Alibaba Qwen2.5 family, 14.7B parameters — completely distinct from both the Google `gemini-3.5-flash-lite` Stage-1 ranker and the Meta `Llama-3.1-8B` original tagger, zero API cost, zero ranker–tagger family correlation confound, `temperature=0.0`, `records_per_prompt=6`, `batch_size=6`).

## 3. Fixed Evaluation Specification
- **Reviews:** All 25 held-out Test reviews (`N=25`, exact 20 seeds `42..61`).
- **Frozen Stage-1 Scores:** Identical uniform 3-pass `gemini-3.5-flash-lite` scores (`plaus_ratio = max(0.70, p_norm^(120))`).
- **Algorithms Evaluated per Tagger × Facet Set (`honest`, `published`):**
  - `declared_aperture_holder` ($\gamma=0.5, \beta=0.08$, equal target)
  - `declared_turn_taking_plus_gen`
  - `declared_xquad` ($\lambda=0.5$, `coverage_decay=0.5`)
  - `declared_aperture_id_shuffled` (5-pt score bands)
  - `declared_aperture_any_tag`
- **Inference:** Paired across-review 95% $t$-CIs ($\mathrm{df}=24$), 10,000-resample paired bootstrap 95% CIs, two-sided Wilcoxon signed-rank $p$-values, and exact top-200 tag-density diagnostics (relevant vs irrelevant tagged fraction and multi-tag rate).
- **Reporting Rule:** Report both taggers and both facet sets completely regardless of direction; explicitly label as *Post-Hoc Mechanistic Extension*.
