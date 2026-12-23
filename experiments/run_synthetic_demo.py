"""Synthetic 'Mona Lisa' rapid review benchmark: baselines, soft-bias lenses, LURE IPW, and bias audit."""

from __future__ import annotations

import argparse
from typing import Dict, List

import numpy as np
import pandas as pd

from evidence_aperture.baselines import (
    LensConfig,
    run_aperture_search,
    run_cluster_round_robin,
    run_embedding_mmr,
    run_greedy_max,
    run_hard_filter_priority,
    run_max_random,
    run_popularity_semantic_agent,
    run_random,
)
from evidence_aperture.metrics import (
    RateDistribution,
    audit_selection_bias,
    budget_to_all_subgroups,
    calibration_divergence_at_rate,
    lure_estimate,
    rauc,
    ru_theta,
    subgroup_recall_at_rate,
    worst_subgroup_recall,
)
from evidence_aperture.simulator import generate_mona_lisa_corpus


def run_benchmark(n_total: int = 2500, prevalence: float = 0.04, n_seeds: int = 5, eval_rate: float = 0.10) -> None:
    rate_dist = RateDistribution.uniform(0.20)
    rows: List[Dict[str, object]] = []
    last_greedy_audit = None
    last_aperture_audit = None

    for seed in range(n_seeds):
        corpus = generate_mona_lisa_corpus(n_total=n_total, prevalence=prevalence, seed=100 + seed)
        # Seed strictly in the dominant cluster (realistic cold-start)
        dom_pos = np.flatnonzero(corpus.subgroup_labels == "dominant_hic_rct")[:2]
        neg_seed = np.flatnonzero(corpus.y == 0)[:4]

        equity_weights = {
            name: (6.0 if "setting=LMIC" in name or "reporting=Sparse" in name else 0.5)
            for name in corpus.observed_prop_names
        }
        quality_weights = {
            name: (6.0 if "rob=Low" in name or "design=RCT" in name else 0.5)
            for name in corpus.observed_prop_names
        }

        # Practice comparator 1: Formal rapid-review hard filter (exclude sparse/CaseSeries upfront)
        hard_excl = (
            (corpus.observed_propositions["reporting"] == "Sparse")
            | (corpus.observed_propositions["design"] == "CaseSeries")
        ).to_numpy()
        # Practice comparator 2: Informal AI/Deep-Research salience proxy (favours HIC + structured + Low RoB)
        salience = (
            (corpus.observed_propositions["setting"] == "HIC").astype(float)
            + (corpus.observed_propositions["reporting"] == "Structured").astype(float)
            + 0.5 * (corpus.observed_propositions["rob"] == "Low").astype(float)
        ).to_numpy()

        runs = [
            run_random(corpus.y, seed=seed),
            run_hard_filter_priority(
                corpus.embeddings, corpus.y, hard_excl, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed
            ),
            run_popularity_semantic_agent(
                corpus.embeddings, corpus.y, salience, salience_weight=0.45, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed
            ),
            run_greedy_max(corpus.embeddings, corpus.y, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed),
            run_max_random(corpus.embeddings, corpus.y, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed),
            run_cluster_round_robin(corpus.embeddings, corpus.y, n_clusters=8, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed),
            run_embedding_mmr(corpus.embeddings, corpus.y, mmr_lambda=0.65, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed),
            run_aperture_search(
                corpus.embeddings,
                corpus.y,
                corpus.observed_prop_matrix,
                proposition_names=corpus.observed_prop_names,
                lens=LensConfig(name="coverage_balanced", mode="coverage", gamma=0.30, exploration_floor=0.05),
                seed_pos=dom_pos,
                seed_neg=neg_seed,
                batch_size=10,
                seed=seed,
            ),
            run_aperture_search(
                corpus.embeddings,
                corpus.y,
                corpus.observed_prop_matrix,
                proposition_names=corpus.observed_prop_names,
                lens=LensConfig(name="calibrated", mode="calibrated", lambda_cal=1.5, exploration_floor=0.05),
                seed_pos=dom_pos,
                seed_neg=neg_seed,
                batch_size=10,
                seed=seed,
            ),
            run_aperture_search(
                corpus.embeddings,
                corpus.y,
                corpus.observed_prop_matrix,
                proposition_names=corpus.observed_prop_names,
                lens=LensConfig(name="lens_equity_lmic", mode="coverage", gamma=0.30, subgroup_weights=equity_weights, exploration_floor=0.05),
                seed_pos=dom_pos,
                seed_neg=neg_seed,
                batch_size=10,
                seed=seed,
            ),
            run_aperture_search(
                corpus.embeddings,
                corpus.y,
                corpus.observed_prop_matrix,
                proposition_names=corpus.observed_prop_names,
                lens=LensConfig(name="lens_quality_rob", mode="coverage", gamma=0.30, subgroup_weights=quality_weights, exploration_floor=0.05),
                seed_pos=dom_pos,
                seed_neg=neg_seed,
                batch_size=10,
                seed=seed,
            ),
        ]

        k_eval = max(1, int(np.floor(eval_rate * n_total)))
        for res in runs:
            order = res.order
            sub_rec = subgroup_recall_at_rate(
                corpus.y, order, corpus.subgroup_matrix, rate=eval_rate, subgroup_names=corpus.subgroup_names
            )
            kl_eval, tv_eval = calibration_divergence_at_rate(
                corpus.y, order, corpus.subgroup_matrix, rate=eval_rate
            )

            # Evaluate pooled effect bias at eval_rate (naive vs. LURE IPW when positivity holds)
            prefix = order[:k_eval]
            effects_prefix = np.nan_to_num(corpus.effect_sizes[prefix], nan=0.0)
            est = lure_estimate(effects_prefix, corpus.y[prefix], res.step_probs[:k_eval], n_total=n_total)
            naive_err = abs(est.naive_relevant_mean - corpus.true_pooled_effect)
            lure_err = abs(est.lure_relevant_mean - corpus.true_pooled_effect) if res.has_valid_ipw else float("nan")

            # Blind-spot check: recall on held-out conflicting/harmful studies (NEVER shown to search!)
            conflicting_mask = (corpus.held_out_facets["outcome_polarity"] == "null_or_harm").to_numpy()
            conflicting_recall = float(conflicting_mask[prefix].sum() / max(1, conflicting_mask.sum()))

            rows.append(
                {
                    "strategy": res.strategy_name,
                    "rAUC@0.20": rauc(corpus.y, order, rate_dist),
                    "rU_cov@0.20": ru_theta(
                        corpus.y, order, corpus.subgroup_matrix, rate_dist=rate_dist, mode="coverage", gamma=0.35
                    ),
                    "rU_cal@0.20": ru_theta(
                        corpus.y, order, corpus.subgroup_matrix, rate_dist=rate_dist, mode="calibrated", lambda_cal=1.0
                    ),
                    f"worst_sub@{eval_rate:.0%}": worst_subgroup_recall(corpus.y, order, corpus.subgroup_matrix, rate=eval_rate),
                    f"conflicting_rec@{eval_rate:.0%}": conflicting_recall,
                    "budget_all_sub": budget_to_all_subgroups(corpus.y, order, corpus.subgroup_matrix),
                    f"cal_TV@{eval_rate:.0%}": tv_eval,
                    f"naive_eff_err@{eval_rate:.0%}": naive_err,
                    f"lure_eff_err@{eval_rate:.0%}": lure_err,
                    f"elusive_rec@{eval_rate:.0%}": sub_rec["elusive_poorly_reported"],
                }
            )

            if seed == 0 and res.strategy_name == "greedy_max":
                screened_mask = np.zeros(n_total, dtype=bool)
                screened_mask[prefix] = True
                last_greedy_audit = audit_selection_bias(screened_mask, corpus.observed_propositions, top_k=6)
            if seed == 0 and res.strategy_name == "aperture:coverage_balanced":
                screened_mask = np.zeros(n_total, dtype=bool)
                screened_mask[prefix] = True
                last_aperture_audit = audit_selection_bias(screened_mask, corpus.observed_propositions, top_k=6)

    df = pd.DataFrame(rows)
    summary = df.groupby("strategy", sort=False).mean(numeric_only=True)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)
    print(f"\n=== Synthetic 'Mona Lisa' Rapid Review Benchmark (N={n_total}, prev={prevalence:.0%}, {n_seeds} seeds) ===")
    print(summary.round(4).to_string())

    if last_greedy_audit is not None:
        print(f"\n=== Post-Hoc Selection-Bias Audit @ {eval_rate:.0%} Budget: greedy_max (seed 0) ===")
        print(last_greedy_audit[["subgroup", "pool_share", "screened_share", "lift", "wracc", "direction"]].round(3).to_string(index=False))

    if last_aperture_audit is not None:
        print(f"\n=== Post-Hoc Selection-Bias Audit @ {eval_rate:.0%} Budget: aperture:coverage_balanced (seed 0) ===")
        print(last_aperture_audit[["subgroup", "pool_share", "screened_share", "lift", "wracc", "direction"]].round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the synthetic Mona Lisa rapid review benchmark.")
    parser.add_argument("--n-total", type=int, default=2500)
    parser.add_argument("--prevalence", type=float, default=0.04)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--eval-rate", type=float, default=0.10)
    args = parser.parse_args()
    run_benchmark(
        n_total=args.n_total,
        prevalence=args.prevalence,
        n_seeds=args.n_seeds,
        eval_rate=args.eval_rate,
    )


if __name__ == "__main__":
    main()
