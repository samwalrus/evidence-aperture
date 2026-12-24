"""Non-leaky synthetic 'Mona Lisa' rapid review simulation: unified rU_{q*, gamma} and strong baselines."""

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
    run_per_facet_greedy,
    run_popularity_semantic_agent,
    run_random,
    run_xquad,
)
from evidence_aperture.metrics import (
    RateDistribution,
    audit_selection_bias,
    budget_to_all_subgroups,
    calibration_divergence_at_rate,
    estimate_missed_relevant,
    rauc,
    ru_theta,
    subgroup_recall_at_rate,
    worst_subgroup_recall,
)
from evidence_aperture.simulator import generate_mona_lisa_corpus


def run_benchmark(n_total: int = 2000, prevalence: float = 0.04, n_seeds: int = 15, eval_rate: float = 0.10) -> None:
    rate_dist = RateDistribution.uniform(0.20)
    rows: List[Dict[str, object]] = []
    dead_rows: List[Dict[str, object]] = []
    last_greedy_audit = None
    last_aperture_audit = None
    last_audit_sample = None

    for seed in range(n_seeds):
        corpus = generate_mona_lisa_corpus(n_total=n_total, prevalence=prevalence, seed=100 + seed)
        dom_pos = np.flatnonzero(corpus.subgroup_labels == "dominant_hic_rct")[:2]
        neg_seed = np.flatnonzero(corpus.y == 0)[:4]

        # Formal rapid-review hard cutoff: exclude CaseSeries & Sparse abstracts upfront (note: non-leaky!)
        hard_excl = (
            (corpus.observed_propositions["reporting"] == "Sparse")
            | (corpus.observed_propositions["design"] == "CaseSeries")
        ).to_numpy()
        allowed_neg = np.flatnonzero((corpus.y == 0) & (~hard_excl))[:4]

        # Informal AI/Deep-Research salience proxy: HIC + Structured + Low RoB visibility
        salience = (
            (corpus.observed_propositions["setting"] == "HIC").astype(float)
            + (corpus.observed_propositions["reporting"] == "Structured").astype(float)
            + 0.5 * (corpus.observed_propositions["rob"] == "Low").astype(float)
        ).to_numpy()

        equity_target = {
            name: (6.0 if "setting=LMIC" in name else 1.0)
            for name in corpus.observed_prop_names
        }

        runs = [
            run_random(corpus.y, seed=seed),
            run_hard_filter_priority(
                corpus.embeddings, corpus.y, hard_excl, seed_pos=dom_pos, seed_neg=allowed_neg, batch_size=10, seed=seed
            ),
            run_popularity_semantic_agent(
                corpus.embeddings, corpus.y, salience, salience_weight=0.45, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed
            ),
            run_greedy_max(corpus.embeddings, corpus.y, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed),
            run_max_random(corpus.embeddings, corpus.y, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed),
            run_cluster_round_robin(corpus.embeddings, corpus.y, n_clusters=8, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed),
            run_embedding_mmr(corpus.embeddings, corpus.y, mmr_lambda=0.65, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed),
            run_xquad(corpus.embeddings, corpus.y, corpus.observed_prop_matrix, xquad_lambda=0.5, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed),
            run_per_facet_greedy(corpus.embeddings, corpus.y, corpus.observed_propositions["setting"].to_numpy(), batch_size=10, seed=seed),
            run_aperture_search(
                corpus.embeddings,
                corpus.y,
                corpus.observed_prop_matrix,
                proposition_names=corpus.observed_prop_names,
                lens=LensConfig(name="proportional(a=1.0)", target="proportional", gamma=0.50, diversity_weight=0.70),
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
                lens=LensConfig(name="tempered_diverse(a=0.5)", target="tempered", target_alpha=0.50, gamma=0.45, diversity_weight=0.80),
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
                lens=LensConfig(name="equal_breadth(a=0.0)", target="equal", gamma=0.40, diversity_weight=0.85),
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
                lens=LensConfig(name="lens_equity_lmic", target=equity_target, gamma=0.40, diversity_weight=0.85),
                seed_pos=dom_pos,
                seed_neg=neg_seed,
                batch_size=10,
                seed=seed,
            ),
        ]

        k_eval = max(1, int(np.floor(eval_rate * n_total)))
        for res in runs:
            order = res.order
            prefix = order[:k_eval]
            sub_rec = subgroup_recall_at_rate(
                corpus.y, order, corpus.subgroup_matrix, rate=eval_rate, subgroup_names=corpus.subgroup_names
            )
            _, tv_eval = calibration_divergence_at_rate(
                corpus.y, order, corpus.subgroup_matrix, rate=eval_rate
            )

            conflicting_mask = (corpus.held_out_facets["outcome_polarity"] == "null_or_harm").to_numpy()
            conflicting_recall = float(conflicting_mask[prefix].sum() / max(1, conflicting_mask.sum()))
            overall_recall = float(corpus.y[prefix].sum() / corpus.y.sum())

            rows.append(
                {
                    "strategy": res.strategy_name,
                    "rAUC@0.20": rauc(corpus.y, order, rate_dist),
                    "rU_prop@0.20": ru_theta(
                        corpus.y, order, corpus.subgroup_matrix, rate_dist=rate_dist, gamma=0.50, target="proportional"
                    ),
                    "rU_temp@0.20": ru_theta(
                        corpus.y, order, corpus.subgroup_matrix, rate_dist=rate_dist, gamma=0.50, target="tempered", target_alpha=0.50
                    ),
                    "rU_eq@0.20": ru_theta(
                        corpus.y, order, corpus.subgroup_matrix, rate_dist=rate_dist, gamma=0.50, target="equal"
                    ),
                    f"recall@{eval_rate:.0%}": overall_recall,
                    f"worst_sub@{eval_rate:.0%}": worst_subgroup_recall(corpus.y, order, corpus.subgroup_matrix, rate=eval_rate),
                    f"conflict_rec@{eval_rate:.0%}": conflicting_recall,
                    f"elusive_rec@{eval_rate:.0%}": sub_rec["elusive_poorly_reported"],
                    "budget_all_sub": budget_to_all_subgroups(corpus.y, order, corpus.subgroup_matrix),
                    f"cal_TV@{eval_rate:.0%}": tv_eval,
                }
            )

            if seed == 0 and res.strategy_name == "greedy_max":
                screened_mask = np.zeros(n_total, dtype=bool)
                screened_mask[prefix] = True
                last_greedy_audit = audit_selection_bias(
                    screened_mask, corpus.observed_propositions, y=corpus.y, min_support=5, alpha=0.05, top_k=6
                )
                unscreened_idx = order[k_eval:]
                rng_aud = np.random.default_rng(999)
                audit_idx = rng_aud.choice(unscreened_idx, size=min(100, unscreened_idx.size), replace=False)
                last_audit_sample = (
                    int(corpus.y[unscreened_idx].sum()),
                    estimate_missed_relevant(
                        n_screened_relevant=int(corpus.y[prefix].sum()),
                        n_unscreened=int(unscreened_idx.size),
                        audit_sample_labels=corpus.y[audit_idx],
                    ),
                )
            if seed == 0 and res.strategy_name == "aperture:equal_breadth(a=0.0)":
                screened_mask = np.zeros(n_total, dtype=bool)
                screened_mask[prefix] = True
                last_aperture_audit = audit_selection_bias(
                    screened_mask, corpus.observed_propositions, y=corpus.y, min_support=5, alpha=0.05, top_k=6
                )

        # Dead-facet stress test: inject 2 irrelevant distractor facets (10% of corpus each, 0% relevant)
        rng_d = np.random.default_rng(500 + seed)
        neg_idx = np.flatnonzero(corpus.y == 0)
        dead_sz = min(neg_idx.size, max(10, int(0.10 * n_total)))
        dead1 = np.zeros(n_total, dtype=float)
        dead2 = np.zeros(n_total, dtype=float)
        dead1[rng_d.choice(neg_idx, size=dead_sz, replace=False)] = 1.0
        dead2[rng_d.choice(neg_idx, size=dead_sz, replace=False)] = 1.0
        M_dead = np.column_stack([corpus.observed_prop_matrix, dead1, dead2])
        names_dead = list(corpus.observed_prop_names) + ["dead_facet=A", "dead_facet=B"]

        dead_runs = [
            run_xquad(corpus.embeddings, corpus.y, M_dead, xquad_lambda=0.5, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed, strategy_name="xquad (+2 dead)"),
            run_aperture_search(
                corpus.embeddings,
                corpus.y,
                M_dead,
                proposition_names=names_dead,
                lens=LensConfig(name="equal_no_throttle (+2 dead)", target="equal", gamma=0.40, diversity_weight=1.0, yield_floor=1.0, smoothing_c0=0.5),
                seed_pos=dom_pos,
                seed_neg=neg_seed,
                batch_size=10,
                seed=seed,
            ),
            run_aperture_search(
                corpus.embeddings,
                corpus.y,
                M_dead,
                proposition_names=names_dead,
                lens=LensConfig(name="equal_v2_yield (+2 dead)", target="equal", gamma=0.40, diversity_weight=0.85),
                seed_pos=dom_pos,
                seed_neg=neg_seed,
                batch_size=10,
                seed=seed,
            ),
            run_aperture_search(
                corpus.embeddings,
                corpus.y,
                M_dead,
                proposition_names=names_dead,
                lens=LensConfig(name="tempered_v2_yield (+2 dead)", target="tempered", target_alpha=0.50, gamma=0.45, diversity_weight=0.80),
                seed_pos=dom_pos,
                seed_neg=neg_seed,
                batch_size=10,
                seed=seed,
            ),
        ]
        for res in dead_runs:
            o = res.order
            dead_rows.append(
                {
                    "strategy": res.strategy_name,
                    "rAUC@0.20": rauc(corpus.y, o, rate_dist),
                    "rU_temp@0.20": ru_theta(corpus.y, o, corpus.subgroup_matrix, rate_dist=rate_dist, gamma=0.50, target="tempered", target_alpha=0.50),
                    "rU_eq@0.20": ru_theta(corpus.y, o, corpus.subgroup_matrix, rate_dist=rate_dist, gamma=0.50, target="equal"),
                    f"recall@{eval_rate:.0%}": float(corpus.y[o[:k_eval]].sum() / corpus.y.sum()),
                    f"worst_sub@{eval_rate:.0%}": worst_subgroup_recall(corpus.y, o, corpus.subgroup_matrix, rate=eval_rate),
                }
            )

    df = pd.DataFrame(rows)
    summary = df.groupby("strategy", sort=False).mean(numeric_only=True)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 200)
    print(f"\n=== Non-Leaky Synthetic 'Mona Lisa' Benchmark (N={n_total}, prev={prevalence:.0%}, {n_seeds} seeds) ===")
    print(summary.round(4).to_string())

    df_dead = pd.DataFrame(dead_rows).groupby("strategy", sort=False).mean(numeric_only=True)
    print(f"\n=== Dead-Facet Stress Test (+2 Distractor Facets with 0% Relevant Records, {n_seeds} seeds) ===")
    print(df_dead.round(4).to_string())

    print(f"\n=== Relevance-Conditioned Selection-Bias Audit (y==1, FDR<=0.05) @ {eval_rate:.0%}: greedy_max (seed 0) ===")
    if last_greedy_audit is not None and not last_greedy_audit.empty:
        print(
            last_greedy_audit[["subgroup", "support", "selection_rate", "lift", "q_value", "direction"]]
            .round(3)
            .to_string(index=False)
        )
    else:
        print("(No statistically significant subgroup recall bias at FDR <= 0.05.)")

    print(f"\n=== Relevance-Conditioned Selection-Bias Audit (y==1, FDR<=0.05) @ {eval_rate:.0%}: aperture:equal_breadth (seed 0) ===")
    if last_aperture_audit is not None and not last_aperture_audit.empty:
        print(
            last_aperture_audit[["subgroup", "support", "selection_rate", "lift", "q_value", "direction"]]
            .round(3)
            .to_string(index=False)
        )
    else:
        print("(No statistically significant subgroup recall bias at FDR <= 0.05.)")

    if last_audit_sample is not None:
        true_missed, est = last_audit_sample
        print(
            f"\n=== Separate Random Unscreened Audit Sample (m={est.n_audit_sample}) on greedy_max (seed 0) ===\n"
            f"True missed relevant: {true_missed} | Estimated: {est.est_missed_relevant:.1f} "
            f"(95% CI [{est.missed_ci_low:.1f}, {est.missed_ci_high:.1f}]) | "
            f"Est recall: {est.est_recall:.1%} (95% CI [{est.recall_ci_low:.1%}, {est.recall_ci_high:.1%}])"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the non-leaky synthetic Mona Lisa benchmark.")
    parser.add_argument("--n-total", type=int, default=2000)
    parser.add_argument("--prevalence", type=float, default=0.04)
    parser.add_argument("--n-seeds", type=int, default=15)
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
