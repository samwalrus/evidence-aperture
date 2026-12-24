"""Non-leaky synthetic 'Mona Lisa' rapid review simulation with fresh seeds, paired CIs, and stress tests."""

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


def _paired_ci_str(diff: np.ndarray) -> str:
    mean = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / np.sqrt(diff.size)) if diff.size > 1 else 0.0
    lo, hi = mean - 1.96 * se, mean + 1.96 * se
    return f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def run_benchmark(
    n_total: int = 2000,
    prevalence: float = 0.04,
    n_seeds: int = 40,
    seed_offset: int = 1000,
    eval_rate: float = 0.10,
) -> None:
    rate_dist = RateDistribution.uniform(0.20)
    rows: List[Dict[str, object]] = []
    dead_rows: List[Dict[str, object]] = []
    sparse_rows: List[Dict[str, object]] = []
    last_greedy_audit = None
    last_aperture_audit = None
    last_audit_sample = None

    for s_idx in range(n_seeds):
        seed = seed_offset + s_idx
        corpus = generate_mona_lisa_corpus(n_total=n_total, prevalence=prevalence, seed=seed)
        dom_pos = np.flatnonzero(corpus.subgroup_labels == "dominant_hic_rct")[:2]
        neg_seed = np.flatnonzero(corpus.y == 0)[:4]

        hard_excl = (
            (corpus.observed_propositions["reporting"] == "Sparse")
            | (corpus.observed_propositions["design"] == "CaseSeries")
        ).to_numpy()
        allowed_neg = np.flatnonzero((corpus.y == 0) & (~hard_excl))[:4]

        salience = (
            (corpus.observed_propositions["setting"] == "HIC").astype(float)
            + (corpus.observed_propositions["reporting"] == "Structured").astype(float)
            + 0.5 * (corpus.observed_propositions["rob"] == "Low").astype(float)
        ).to_numpy()

        equity_target = {
            name: (6.0 if "setting=LMIC" in name else 1.0)
            for name in corpus.observed_prop_names
        }

        # Hold gamma=0.45 and diversity_weight=0.50 fixed across alpha presets so only target changes!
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
            run_xquad(corpus.embeddings, corpus.y, corpus.observed_prop_matrix, xquad_lambda=0.50, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed),
            run_per_facet_greedy(corpus.embeddings, corpus.y, corpus.observed_propositions["setting"].to_numpy(), batch_size=10, seed=seed),
            run_aperture_search(
                corpus.embeddings,
                corpus.y,
                corpus.observed_prop_matrix,
                proposition_names=corpus.observed_prop_names,
                lens=LensConfig(name="proportional(a=1.0)", target="proportional", gamma=0.45, diversity_weight=0.50),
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
                lens=LensConfig(name="tempered(a=0.5)", target="tempered", target_alpha=0.50, gamma=0.45, diversity_weight=0.50),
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
                lens=LensConfig(name="equal(a=0.0)", target="equal", gamma=0.45, diversity_weight=0.50),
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
                lens=LensConfig(name="lens_equity_lmic", target=equity_target, gamma=0.45, diversity_weight=0.50),
                seed_pos=dom_pos,
                seed_neg=neg_seed,
                batch_size=10,
                seed=seed,
            ),
        ]

        k_eval = max(1, int(np.floor(eval_rate * n_total)))
        greedy_res = None
        for res in runs:
            if res.strategy_name == "greedy_max":
                greedy_res = res
            order = res.order
            prefix = order[:k_eval]
            sub_rec = subgroup_recall_at_rate(
                corpus.y, order, corpus.subgroup_matrix, rate=eval_rate, subgroup_names=corpus.subgroup_names
            )
            _, tv_eval = calibration_divergence_at_rate(corpus.y, order, corpus.subgroup_matrix, rate=eval_rate)

            conflicting_mask = (corpus.held_out_facets["outcome_polarity"] == "null_or_harm").to_numpy()
            conflicting_recall = float(conflicting_mask[prefix].sum() / max(1, conflicting_mask.sum()))
            overall_recall = float(corpus.y[prefix].sum() / corpus.y.sum())
            mean_sub_recall = float(np.mean(list(sub_rec.values())))

            rows.append(
                {
                    "seed": seed,
                    "strategy": res.strategy_name,
                    "rAUC@0.20": rauc(corpus.y, order, rate_dist),
                    "rU_aNDCG@0.20": ru_theta(
                        corpus.y, order, corpus.subgroup_matrix, rate_dist=rate_dist, concavity="alpha_ndcg", alpha=0.50, target="equal"
                    ),
                    "rU_temp@0.20": ru_theta(
                        corpus.y, order, corpus.subgroup_matrix, rate_dist=rate_dist, gamma=0.50, target="tempered", target_alpha=0.50
                    ),
                    "rU_eq@0.20": ru_theta(
                        corpus.y, order, corpus.subgroup_matrix, rate_dist=rate_dist, gamma=0.50, target="equal"
                    ),
                    f"recall@{eval_rate:.0%}": overall_recall,
                    f"mean_sub@{eval_rate:.0%}": mean_sub_recall,
                    f"worst_sub@{eval_rate:.0%}": worst_subgroup_recall(corpus.y, order, corpus.subgroup_matrix, rate=eval_rate),
                    f"conflict@{eval_rate:.0%}": conflicting_recall,
                    "bud_all": budget_to_all_subgroups(corpus.y, order, corpus.subgroup_matrix),
                    f"TV@{eval_rate:.0%}": tv_eval,
                }
            )

            if s_idx == 0 and res.strategy_name == "greedy_max":
                screened_mask = np.zeros(n_total, dtype=bool)
                screened_mask[prefix] = True
                last_greedy_audit = audit_selection_bias(
                    screened_mask, corpus.observed_propositions, y=corpus.y, min_support=5, alpha=0.05, top_k=6
                )
                # Charge the random audit sample (m=50) against a fixed 200-record total budget (150 search + 50 audit)
                k_search = max(1, k_eval - 50)
                unscreened_idx = order[k_search:]
                rng_aud = np.random.default_rng(999)
                audit_idx = rng_aud.choice(unscreened_idx, size=min(50, unscreened_idx.size), replace=False)
                last_audit_sample = (
                    k_search,
                    int(corpus.y[unscreened_idx].sum()),
                    estimate_missed_relevant(
                        n_screened_relevant=int(corpus.y[order[:k_search]].sum()),
                        n_unscreened=int(unscreened_idx.size),
                        audit_sample_labels=corpus.y[audit_idx],
                    ),
                )
            if s_idx == 0 and res.strategy_name == "aperture:tempered(a=0.5)":
                screened_mask = np.zeros(n_total, dtype=bool)
                screened_mask[prefix] = True
                last_aperture_audit = audit_selection_bias(
                    screened_mask, corpus.observed_propositions, y=corpus.y, min_support=5, alpha=0.05, top_k=6
                )

        assert greedy_res is not None
        # 1) Dead-facet stress test (+2 distractor facets covering 20% of corpus, 0% relevant)
        #    Includes greedy_max AND clean single-variable yield-throttle ablation!
        rng_d = np.random.default_rng(5000 + seed)
        neg_idx = np.flatnonzero(corpus.y == 0)
        dead_sz = min(neg_idx.size, max(10, int(0.10 * n_total)))
        dead1 = np.zeros(n_total, dtype=float)
        dead2 = np.zeros(n_total, dtype=float)
        dead1[rng_d.choice(neg_idx, size=dead_sz, replace=False)] = 1.0
        dead2[rng_d.choice(neg_idx, size=dead_sz, replace=False)] = 1.0
        M_dead = np.column_stack([corpus.observed_prop_matrix, dead1, dead2])
        names_dead = list(corpus.observed_prop_names) + ["dead_facet=A", "dead_facet=B"]

        dead_runs = [
            greedy_res,
            run_xquad(corpus.embeddings, corpus.y, M_dead, xquad_lambda=0.50, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed, strategy_name="xquad (+2 dead)"),
            run_aperture_search(
                corpus.embeddings, corpus.y, M_dead, proposition_names=names_dead,
                lens=LensConfig(name="tempered_no_throttle (+2 dead)", target="tempered", target_alpha=0.50, gamma=0.45, diversity_weight=0.50, use_yield_throttle=False),
                seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed,
            ),
            run_aperture_search(
                corpus.embeddings, corpus.y, M_dead, proposition_names=names_dead,
                lens=LensConfig(name="tempered_throttled (+2 dead)", target="tempered", target_alpha=0.50, gamma=0.45, diversity_weight=0.50, use_yield_throttle=True),
                seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed,
            ),
            run_aperture_search(
                corpus.embeddings, corpus.y, M_dead, proposition_names=names_dead,
                lens=LensConfig(name="equal_no_throttle (+2 dead)", target="equal", gamma=0.45, diversity_weight=0.50, use_yield_throttle=False),
                seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed,
            ),
            run_aperture_search(
                corpus.embeddings, corpus.y, M_dead, proposition_names=names_dead,
                lens=LensConfig(name="equal_throttled (+2 dead)", target="equal", gamma=0.45, diversity_weight=0.50, use_yield_throttle=True),
                seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed,
            ),
        ]
        for res in dead_runs:
            o = res.order
            sub_rec = subgroup_recall_at_rate(corpus.y, o, corpus.subgroup_matrix, rate=eval_rate, subgroup_names=corpus.subgroup_names)
            dead_rows.append(
                {
                    "strategy": res.strategy_name,
                    "rAUC@0.20": rauc(corpus.y, o, rate_dist),
                    "rU_aNDCG@0.20": ru_theta(corpus.y, o, corpus.subgroup_matrix, rate_dist=rate_dist, concavity="alpha_ndcg", alpha=0.50, target="equal"),
                    "rU_temp@0.20": ru_theta(corpus.y, o, corpus.subgroup_matrix, rate_dist=rate_dist, gamma=0.50, target="tempered", target_alpha=0.50),
                    f"recall@{eval_rate:.0%}": float(corpus.y[o[:k_eval]].sum() / corpus.y.sum()),
                    f"mean_sub@{eval_rate:.0%}": float(np.mean(list(sub_rec.values()))),
                }
            )

        # 2) Sparse-facet stress test: reviewer declares ONLY setting=LMIC and design=CaseSeries (<50% tagged!)
        sparse_cols = [
            i for i, nm in enumerate(corpus.observed_prop_names)
            if nm in ("setting=LMIC", "design=CaseSeries")
        ]
        M_sparse = corpus.observed_prop_matrix[:, sparse_cols]
        names_sparse = [corpus.observed_prop_names[i] for i in sparse_cols]
        sparse_runs = [
            greedy_res,
            run_xquad(corpus.embeddings, corpus.y, M_sparse, xquad_lambda=0.50, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed, strategy_name="xquad (2 sparse)"),
            run_aperture_search(
                corpus.embeddings, corpus.y, M_sparse, proposition_names=names_sparse,
                lens=LensConfig(name="tempered_bounded (2 sparse)", target="tempered", target_alpha=0.50, gamma=0.45, diversity_weight=0.50),
                seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed,
            ),
            run_aperture_search(
                corpus.embeddings, corpus.y, M_sparse, proposition_names=names_sparse,
                lens=LensConfig(name="equal_bounded (2 sparse)", target="equal", gamma=0.45, diversity_weight=0.50),
                seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed,
            ),
        ]
        for res in sparse_runs:
            o = res.order
            sub_rec = subgroup_recall_at_rate(corpus.y, o, corpus.subgroup_matrix, rate=eval_rate, subgroup_names=corpus.subgroup_names)
            sparse_rows.append(
                {
                    "strategy": res.strategy_name,
                    "rAUC@0.20": rauc(corpus.y, o, rate_dist),
                    "rU_aNDCG@0.20": ru_theta(corpus.y, o, corpus.subgroup_matrix, rate_dist=rate_dist, concavity="alpha_ndcg", alpha=0.50, target="equal"),
                    "rU_temp@0.20": ru_theta(corpus.y, o, corpus.subgroup_matrix, rate_dist=rate_dist, gamma=0.50, target="tempered", target_alpha=0.50),
                    f"recall@{eval_rate:.0%}": float(corpus.y[o[:k_eval]].sum() / corpus.y.sum()),
                    f"mean_sub@{eval_rate:.0%}": float(np.mean(list(sub_rec.values()))),
                }
            )

    df = pd.DataFrame(rows)
    summary = df.drop(columns=["seed"]).groupby("strategy", sort=False).mean(numeric_only=True)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 210)
    print(f"\n=== Fresh-Seed Synthetic 'Mona Lisa' Benchmark (N={n_total}, prev={prevalence:.0%}, {n_seeds} fresh seeds {seed_offset}..{seed_offset+n_seeds-1}) ===")
    print("Note: All single-start methods receive identical seeds (2 dominant pos + 4 neg); per_facet_greedy receives 1 pos/stratum.")
    print(summary.round(4).to_string())

    # Paired 95% CIs vs greedy_max
    print("\n=== Paired Differences vs greedy_max (Mean [95% CI] across fresh seeds) ===")
    g_df = df[df["strategy"] == "greedy_max"].set_index("seed")
    for strat in ["xquad", "embedding_mmr(0.65)", "aperture:proportional(a=1.0)", "aperture:tempered(a=0.5)", "aperture:equal(a=0.0)", "aperture:lens_equity_lmic"]:
        s_df = df[df["strategy"] == strat].set_index("seed")
        print(
            f"  {strat:30s} | "
            f"d_recall@10%: {_paired_ci_str((s_df[f'recall@{eval_rate:.0%}'] - g_df[f'recall@{eval_rate:.0%}']).to_numpy())} | "
            f"d_mean_sub: {_paired_ci_str((s_df[f'mean_sub@{eval_rate:.0%}'] - g_df[f'mean_sub@{eval_rate:.0%}']).to_numpy())} | "
            f"d_aNDCG: {_paired_ci_str((s_df['rU_aNDCG@0.20'] - g_df['rU_aNDCG@0.20']).to_numpy())} | "
            f"d_rU_temp: {_paired_ci_str((s_df['rU_temp@0.20'] - g_df['rU_temp@0.20']).to_numpy())}"
        )

    df_dead = pd.DataFrame(dead_rows).groupby("strategy", sort=False).mean(numeric_only=True)
    print(f"\n=== Dead-Facet Stress Test (+2 Distractor Facets with 0% Relevant Records, {n_seeds} seeds; single-variable throttle ablation) ===")
    print(df_dead.round(4).to_string())

    df_sparse = pd.DataFrame(sparse_rows).groupby("strategy", sort=False).mean(numeric_only=True)
    print(f"\n=== Sparse-Facet Stress Test (Only setting=LMIC & design=CaseSeries declared, <50% tagged, {n_seeds} seeds) ===")
    print(df_sparse.round(4).to_string())

    print(f"\n=== Relevance-Conditioned Selection-Bias Audit (y==1, FDR<=0.05) @ {eval_rate:.0%}: greedy_max (first seed) ===")
    if last_greedy_audit is not None and not last_greedy_audit.empty:
        print(last_greedy_audit[["subgroup", "support", "selection_rate", "lift", "q_value", "direction"]].round(3).to_string(index=False))
    else:
        print("(No significant bias at FDR <= 0.05; note: with ~80 total positives, small subgroup recall gaps may be underpowered.)")

    print(f"\n=== Relevance-Conditioned Selection-Bias Audit (y==1, FDR<=0.05) @ {eval_rate:.0%}: aperture:tempered (first seed) ===")
    if last_aperture_audit is not None and not last_aperture_audit.empty:
        print(last_aperture_audit[["subgroup", "support", "selection_rate", "lift", "q_value", "direction"]].round(3).to_string(index=False))
    else:
        print("(No significant bias at FDR <= 0.05; note: with ~80 total positives, small subgroup recall gaps may be underpowered.)")

    if last_audit_sample is not None:
        k_search, true_missed, est = last_audit_sample
        print(
            f"\n=== Budgeted Random Unscreened Audit Sample ({k_search} search + {est.n_audit_sample} audit = {k_search + est.n_audit_sample} total budget) ===\n"
            f"95% lower bound on recall: {est.recall_ci_low:.1%} (95% CI [{est.recall_ci_low:.1%}, {est.recall_ci_high:.1%}]; point est {est.est_recall:.1%})\n"
            f"95% upper bound on missed relevant: {est.missed_ci_high:.1f} (CI [{est.missed_ci_low:.1f}, {est.missed_ci_high:.1f}]; true missed = {true_missed})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the fresh-seed synthetic Mona Lisa benchmark.")
    parser.add_argument("--n-total", type=int, default=2000)
    parser.add_argument("--prevalence", type=float, default=0.04)
    parser.add_argument("--n-seeds", type=int, default=40)
    parser.add_argument("--seed-offset", type=int, default=1000)
    parser.add_argument("--eval-rate", type=float, default=0.10)
    args = parser.parse_args()
    run_benchmark(
        n_total=args.n_total,
        prevalence=args.prevalence,
        n_seeds=args.n_seeds,
        seed_offset=args.seed_offset,
        eval_rate=args.eval_rate,
    )


if __name__ == "__main__":
    main()
