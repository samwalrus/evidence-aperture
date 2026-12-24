"""Tier 1 SYNERGY+ diagnostic script: relevance-conditioned selection-bias audit over OpenAlex facets."""

from __future__ import annotations

import argparse
from typing import Dict, List, Optional, Sequence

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
    rauc,
    ru_theta,
    subgroup_recall_at_rate,
    worst_subgroup_recall,
)
from evidence_aperture.synergy import (
    SynergyReviewDataset,
    build_umbrella_synergy_review,
    load_synergy_review,
)

DEFAULT_SINGLE_REVIEWS = ["Appenzeller-Herzog_2019", "Bos_2018", "Walker_2018"]


def evaluate_synergy_dataset(
    ds: SynergyReviewDataset,
    *,
    eval_rate: float = 0.10,
    batch_size: int = 20,
    n_seeds: int = 5,
) -> pd.DataFrame:
    """Evaluate screening strategies on a single SYNERGY+ review with relevance-conditioned auditing."""
    n = ds.y.size
    rate_dist = RateDistribution.uniform(0.20)
    rows: List[Dict[str, object]] = []

    pos_indices = np.flatnonzero(ds.y == 1)
    pos_groups = pd.Series(ds.primary_subgroups[pos_indices])
    dominant_group = str(pos_groups.value_counts().index[0])
    dom_pos_pool = pos_indices[ds.primary_subgroups[pos_indices] == dominant_group]
    neg_pool = np.flatnonzero(ds.y == 0)

    print(
        f"\n--- Dataset: {ds.name} | N={n}, positives={int(ds.y.sum())} "
        f"({ds.y.mean():.2%}) | eval_subgroup='{ds.primary_subgroup_name}' "
        f"(dominant='{dominant_group}') ---"
    )
    print("Positive counts per evaluation subgroup:")
    print(pos_groups.value_counts().to_string())

    # Formal rapid-review shortcut: English-only + drop missing/short abstracts
    hard_excl = np.zeros(n, dtype=bool)
    if "language" in ds.facets_df.columns:
        hard_excl |= (ds.facets_df["language"] != "en").to_numpy()
    if "abstract_len" in ds.facets_df.columns:
        hard_excl |= ds.facets_df["abstract_len"].isin(["missing", "short(<150w)"]).to_numpy()

    cits = (
        pd.to_numeric(ds.raw_df["cited_by_count"], errors="coerce").fillna(0).to_numpy(dtype=float)
        if "cited_by_count" in ds.raw_df.columns
        else np.zeros(n, dtype=float)
    )
    oa_bonus = (
        (ds.facets_df["open_access"] == "OA").to_numpy(dtype=float)
        if "open_access" in ds.facets_df.columns
        else np.zeros(n, dtype=float)
    )
    salience = np.log1p(np.maximum(cits, 0.0)) + 0.8 * oa_bonus

    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        seed_pos = rng.choice(dom_pos_pool, size=min(2, dom_pos_pool.size), replace=False).tolist()
        seed_neg = rng.choice(neg_pool, size=min(4, neg_pool.size), replace=False).tolist()
        allowed_neg_pool = np.flatnonzero((ds.y == 0) & (~hard_excl))
        seed_neg_hard = (
            rng.choice(allowed_neg_pool, size=min(4, allowed_neg_pool.size), replace=False).tolist()
            if allowed_neg_pool.size > 0
            else seed_neg
        )

        budget = min(n, max(50, int(np.ceil(0.25 * n))))

        runs = [
            run_random(ds.y, budget=budget, seed=seed),
            run_hard_filter_priority(
                ds.X_tfidf, ds.y, hard_excl, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg_hard, batch_size=batch_size, seed=seed
            ),
            run_popularity_semantic_agent(
                ds.X_tfidf, ds.y, salience, salience_weight=0.40, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed
            ),
            run_greedy_max(ds.X_tfidf, ds.y, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed),
            run_max_random(ds.X_tfidf, ds.y, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed),
            run_cluster_round_robin(ds.X_tfidf, ds.y, n_clusters=8, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed),
            run_embedding_mmr(ds.X_tfidf, ds.y, mmr_lambda=0.65, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed),
            run_xquad(ds.X_tfidf, ds.y, ds.facet_matrix, xquad_lambda=0.5, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed),
            run_per_facet_greedy(ds.X_tfidf, ds.y, ds.primary_subgroups, budget=budget, batch_size=batch_size, seed=seed),
            run_aperture_search(
                ds.X_tfidf,
                ds.y,
                ds.facet_matrix,
                proposition_names=ds.facet_names,
                lens=LensConfig(name="proportional", target="proportional", gamma=0.45, diversity_weight=0.50),
                budget=budget,
                seed_pos=seed_pos,
                seed_neg=seed_neg,
                batch_size=batch_size,
                seed=seed,
            ),
            run_aperture_search(
                ds.X_tfidf,
                ds.y,
                ds.facet_matrix,
                proposition_names=ds.facet_names,
                lens=LensConfig(name="tempered_diverse", target="tempered", target_alpha=0.50, gamma=0.45, diversity_weight=0.50),
                budget=budget,
                seed_pos=seed_pos,
                seed_neg=seed_neg,
                batch_size=batch_size,
                seed=seed,
            ),
            run_aperture_search(
                ds.X_tfidf,
                ds.y,
                ds.facet_matrix,
                proposition_names=ds.facet_names,
                lens=LensConfig(name="equal_breadth", target="equal", gamma=0.45, diversity_weight=0.50),
                budget=budget,
                seed_pos=seed_pos,
                seed_neg=seed_neg,
                batch_size=batch_size,
                seed=seed,
            ),
        ]

        k_eval = max(1, int(np.floor(eval_rate * n)))
        for res in runs:
            order = res.completed_order(seed=seed)
            _, tv_eval = calibration_divergence_at_rate(ds.y, order, ds.primary_subgroups, rate=eval_rate)
            sub_rec = subgroup_recall_at_rate(ds.y, order, ds.primary_subgroups, rate=eval_rate)
            rows.append(
                {
                    "dataset": ds.name,
                    "strategy": res.strategy_name,
                    "rAUC@0.20": rauc(ds.y, order, rate_dist),
                    "rU_aNDCG@0.20": ru_theta(ds.y, order, ds.primary_subgroups, rate_dist=rate_dist, concavity="alpha_ndcg", alpha=0.50, target="equal"),
                    "rU_prop@0.20": ru_theta(ds.y, order, ds.primary_subgroups, rate_dist=rate_dist, gamma=0.50, target="proportional"),
                    "rU_temp@0.20": ru_theta(ds.y, order, ds.primary_subgroups, rate_dist=rate_dist, gamma=0.50, target="tempered", target_alpha=0.50),
                    "rU_eq@0.20": ru_theta(ds.y, order, ds.primary_subgroups, rate_dist=rate_dist, gamma=0.50, target="equal"),
                    f"recall@{eval_rate:.0%}": float(ds.y[order[:k_eval]].sum() / ds.y.sum()),
                    f"mean_sub@{eval_rate:.0%}": float(np.mean(list(sub_rec.values()))),
                    f"worst_sub@{eval_rate:.0%}": worst_subgroup_recall(ds.y, order, ds.primary_subgroups, rate=eval_rate),
                    f"cal_TV@{eval_rate:.0%}": tv_eval,
                }
            )

            if seed == 0 and res.strategy_name == "greedy_max":
                screened_mask = np.zeros(n, dtype=bool)
                screened_mask[order[:k_eval]] = True
                n_pos_tot = int(ds.y.sum())
                n_missed_pos = int(ds.y[~screened_mask].sum())
                audit = audit_selection_bias(
                    screened_mask, ds.facets_df, y=ds.y, min_support=3, alpha=0.05, top_k=6
                )
                print(f"\n[Seed 0] greedy_max subgroup recall @ {eval_rate:.0%}: { {k: round(v, 3) for k, v in sub_rec.items()} }")
                if n_pos_tot < 20 or n_missed_pos < 5:
                    print(
                        f"[Seed 0] Audit underpowered / too few missed positives to test "
                        f"(N_pos={n_pos_tot}, missed={n_missed_pos})."
                    )
                elif not audit.empty:
                    print(f"[Seed 0] Significant relevance-conditioned bias (y==1, FDR<=0.05) in greedy_max @ {eval_rate:.0%}:")
                    print(audit[["subgroup", "support", "selection_rate", "lift", "q_value", "direction"]].round(3).to_string(index=False))
                else:
                    print("[Seed 0] No bias detected at FDR <= 0.05 (note: small-N audits only detect large recall gaps).")

    df = pd.DataFrame(rows)
    summary = df.groupby("strategy", sort=False).mean(numeric_only=True)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 190)
    print(f"\nSummary ({n_seeds} seeds):")
    print(summary.round(4).to_string())
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier 1 SYNERGY+ relevance-conditioned selection-bias audit.")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_SINGLE_REVIEWS)
    parser.add_argument(
        "--synthetic-union",
        nargs="+",
        default=None,
        help="Optional synthetic multi-review union stress test (NOT a realistic single rapid review).",
    )
    parser.add_argument("--primary-facet", type=str, default=None)
    parser.add_argument("--eval-rate", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    if args.download_only:
        from pathlib import Path
        from synergy_dataset import download_raw_subset

        dest = Path(args.data_dir) if args.data_dir is not None else Path("data/synergy")
        dest.mkdir(parents=True, exist_ok=True)
        to_fetch = list(dict.fromkeys(list(args.datasets) + (list(args.synthetic_union) if args.synthetic_union else [])))
        for ds_name in to_fetch:
            print(f"Downloading SYNERGY subset '{ds_name}' into {dest}...")
            download_raw_subset(ds_name, path=dest)
        print("Done.")
        return

    for ds_name in args.datasets:
        ds = load_synergy_review(ds_name, primary_facet=args.primary_facet, data_dir=args.data_dir)
        evaluate_synergy_dataset(ds, eval_rate=args.eval_rate, batch_size=args.batch_size, n_seeds=args.n_seeds)

    if args.synthetic_union:
        union_ds = build_umbrella_synergy_review(args.synthetic_union, data_dir=args.data_dir)
        evaluate_synergy_dataset(union_ds, eval_rate=args.eval_rate, batch_size=args.batch_size, n_seeds=args.n_seeds)


if __name__ == "__main__":
    main()
