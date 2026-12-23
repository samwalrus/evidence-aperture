"""Tier 1 SYNERGY diagnostic experiment: auditing subgroup selection bias on real systematic reviews."""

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
    run_popularity_semantic_agent,
    run_random,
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
DEFAULT_UMBRELLA_REVIEWS = ["Appenzeller-Herzog_2019", "Bos_2018", "Walker_2018"]


def evaluate_synergy_dataset(
    ds: SynergyReviewDataset,
    *,
    eval_rate: float = 0.10,
    batch_size: int = 20,
    n_seeds: int = 3,
) -> pd.DataFrame:
    """Evaluate screening baselines and Aperture search on a SYNERGY review or umbrella review."""
    n = ds.y.size
    rate_dist = RateDistribution.uniform(0.20)
    rows: List[Dict[str, object]] = []

    # Identify the largest subgroup of positives so cold-start seeds come from the dominant cluster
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

    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        seed_pos = rng.choice(dom_pos_pool, size=min(2, dom_pos_pool.size), replace=False).tolist()
        seed_neg = rng.choice(neg_pool, size=min(4, neg_pool.size), replace=False).tolist()

        # Run to 25% budget (padded for tail beyond 25%) — fast even on large reviews and exact on [0, 0.20]
        budget = min(n, max(50, int(np.ceil(0.25 * n))))

        # Practice comparator 1: Formal rapid-review hard filter (e.g., English-only + drop missing/short abstracts)
        hard_excl = np.zeros(n, dtype=bool)
        if "language" in ds.facets_df.columns:
            hard_excl |= (ds.facets_df["language"] != "en").to_numpy()
        if "abstract_len" in ds.facets_df.columns:
            hard_excl |= ds.facets_df["abstract_len"].isin(["missing", "short(<150w)"]).to_numpy()

        # Practice comparator 2: Informal AI/Deep-Research salience proxy (log citations + OA + abstract completeness)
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

        runs = [
            run_random(ds.y, budget=budget, seed=seed),
            run_hard_filter_priority(
                ds.X_tfidf, ds.y, hard_excl, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed
            ),
            run_popularity_semantic_agent(
                ds.X_tfidf, ds.y, salience, salience_weight=0.40, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed
            ),
            run_greedy_max(ds.X_tfidf, ds.y, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed),
            run_max_random(ds.X_tfidf, ds.y, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed),
            run_cluster_round_robin(ds.X_tfidf, ds.y, n_clusters=8, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed),
            run_embedding_mmr(ds.X_tfidf, ds.y, mmr_lambda=0.65, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed),
            run_aperture_search(
                ds.X_tfidf,
                ds.y,
                ds.facet_matrix,
                proposition_names=ds.facet_names,
                lens=LensConfig(name="openalex_cov", mode="coverage", gamma=0.35, exploration_floor=0.05),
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
                lens=LensConfig(name="openalex_cal", mode="calibrated", lambda_cal=1.5, exploration_floor=0.05),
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
            rows.append(
                {
                    "dataset": ds.name,
                    "strategy": res.strategy_name,
                    "rAUC@0.20": rauc(ds.y, order, rate_dist),
                    "rU_cov@0.20": ru_theta(ds.y, order, ds.primary_subgroups, rate_dist=rate_dist, mode="coverage", gamma=0.35),
                    "rU_cal@0.20": ru_theta(ds.y, order, ds.primary_subgroups, rate_dist=rate_dist, mode="calibrated", lambda_cal=1.0),
                    f"recall@{eval_rate:.0%}": float(ds.y[order[:k_eval]].sum() / ds.y.sum()),
                    f"worst_sub@{eval_rate:.0%}": worst_subgroup_recall(ds.y, order, ds.primary_subgroups, rate=eval_rate),
                    "budget_all_sub": budget_to_all_subgroups(ds.y, order, ds.primary_subgroups),
                    f"cal_TV@{eval_rate:.0%}": tv_eval,
                }
            )

            if seed == 0 and res.strategy_name == "greedy_max":
                screened_mask = np.zeros(n, dtype=bool)
                screened_mask[order[:k_eval]] = True
                audit = audit_selection_bias(screened_mask, ds.facets_df, min_support=max(10, int(0.01 * n)), top_k=6)
                rec_by_sub = subgroup_recall_at_rate(ds.y, order, ds.primary_subgroups, rate=eval_rate)
                print(f"\n[Seed 0] greedy_max subgroup recall @ {eval_rate:.0%}: { {k: round(v, 3) for k, v in rec_by_sub.items()} }")
                if not audit.empty:
                    print(f"[Seed 0] Top selection-bias subgroups in greedy_max @ {eval_rate:.0%}:")
                    print(audit[["subgroup", "pool_share", "screened_share", "lift", "wracc", "direction"]].round(3).to_string(index=False))

    df = pd.DataFrame(rows)
    summary = df.groupby("strategy", sort=False).mean(numeric_only=True)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)
    print(f"\nSummary ({n_seeds} seeds):")
    print(summary.round(4).to_string())
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier 1 SYNERGY + OpenAlex selection-bias diagnostic audit.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_SINGLE_REVIEWS,
        help="SYNERGY dataset names to audit individually.",
    )
    parser.add_argument(
        "--umbrella",
        nargs="+",
        default=None,
        help="Optional list of SYNERGY dataset names to merge into an Umbrella Rapid Review.",
    )
    parser.add_argument("--run-default-umbrella", action="store_true", help="Also run the default 3-review umbrella stress test.")
    parser.add_argument("--primary-facet", type=str, default=None, help="OpenAlex facet column for single-review subgroup evaluation.")
    parser.add_argument("--eval-rate", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Download requested SYNERGY subsets to --data-dir and exit without running experiments.",
    )
    args = parser.parse_args()

    umbrella_list: Optional[Sequence[str]] = args.umbrella
    if umbrella_list is None and args.run_default_umbrella:
        umbrella_list = DEFAULT_UMBRELLA_REVIEWS

    if args.download_only:
        from pathlib import Path
        from synergy_dataset import download_raw_subset

        dest = Path(args.data_dir) if args.data_dir is not None else Path("data/synergy")
        dest.mkdir(parents=True, exist_ok=True)
        to_fetch = list(dict.fromkeys(list(args.datasets) + (list(umbrella_list) if umbrella_list else [])))
        for ds_name in to_fetch:
            print(f"Downloading SYNERGY subset '{ds_name}' into {dest}...")
            download_raw_subset(ds_name, path=dest)
        print("Done.")
        return

    for ds_name in args.datasets:
        ds = load_synergy_review(ds_name, primary_facet=args.primary_facet, data_dir=args.data_dir)
        evaluate_synergy_dataset(ds, eval_rate=args.eval_rate, batch_size=args.batch_size, n_seeds=args.n_seeds)

    if umbrella_list:
        umbrella_ds = build_umbrella_synergy_review(umbrella_list, data_dir=args.data_dir)
        evaluate_synergy_dataset(umbrella_ds, eval_rate=args.eval_rate, batch_size=args.batch_size, n_seeds=args.n_seeds)


if __name__ == "__main__":
    main()
