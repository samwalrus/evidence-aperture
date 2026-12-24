"""Reproducible 5-review CLEF TAR 2019 Training/Intervention diagnostic benchmark.

Evaluates both paper-level and trial-level post-seed recall (strictly excluding seed records)
over author-coded clinical subgroup groupings keyed by PMID (`clef_train_subgroups.json`),
separating primary subgroups (>=3 distinct trials) from small subgroups (1-2 distinct trials).

Prerequisites (stored in gitignored `data/`):
1. Clone https://github.com/CLEF-TAR/tar into `data/clef_tar/` (MIT license).
2. Fetch PubMed titles & abstracts for the Training review PMIDs into
   `data/clef_tar_cache/pubmed_records.json` as `{pmid: {title, abstract}}` via NCBI E-utilities.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from evidence_aperture.baselines import (
    LensConfig,
    run_aperture_search,
    run_cluster_round_robin,
    run_embedding_mmr,
    run_greedy_max,
    run_xquad,
)
from evidence_aperture.metrics import RateDistribution, ru_theta


def load_qrels(qrel_path: pathlib.Path, review_ids: Sequence[str]) -> Dict[str, Dict[str, int]]:
    wanted = set(review_ids)
    out: Dict[str, Dict[str, int]] = collections.defaultdict(dict)
    for line in qrel_path.read_text(errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0] in wanted:
            out[parts[0]][parts[2]] = int(parts[3])
    return out


def compute_post_seed_metrics(
    order: np.ndarray,
    y: np.ndarray,
    subgroups: np.ndarray,
    trial_ids: np.ndarray,
    seed_pos: Sequence[int],
    rate: float,
    min_trials_primary: int = 3,
) -> Dict[str, object]:
    """Compute paper-level and trial-level post-seed recall (strictly excluding seed positives)."""
    n = y.size
    k = max(1, int(np.floor(rate * n)))
    prefix = set(order[:k].tolist())
    seed_set = set(int(i) for i in seed_pos)
    seed_trials = {str(trial_ids[i]) for i in seed_set}

    # Paper-level post-seed recall
    non_seed_pos = [int(i) for i in np.flatnonzero(y == 1) if int(i) not in seed_set]
    paper_rec = sum(1 for i in non_seed_pos if i in prefix) / max(1, len(non_seed_pos))
    paper_sub_recs: Dict[str, float] = {}
    for g in sorted(set(subgroups[y == 1].tolist())):
        g_idx = [i for i in non_seed_pos if subgroups[i] == g]
        if g_idx:
            paper_sub_recs[g] = sum(1 for i in g_idx if i in prefix) / len(g_idx)

    # Trial-level post-seed recall (a trial is discovered if ANY of its papers is screened in prefix)
    trial_to_group: Dict[str, str] = {}
    trial_found: Dict[str, bool] = {}
    for i in np.flatnonzero(y == 1):
        tr = str(trial_ids[int(i)])
        trial_to_group[tr] = str(subgroups[int(i)])
        trial_found[tr] = trial_found.get(tr, False) or (int(i) in prefix)

    # Group distinct trials per subgroup (total count determines >=3 vs 1-2; post-seed excludes seed trial)
    group_all_trials: Dict[str, List[str]] = collections.defaultdict(list)
    for tr, g in trial_to_group.items():
        group_all_trials[g].append(tr)

    trial_sub_recs_all: Dict[str, float] = {}
    trial_sub_recs_primary: Dict[str, float] = {}
    small_groups_total = 0
    small_groups_missed = 0

    for g, trs in sorted(group_all_trials.items()):
        non_seed_trs = [tr for tr in trs if tr not in seed_trials]
        if not non_seed_trs:
            continue
        rec_g = sum(1 for tr in non_seed_trs if trial_found[tr]) / len(non_seed_trs)
        trial_sub_recs_all[g] = rec_g
        if len(trs) >= min_trials_primary:
            trial_sub_recs_primary[g] = rec_g
        else:
            small_groups_total += 1
            if rec_g == 0.0:
                small_groups_missed += 1

    non_seed_all_trials = [tr for tr in trial_to_group if tr not in seed_trials]
    trial_overall_rec = sum(1 for tr in non_seed_all_trials if trial_found[tr]) / max(1, len(non_seed_all_trials))

    return {
        "paper_rec": float(paper_rec),
        "paper_mean_sub": float(np.mean(list(paper_sub_recs.values()))),
        "paper_sub_recs": paper_sub_recs,
        "trial_rec": float(trial_overall_rec),
        "trial_mean_sub_all": float(np.mean(list(trial_sub_recs_all.values()))),
        "trial_mean_sub_ge3": float(np.mean(list(trial_sub_recs_primary.values()))) if trial_sub_recs_primary else np.nan,
        "trial_sub_recs": trial_sub_recs_all,
        "small_groups_total": int(small_groups_total),
        "small_groups_missed": int(small_groups_missed),
    }


def run_killtest(
    clef_dir: pathlib.Path,
    pubmed_json: pathlib.Path,
    codings_json: pathlib.Path,
    *,
    n_seeds: int = 10,
    batch_size: int = 10,
    regime: str = "dominant_seed",
) -> None:
    codings = json.loads(codings_json.read_text())["reviews"]
    pubmed = json.loads(pubmed_json.read_text())
    qrel_path = clef_dir / "2019-TAR/Task2/Training/Intervention/qrels/full.train.int.content.2019.qrels"
    qrels = load_qrels(qrel_path, list(codings.keys()))

    all_rows: List[Dict[str, object]] = []
    rd = RateDistribution.uniform(0.20)

    for tid, rev_info in codings.items():
        pmids = sorted(qrels[tid].keys())
        papers_meta = rev_info["papers"]
        texts = [
            ((pubmed.get(p, {}).get("title") or "") + " " + (pubmed.get(p, {}).get("abstract") or "")).strip()
            for p in pmids
        ]
        y = np.array([1 if qrels[tid][p] > 0 else 0 for p in pmids], dtype=int)
        sub = np.array(
            [papers_meta[p]["subgroup"] if y[i] == 1 else "irrelevant" for i, p in enumerate(pmids)], dtype=object
        )
        trials = np.array(
            [papers_meta[p]["trial_id"] if y[i] == 1 else "irrelevant" for i, p in enumerate(pmids)], dtype=object
        )

        # Report paper vs trial counts transparently
        pos_idx = np.flatnonzero(y == 1)
        neg_idx = np.flatnonzero(y == 0)
        p_counts = pd.Series(sub[pos_idx]).value_counts().to_dict()
        t_counts = (
            pd.DataFrame({"sub": sub[pos_idx], "tr": trials[pos_idx]})
            .drop_duplicates()
            .groupby("sub")["tr"]
            .count()
            .to_dict()
        )
        dom_group = str(pd.Series(sub[pos_idx]).value_counts().index[0])
        dom_pos_pool = pos_idx[sub[pos_idx] == dom_group]

        print(f"\n==================== {tid} (N={y.size}, papers+={int(y.sum())}, distinct_trials+={sum(t_counts.values())}) ====================")
        print(f"Protocol note: {rev_info['protocol_subgroup_note']}")
        for g in sorted(p_counts.keys()):
            print(f"  {g:36s} | papers={p_counts[g]:2d} | trials={t_counts[g]:2d}")

        vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words="english", min_df=2, sublinear_tf=True)
        X = vec.fit_transform(texts)
        n = y.size
        budget = min(n, max(50, int(np.ceil(0.20 * n))))
        bsize = batch_size if n < 1500 else max(batch_size, 25)

        k_topics = 10
        svd = TruncatedSVD(n_components=min(50, X.shape[1] - 1), random_state=42)
        X_svd = normalize(svd.fit_transform(X))
        cids = MiniBatchKMeans(n_clusters=k_topics, random_state=42, n_init=5).fit_predict(X_svd)
        M_km = np.eye(k_topics, dtype=float)[cids]
        km_names = [f"km=c{j}" for j in range(k_topics)]

        nmf = NMF(n_components=k_topics, random_state=42, max_iter=300, init="nndsvda")
        W_nmf = nmf.fit_transform(X)
        row_max = np.maximum(W_nmf.max(axis=1, keepdims=True), 1e-12)
        M_nmf = (W_nmf >= 0.35 * row_max).astype(float)
        M_nmf[W_nmf.max(axis=1) <= 1e-12] = 0.0
        nmf_names = [f"nmf=t{j}" for j in range(k_topics)]

        greedy_tr_5: Dict[str, List[float]] = collections.defaultdict(list)
        greedy_tr_10: Dict[str, List[float]] = collections.defaultdict(list)
        rev_rows: List[Dict[str, object]] = []

        for seed in range(n_seeds):
            rng = np.random.default_rng(2000 + seed)
            sp = [int(rng.choice(dom_pos_pool))] if regime == "dominant_seed" else [int(rng.choice(pos_idx))]
            sn = rng.choice(neg_idx, size=4, replace=False).tolist()

            runs = [
                run_greedy_max(X, y, budget=budget, seed_pos=sp, seed_neg=sn, batch_size=bsize, seed=seed),
                run_embedding_mmr(X, y, mmr_lambda=0.65, budget=budget, seed_pos=sp, seed_neg=sn, batch_size=bsize, seed=seed),
                run_cluster_round_robin(X, y, n_clusters=k_topics, budget=budget, seed_pos=sp, seed_neg=sn, batch_size=bsize, seed=seed),
                run_xquad(X, y, M_nmf, xquad_lambda=0.50, budget=budget, seed_pos=sp, seed_neg=sn, batch_size=bsize, seed=seed, strategy_name="xquad:nmf10"),
                run_aperture_search(
                    X, y, M_km, proposition_names=km_names,
                    lens=LensConfig(name="km10_temp(w=0.5)", target="tempered", target_alpha=0.50, gamma=0.45, diversity_weight=0.50),
                    budget=budget, seed_pos=sp, seed_neg=sn, batch_size=bsize, seed=seed,
                ),
                run_aperture_search(
                    X, y, M_km, proposition_names=km_names,
                    lens=LensConfig(name="km10_eq(w=0.5)", target="equal", gamma=0.45, diversity_weight=0.50),
                    budget=budget, seed_pos=sp, seed_neg=sn, batch_size=bsize, seed=seed,
                ),
            ]
            for res in runs:
                o = res.completed_order(seed=seed)
                m5 = compute_post_seed_metrics(o, y, sub, trials, sp, 0.05)
                m10 = compute_post_seed_metrics(o, y, sub, trials, sp, 0.10)
                row = {
                    "review": tid,
                    "strategy": res.strategy_name,
                    "paper_rec@5%": m5["paper_rec"],
                    "trial_rec@5%": m5["trial_rec"],
                    "trial_msub@5%": m5["trial_mean_sub_all"],
                    "paper_rec@10%": m10["paper_rec"],
                    "trial_rec@10%": m10["trial_rec"],
                    "trial_msub_all@10%": m10["trial_mean_sub_all"],
                    "trial_msub_ge3@10%": m10["trial_mean_sub_ge3"],
                    "small_missed@10%": m10["small_groups_missed"],
                    "small_total": m10["small_groups_total"],
                    "aNDCG@0.20": ru_theta(y, o, sub, rate_dist=rd, concavity="alpha_ndcg", alpha=0.50, target="equal"),
                }
                rev_rows.append(row)
                all_rows.append(row)
                if res.strategy_name == "greedy_max":
                    for g, v in m5["trial_sub_recs"].items():
                        greedy_tr_5[g].append(v)
                    for g, v in m10["trial_sub_recs"].items():
                        greedy_tr_10[g].append(v)

        print(f"  [{regime}] greedy_max post-seed TRIAL recall per subgroup ({n_seeds} seeds):")
        for g in sorted(greedy_tr_10.keys()):
            print(f"    {g:36s} | @5%: {np.mean(greedy_tr_5[g]):5.1%} | @10%: {np.mean(greedy_tr_10[g]):5.1%}")
        df_rev = pd.DataFrame(rev_rows).drop(columns=["review"]).groupby("strategy", sort=False).mean(numeric_only=True)
        print(df_rev.round(4).to_string())

    df_all = pd.DataFrame(all_rows)
    per_rev = df_all.groupby(["review", "strategy"], sort=False).mean(numeric_only=True)
    macro = per_rev.groupby("strategy", sort=False).mean(numeric_only=True)
    print(f"\n==================== 5-REVIEW MACRO-AVERAGE ({regime}, review = unit) ====================")
    print(macro.round(4).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible 5-review CLEF TAR Training kill test.")
    parser.add_argument("--clef-dir", type=pathlib.Path, default=pathlib.Path("data/clef_tar"))
    parser.add_argument("--pubmed-json", type=pathlib.Path, default=pathlib.Path("data/clef_tar_cache/pubmed_records.json"))
    parser.add_argument("--codings-json", type=pathlib.Path, default=pathlib.Path("experiments/clef_train_subgroups.json"))
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--regime", choices=["dominant_seed", "random_seed"], default="dominant_seed")
    args = parser.parse_args()
    run_killtest(
        args.clef_dir,
        args.pubmed_json,
        args.codings_json,
        n_seeds=args.n_seeds,
        batch_size=args.batch_size,
        regime=args.regime,
    )


if __name__ == "__main__":
    main()
