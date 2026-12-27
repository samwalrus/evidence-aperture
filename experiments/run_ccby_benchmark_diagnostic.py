"""Baseline blind-spot diagnostic across the 20-review strictly CC-BY-4.0 benchmark (`benchmarks/ccby_v1/`).

Evaluates standard screening baselines BEFORE any diversity/interleaving tuning:
  1. `greedy_max`: standard active-learning TF-IDF logistic regression (seeded with 1
     relevant trial from the dominant subgroup + 1 random negative, averaged over seeds).
  2. `protocol_tfidf`: zero-shot ranking by TF-IDF cosine similarity to the review's
     pre-specified CC-BY protocol PICO criteria (zero labeled seeds).
  3. `protocol+greedy`: active TF-IDF logistic regression blended 50/50 with normalized
     protocol cosine similarity (averaged over the same seeds).

Reports post-seed trial-level overall recall, mean subgroup recall (>=3 trials),
worst subgroup recall, missed small subgroups (1-2 trials), and paired bootstrap 95% CIs
across both relative budgets (5%, 10%) and fixed-K rapid-review budgets (K=25, 50, 100),
broken down by temporal split (`pre_cutoff` 2022-2024 vs `post_cutoff` 2025-2026).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import warnings
from typing import Dict, List, Sequence

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from evidence_aperture.baselines import run_greedy_max
from evidence_aperture.benchmark import (
    evaluate_benchmark_order,
    load_benchmark_manifest,
    load_pool_pmids,
)


def _protocol_text(rev: dict) -> str:
    p = rev["protocol"]
    return " ".join(
        [
            rev["title"],
            p.get("population", ""),
            p.get("intervention", ""),
            p.get("comparator", ""),
            p.get("outcome", ""),
            p.get("study_design", ""),
        ]
    )


def run_protocol_tfidf(X, q_vec) -> np.ndarray:
    scores = (X @ q_vec.T).toarray().ravel()
    return np.argsort(-scores, kind="mergesort")


def run_protocol_plus_greedy(
    X,
    q_vec,
    y: np.ndarray,
    seed_indices: Sequence[int],
    budget: int,
    batch_size: int = 20,
    seed: int = 0,
) -> np.ndarray:
    n = y.size
    target_k = min(n, int(budget))
    proto_sim = (X @ q_vec.T).toarray().ravel()
    if proto_sim.max() > proto_sim.min():
        proto_norm = (proto_sim - proto_sim.min()) / (proto_sim.max() - proto_sim.min())
    else:
        proto_norm = np.zeros(n, dtype=float)

    seen = list(dict.fromkeys(int(i) for i in seed_indices))
    seen_set = set(seen)
    order = list(seen)
    rng = np.random.default_rng(seed)

    while len(order) < target_k:
        unread = np.array([i for i in range(n) if i not in seen_set], dtype=int)
        y_seen = y[seen]
        if np.unique(y_seen).size >= 2:
            clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=500, random_state=seed)
            clf.fit(X[seen], y_seen)
            p_act = clf.predict_proba(X[unread])[:, 1]
            scores = 0.5 * p_act + 0.5 * proto_norm[unread]
        else:
            scores = proto_norm[unread] + rng.uniform(0.0, 1e-9, size=unread.size)

        k_take = min(batch_size, unread.size, target_k - len(order))
        top_local = np.argsort(-scores, kind="mergesort")[:k_take]
        chosen = unread[top_local].tolist()
        order.extend(chosen)
        seen.extend(chosen)
        seen_set.update(chosen)

    return np.asarray(order, dtype=int)


def bootstrap_ci(vals: Sequence[float], n_boot: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline diagnostic across CC-BY v1 benchmark.")
    parser.add_argument("--benchmark-dir", type=pathlib.Path, default=pathlib.Path("benchmarks/ccby_v1"))
    parser.add_argument(
        "--cache-file",
        type=pathlib.Path,
        default=pathlib.Path("data/ccby_v1_cache/pubmed_records.json"),
    )
    parser.add_argument(
        "--output-json",
        type=pathlib.Path,
        default=pathlib.Path("benchmarks/ccby_v1/baseline_diagnostic_summary.json"),
    )
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--rates", type=float, nargs="+", default=[0.05, 0.10])
    parser.add_argument("--fixed-ks", type=int, nargs="+", default=[25, 50, 100])
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument(
        "--include-untouched-test",
        action="store_true",
        help="Include eval_split=='test_2026_untouched' reviews (off by default to prevent peeking on held-out 2026 Test).",
    )
    args = parser.parse_args()

    manifest = load_benchmark_manifest(args.benchmark_dir / "manifest.json")
    cache = json.loads(args.cache_file.read_text(encoding="utf-8"))
    active_reviews = [
        rev
        for rev in manifest["reviews"]
        if args.include_untouched_test or rev.get("eval_split") != "test_2026_untouched"
    ]

    print("========================================================================================")
    print(f"CC-BY-4.0 BENCHMARK DIAGNOSTIC ({len(active_reviews)} REVIEWS, {args.n_seeds} SEEDS/REVIEW)")
    print("========================================================================================\n")

    per_review_results: List[dict] = []

    for rev in active_reviews:
        rid = rev["review_id"]
        axis = rev["primary_subgroup_axis"]
        pool_pmids = load_pool_pmids(args.benchmark_dir / rev["pool_pmids_file"])
        pool_idx = {p: i for i, p in enumerate(pool_pmids)}
        n = len(pool_pmids)

        texts = []
        n_missing = 0
        n_with_abs = 0
        for p in pool_pmids:
            rec = cache.get(p)
            if rec:
                t_str = (rec.get("title") or "").strip()
                a_str = (rec.get("abstract") or "").strip()
                if a_str:
                    n_with_abs += 1
                texts.append(f"{t_str} {a_str}")
            else:
                texts.append("")
                n_missing += 1

        y = np.zeros(n, dtype=int)
        dom_candidates = collections.defaultdict(list)
        for tr in rev["trials"]:
            g = tr["subgroups"].get(axis)
            for p in tr.get("pmids", []):
                if p in pool_idx:
                    idx = pool_idx[p]
                    y[idx] = 1
                    if g is not None:
                        dom_candidates[str(g)].append((idx, p))

        counts = rev["subgroup_axes"][axis]["in_pool_trial_counts"]
        dom_group = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        dom_pos = dom_candidates[dom_group]
        neg_indices = np.flatnonzero(y == 0)

        vec = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        X = vec.fit_transform(texts)
        q_vec = vec.transform([_protocol_text(rev)])

        proto_order = run_protocol_tfidf(X, q_vec)
        max_k = min(n, max(int(math.ceil(max(args.rates) * n)), max(args.fixed_ks)) + 5)

        seed_runs = []
        for s in range(args.n_seeds):
            rng = np.random.default_rng(100 + s)
            seed_pos_idx, seed_pos_pmid = dom_pos[s % len(dom_pos)]
            seed_neg_idx = int(rng.choice(neg_indices))
            seed_idxs = [seed_pos_idx, seed_neg_idx]

            res_g = run_greedy_max(
                X, y, budget=max_k, seed_pos=[seed_pos_idx], seed_neg=[seed_neg_idx], batch_size=args.batch_size, seed=s
            )
            ord_h = run_protocol_plus_greedy(
                X, q_vec, y, seed_indices=seed_idxs, budget=max_k, batch_size=args.batch_size, seed=s
            )
            seed_runs.append((seed_pos_pmid, res_g.order, proto_order[:max_k], ord_h))

        rev_entry = {
            "review_id": rid,
            "temporal_split": rev["temporal_split"],
            "eval_split": rev.get("eval_split", ""),
            "pool_size": n,
            "records_retrieved": n - n_missing,
            "records_with_abstract": n_with_abs,
            "records_without_abstract": (n - n_missing) - n_with_abs,
            "in_pool_trials": rev["pool_stats"]["trials_in_pool"],
            "primary_axis": axis,
            "dominant_subgroup": dom_group,
            "in_pool_subgroup_counts": counts,
            "budgets": {},
        }

        budget_specs: List[tuple[str, float, int]] = []
        for rate in args.rates:
            budget_specs.append((f"{int(round(rate * 100))}%", rate, max(1, int(math.floor(rate * n)))))
        for kf in args.fixed_ks:
            if kf < n:
                budget_specs.append((f"K={kf}", (kf + 0.001) / n, kf))

        ge3_groups = sorted(g for g, cnt in counts.items() if cnt >= 3)
        for b_label, b_rate, k_eff in budget_specs:
            b_dict = {"k_screened": k_eff, "methods": {}}
            for mname, m_idx in (("greedy_max", 1), ("protocol_tfidf", 2), ("protocol+greedy", 3)):
                evs = [
                    evaluate_benchmark_order(rev, pool_pmids, sr[m_idx], seed_pmids=[sr[0]], rate=b_rate, axis=axis)
                    for sr in seed_runs
                ]
                sub_keys = sorted(evs[0]["trial_sub_recs"].keys())
                sub_means = {g: round(float(np.mean([e["trial_sub_recs"][g] for e in evs])), 4) for g in sub_keys}
                qual_means = {g: sub_means[g] for g in ge3_groups if g in sub_means}
                worst_g, worst_v = min(qual_means.items(), key=lambda kv: kv[1])
                b_dict["methods"][mname] = {
                    "trial_rec": round(float(np.mean([e["trial_rec"] for e in evs])), 4),
                    "paper_rec": round(float(np.mean([e["paper_rec"] for e in evs])), 4),
                    "sub_ge3": round(float(np.nanmean([e["trial_mean_sub_ge3"] for e in evs])), 4),
                    "worst_ge3_group": worst_g,
                    "worst_ge3_val": round(float(worst_v), 4),
                    "small_missed": round(float(np.mean([e["small_groups_missed"] for e in evs])), 4),
                    "small_total": int(evs[0]["small_groups_total"]),
                    "sub_means": sub_means,
                }
            rev_entry["budgets"][b_label] = b_dict

        # Primary unknown-budget composite: average over K=25, 50, 100
        k_avail = [f"K={k}" for k in args.fixed_ks if f"K={k}" in rev_entry["budgets"]]
        rev_entry["budgets"]["K_avg_25_50_100"] = {"k_screened": None, "methods": {}}
        for mname in ("greedy_max", "protocol_tfidf", "protocol+greedy"):
            rev_entry["budgets"]["K_avg_25_50_100"]["methods"][mname] = {
                "trial_rec": round(float(np.mean([rev_entry["budgets"][k]["methods"][mname]["trial_rec"] for k in k_avail])), 4),
                "sub_ge3": round(float(np.mean([rev_entry["budgets"][k]["methods"][mname]["sub_ge3"] for k in k_avail])), 4),
                "worst_ge3_val": round(float(np.mean([rev_entry["budgets"][k]["methods"][mname]["worst_ge3_val"] for k in k_avail])), 4),
            }

        per_review_results.append(rev_entry)
        g5 = rev_entry["budgets"]["5%"]["methods"]["greedy_max"]
        h5 = rev_entry["budgets"]["5%"]["methods"]["protocol+greedy"]
        g10 = rev_entry["budgets"]["10%"]["methods"]["greedy_max"]
        h10 = rev_entry["budgets"]["10%"]["methods"]["protocol+greedy"]
        print(
            f"{rid:22s} ({rev['temporal_split'][:4]}, N={n:4d}, T={rev_entry['in_pool_trials']:2d}) | "
            f"5% greedy: tr={g5['trial_rec']:5.1%} sub={g5['sub_ge3']:5.1%} w>=3={g5['worst_ge3_val']:4.0%} | "
            f"5% p+g: sub={h5['sub_ge3']:5.1%} | "
            f"10% greedy: tr={g10['trial_rec']:5.1%} sub={g10['sub_ge3']:5.1%} w>=3={g10['worst_ge3_val']:4.0%} | "
            f"10% p+g: sub={h10['sub_ge3']:5.1%}"
        )

    # Aggregate summary with bootstrap 95% CIs across all 20 reviews + splits
    print("\n========================================================================================")
    print("AGGREGATE PAIRED SUMMARY ACROSS ALL 20 REVIEWS (MEAN & 95% BOOTSTRAP CI)")
    print("========================================================================================")
    aggregates: Dict[str, dict] = {}
    for b_label in ["K_avg_25_50_100", "5%", "10%", "K=25", "K=50", "K=100"]:
        aggregates[b_label] = {}
        print(f"\n--- Budget: {b_label} ---")
        for split_name in ("all", "pre_cutoff", "post_cutoff", "dev_6_probed", "test_14_unseen_by_llm"):
            sub_revs = [
                r for r in per_review_results
                if b_label in r["budgets"]
                and (
                    split_name == "all"
                    or r["temporal_split"] == split_name
                    or r["eval_split"] == split_name
                )
            ]
            if not sub_revs:
                continue
            aggregates[b_label][split_name] = {"n_reviews": len(sub_revs), "methods": {}}
            for mname in ("greedy_max", "protocol_tfidf", "protocol+greedy"):
                tr_m, tr_lo, tr_hi = bootstrap_ci([r["budgets"][b_label]["methods"][mname]["trial_rec"] for r in sub_revs])
                sg_m, sg_lo, sg_hi = bootstrap_ci([r["budgets"][b_label]["methods"][mname]["sub_ge3"] for r in sub_revs])
                ws_m, ws_lo, ws_hi = bootstrap_ci([r["budgets"][b_label]["methods"][mname]["worst_ge3_val"] for r in sub_revs])
                n_severe = sum(1 for r in sub_revs if r["budgets"][b_label]["methods"][mname]["worst_ge3_val"] < 0.25)
                aggregates[b_label][split_name]["methods"][mname] = {
                    "trial_rec": [round(tr_m, 4), round(tr_lo, 4), round(tr_hi, 4)],
                    "sub_ge3": [round(sg_m, 4), round(sg_lo, 4), round(sg_hi, 4)],
                    "worst_ge3_val": [round(ws_m, 4), round(ws_lo, 4), round(ws_hi, 4)],
                    "n_reviews_worst_ge3_lt_25pct": n_severe,
                }
                if split_name == "all" or mname == "greedy_max":
                    print(
                        f"  [{split_name:21s} n={len(sub_revs):2d}] {mname:16s} | "
                        f"trial={tr_m:5.1%} [{tr_lo:5.1%},{tr_hi:5.1%}] | "
                        f"sub_ge3={sg_m:5.1%} [{sg_lo:5.1%},{sg_hi:5.1%}] | "
                        f"worst_ge3={ws_m:5.1%} (worst_ge3<25% in {n_severe}/{len(sub_revs)})"
                    )

    payload = {
        "benchmark_name": manifest["benchmark_name"],
        "n_reviews": len(per_review_results),
        "n_seeds": args.n_seeds,
        "batch_size": args.batch_size,
        "aggregates": aggregates,
        "per_review": per_review_results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved summary JSON -> {args.output_json}")


if __name__ == "__main__":
    main()
