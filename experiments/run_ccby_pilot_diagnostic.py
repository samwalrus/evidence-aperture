"""Baseline diagnostic on the 4-review strictly CC-BY-4.0 pilot benchmark.

Measures benchmark difficulty and real clinical-subgroup blind spots BEFORE any
diversity/interleaving tuning, comparing:
  1. `greedy_max`: standard active-learning TF-IDF logistic regression (seeded with 1
     relevant trial from the dominant subgroup, averaged over 10 seeds).
  2. `protocol_tfidf`: zero-shot ranking by TF-IDF cosine similarity to the review's
     pre-specified CC-BY protocol PICO criteria (zero labeled seeds).
  3. `protocol_plus_greedy`: active TF-IDF logistic regression initialized with
     pseudo-positive protocol text plus 1 seed paper (averaged over 10 seeds).

Reports post-seed trial-level overall recall, mean subgroup recall (>=3 trials),
worst subgroup recall, missed small subgroups (1-2 trials), paper-vs-trial gap, and
(when study-level 2x2 data are available) DerSimonian-Laird random-effects
"share of information found" and pooled-effect shift.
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
    """Zero-shot ranking by cosine similarity to protocol PICO text (L2-normalized TF-IDF)."""
    scores = (X @ q_vec.T).toarray().ravel()
    # Deterministic tie-break by index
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
    """Hybrid: rank unread records by 0.5 * active logistic probability + 0.5 * protocol similarity."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline diagnostic on CC-BY pilot v1.")
    parser.add_argument("--benchmark-dir", type=pathlib.Path, default=pathlib.Path("benchmarks/ccby_pilot_v1"))
    parser.add_argument(
        "--cache-file",
        type=pathlib.Path,
        default=pathlib.Path("data/ccby_pilot_cache/pubmed_records.json"),
    )
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--rates", type=float, nargs="+", default=[0.05, 0.10])
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args()

    manifest = load_benchmark_manifest(args.benchmark_dir / "manifest.json")
    cache = json.loads(args.cache_file.read_text(encoding="utf-8"))

    print("================================================================================")
    print("CC-BY-4.0 PILOT BENCHMARK v1 — BASELINE BLIND-SPOT DIAGNOSTIC")
    print(f"Seeds per review: {args.n_seeds} (1 dominant-subgroup positive + 1 random negative)")
    print("================================================================================\n")

    summary_rows = []

    for rev in manifest["reviews"]:
        rid = rev["review_id"]
        axis = rev["primary_subgroup_axis"]
        pool_pmids = load_pool_pmids(args.benchmark_dir / rev["pool_pmids_file"])
        pool_idx = {p: i for i, p in enumerate(pool_pmids)}
        n = len(pool_pmids)

        # Build text corpus & binary relevance vector over in-pool included papers
        texts = []
        n_missing_txt = 0
        for p in pool_pmids:
            rec = cache.get(p)
            if rec:
                texts.append(f"{rec.get('title', '')} {rec.get('abstract', '')}")
            else:
                texts.append("")
                n_missing_txt += 1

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

        # Dominant subgroup by distinct in-pool trial count
        counts = rev["subgroup_axes"][axis]["in_pool_trial_counts"]
        dom_group = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        dom_pos = dom_candidates[dom_group]
        neg_indices = np.flatnonzero(y == 0)

        vec = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        X = vec.fit_transform(texts)
        q_vec = vec.transform([_protocol_text(rev)])

        print(f"### {rid} ({rev['journal']}, {rev['pub_date']}, split={rev['temporal_split']}) ###")
        print(
            f"  Pool N={n} (cached text={n - n_missing_txt}/{n}) | Included papers={int(y.sum())} "
            f"| In-pool trials={rev['pool_stats']['pubmed_pool_recovered_trials']} "
            f"| Axis='{axis}' (dominant='{dom_group}'): {counts}"
        )

        # Zero-shot protocol order (deterministic)
        proto_order = run_protocol_tfidf(X, q_vec)
        max_k = min(n, int(math.ceil(max(args.rates) * n)) + 5)

        # Precompute orders per seed once, then evaluate at each requested budget rate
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

        for rate in args.rates:
            per_method: Dict[str, List[dict]] = collections.defaultdict(list)
            for seed_pos_pmid, ord_g, ord_p, ord_h in seed_runs:
                per_method["greedy_max"].append(
                    evaluate_benchmark_order(rev, pool_pmids, ord_g, seed_pmids=[seed_pos_pmid], rate=rate, axis=axis)
                )
                per_method["protocol_tfidf"].append(
                    evaluate_benchmark_order(rev, pool_pmids, ord_p, seed_pmids=[seed_pos_pmid], rate=rate, axis=axis)
                )
                per_method["protocol+greedy"].append(
                    evaluate_benchmark_order(rev, pool_pmids, ord_h, seed_pmids=[seed_pos_pmid], rate=rate, axis=axis)
                )

            k_scr = max(1, int(math.floor(rate * n)))
            print(f"  Budget {int(round(rate * 100))}% (K={k_scr} records):")
            for mname in ("greedy_max", "protocol_tfidf", "protocol+greedy"):
                evs = per_method[mname]
                tr_rec = float(np.mean([e["trial_rec"] for e in evs]))
                pa_rec = float(np.mean([e["paper_rec"] for e in evs]))
                sub_ge3 = float(np.nanmean([e["trial_mean_sub_ge3"] for e in evs]))
                sub_keys = sorted(evs[0]["trial_sub_recs"].keys())
                sub_means = {g: float(np.mean([e["trial_sub_recs"][g] for e in evs])) for g in sub_keys}
                worst_g, worst_v = min(sub_means.items(), key=lambda kv: kv[1])
                sm_tot = evs[0]["small_groups_total"]
                sm_miss = float(np.mean([e["small_groups_missed"] for e in evs]))
                extra = ""
                if evs[0]["synthesis"]["available"]:
                    info = float(np.mean([e["synthesis"]["info_share_re_overall"] for e in evs]))
                    rr_full = math.exp(evs[0]["synthesis"]["pooled_re_full"])
                    rr_fnd = float(np.nanmean([math.exp(e["synthesis"]["pooled_re_found"]) for e in evs]))
                    extra = f" | RE_info={info:.1%}, RR={rr_fnd:.3f} (full {rr_full:.3f})"
                print(
                    f"    {mname:16s} | trial_rec={tr_rec:5.1%} (paper={pa_rec:5.1%}) | "
                    f"sub_ge3={sub_ge3:5.1%} | worst={worst_g}:{worst_v:4.1%} | "
                    f"small_missed={sm_miss:.2f}/{sm_tot}{extra}"
                )
                if mname in ("greedy_max", "protocol+greedy"):
                    sub_str = ", ".join(f"{g}={v:.0%}" for g, v in sub_means.items())
                    print(f"      per-subgroup: {sub_str}")
                summary_rows.append(
                    {
                        "review_id": rid,
                        "rate": rate,
                        "method": mname,
                        "trial_rec": tr_rec,
                        "paper_rec": pa_rec,
                        "sub_ge3": sub_ge3,
                        "worst_group": worst_g,
                        "worst_val": worst_v,
                        "sub_means": sub_means,
                        "small_missed": sm_miss,
                        "small_total": sm_tot,
                    }
                )
        # Secondary subgroup axis check if present (at 5% & 10% for greedy_max and protocol+greedy)
        for sec_axis in sorted(rev["subgroup_axes"].keys()):
            if sec_axis == axis:
                continue
            print(f"  [Secondary axis '{sec_axis}']: {rev['subgroup_axes'][sec_axis]['in_pool_trial_counts']}")
            for rate in args.rates:
                for m_idx, mname in ((1, "greedy_max"), (3, "protocol+greedy")):
                    evs = [
                        evaluate_benchmark_order(rev, pool_pmids, sr[m_idx], seed_pmids=[sr[0]], rate=rate, axis=sec_axis)
                        for sr in seed_runs
                    ]
                    sub_keys = sorted(evs[0]["trial_sub_recs"].keys())
                    sub_means = {g: float(np.mean([e["trial_sub_recs"][g] for e in evs])) for g in sub_keys}
                    sub_str = ", ".join(f"{g}={v:.0%}" for g, v in sub_means.items())
                    print(f"    {int(round(rate*100)):2d}% {mname:16s}: {sub_str}")
        print()

    # Cross-review macro averages
    print("=== MACRO AVERAGE ACROSS ALL 4 CC-BY PILOT REVIEWS ===")
    for rate in args.rates:
        print(f"  Budget {int(round(rate * 100))}%:")
        for mname in ("greedy_max", "protocol_tfidf", "protocol+greedy"):
            rows = [r for r in summary_rows if r["rate"] == rate and r["method"] == mname]
            print(
                f"    {mname:16s} | trial_rec={np.mean([r['trial_rec'] for r in rows]):5.1%} | "
                f"sub_ge3={np.mean([r['sub_ge3'] for r in rows]):5.1%} | "
                f"worst_sub={np.mean([r['worst_val'] for r in rows]):5.1%} | "
                f"small_missed_sum={sum(r['small_missed'] for r in rows):.2f}/{sum(r['small_total'] for r in rows)}"
            )


if __name__ == "__main__":
    main()
