"""Document-DSSD & Subgroup Discovery Comparative Study on Realistic Synthetic & Dev-6 Real Reviews.

Compares standard and adapted Subgroup Discovery algorithms for fixed-budget rapid reviews:
  - Stage-1 ranker alone (no subgroups)
  - Embedding / TF-IDF spherical k-means clustering inside plausible pool (`embed_kmeans`)
  - Naive round-robin over ALL propositionalized attributes (`naive_all_attrs`)
  - Standard Top-k Beam Search SD (`beam_sd`, WRAcc — no diversity) + round-robin
  - CN2-SD weighted covering (`cn2_sd`, Lavrac et al. 2004) + round-robin
  - Original Cover-Based DSSD (`dssd_van_leeuwen`, van Leeuwen & Knobbe 2012) + round-robin
  - Document-Adapted DSSD (`dssd_document_aperture`) + `round_robin`, `yield_throttled`,
    and `aperture_bounded` interleaving
  - Upper-bound reference: `oracle_axis` round-robin over ground-truth subgroups (never seen by blind methods)

Strictly enforces ZERO peeking on `ccby_v1` Test reviews (`eval_split == "dev_6_probed"` only).
Supports both Track A (`tfidf_concepts`, zero-LLM) and Track B (`llm_clinical`, 9-column
universal PICOS-R clinical table extracted by a distinct local model family).
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from evidence_aperture.benchmark import (
    evaluate_benchmark_order,
    load_benchmark_manifest,
    load_pool_pmids,
)
from evidence_aperture.dssd import (
    Condition,
    Subgroup,
    active_dssd_screen,
    beam_sd,
    cn2_sd,
    dssd_document_aperture,
    dssd_van_leeuwen,
    embedding_cluster_subgroups,
    extract_atomic_selectors,
    interleave_subgroups,
)
from evidence_aperture.propositionalize import (
    canonicalize_clinical_table,
    propositionalize_tfidf_concepts,
)


def _eval_order_summary(rev: dict, pool_pmids: List[str], order: List[int]) -> dict:
    axis = rev["primary_subgroup_axis"]
    in_counts = rev["subgroup_axes"][axis]["in_pool_trial_counts"]
    ge3 = sorted(g for g, c in in_counts.items() if c >= 3)
    budgets = {}
    for kf in (25, 50, 100):
        ev = evaluate_benchmark_order(
            rev, pool_pmids, order, seed_pmids=[], rate=(kf + 0.001) / len(pool_pmids), axis=axis, min_trials_primary=3
        )
        sub_recs = ev["trial_sub_recs"]
        worst_g, worst_v = min(((g, sub_recs[g]) for g in ge3 if g in sub_recs), key=lambda kv: kv[1])
        entry = {
            "trial_rec": round(float(ev["trial_rec"]), 4),
            "sub_ge3": round(float(ev["trial_mean_sub_ge3"]), 4),
            "worst_ge3_group": worst_g,
            "worst_ge3_val": round(float(worst_v), 4),
            "small_missed": int(ev["small_groups_missed"]),
            "sub_recs": {g: round(float(v), 4) for g, v in sorted(sub_recs.items())},
        }
        if ev["synthesis"]["available"]:
            entry["abs_effect_error"] = round(float(ev["synthesis"]["abs_effect_error"]), 4)
            entry["info_share_re"] = round(float(ev["synthesis"]["info_share_re_overall"]), 4)
        budgets[f"K={kf}"] = entry

    return {
        "avgK_sub_ge3": round(float(np.mean([budgets[k]["sub_ge3"] for k in ("K=25", "K=50", "K=100")])), 4),
        "avgK_trial_rec": round(float(np.mean([budgets[k]["trial_rec"] for k in ("K=25", "K=50", "K=100")])), 4),
        "budgets": budgets,
    }


def _oracle_subgroups(rev: dict, pool_pmids: List[str], scores: np.ndarray) -> List[Subgroup]:
    """Upper-bound reference: turn-taking using the benchmark's true hidden axis (relevant items only)."""
    axis = rev["primary_subgroup_axis"]
    pmid_to_idx = {p: i for i, p in enumerate(pool_pmids)}
    by_g: Dict[str, List[int]] = {}
    for tr in rev["trials"]:
        if not tr["in_pubmed_pool"]:
            continue
        g = tr["subgroups"][axis]
        for p in tr["in_pool_pmids"]:
            if p in pmid_to_idx:
                by_g.setdefault(g, []).append(pmid_to_idx[p])
    sgs = []
    n = len(pool_pmids)
    for g, idxs in sorted(by_g.items()):
        m = np.zeros(n, dtype=bool)
        m[idxs] = True
        sgs.append(Subgroup((Condition(axis, g),), m, 1.0, int(m.sum()), float(scores[m].mean())))
    return sgs


def _load_stage1_scores(
    bdir: pathlib.Path,
    rev: dict,
    pool_pmids: List[str],
    scores_dir: Optional[pathlib.Path],
    records: Dict[str, dict],
) -> np.ndarray:
    """Load precomputed Stage-1 score map, or compute MedCPT/TF-IDF fallback if none provided."""
    rid = rev["review_id"]
    if scores_dir is not None:
        p = scores_dir / f"{rid}.scores.json.gz"
        if p.exists():
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                sc_map = json.load(fh)["scores"]
            return np.array([float(sc_map[pid]) for pid in pool_pmids], dtype=float)
    # Fallback: protocol TF-IDF cosine similarity
    proto = rev["protocol"]
    query = (
        f"{rev['title']} {proto.get('population', '')} {proto.get('intervention', '')} "
        f"{proto.get('comparator', '')} {proto.get('outcome', '')} {proto.get('study_design', '')}"
    )
    docs = [f"{records[pid]['title']}. {records[pid]['abstract']}" for pid in pool_pmids]
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words="english")
    mat = vec.fit_transform([query] + docs)
    return (mat[1:] @ mat[0:1].T).toarray().ravel()


def run_study_on_review(
    rev: dict,
    pool_pmids: List[str],
    records: Dict[str, dict],
    scores: np.ndarray,
    *,
    prop_mode: str = "tfidf_concepts",
    clinical_table: Optional[pd.DataFrame] = None,
    k_subgroups: int = 6,
    plausible_top_m: int = 120,
) -> dict:
    n = len(pool_pmids)
    pos_set = {str(p) for tr in rev["trials"] if tr["in_pubmed_pool"] for p in tr["in_pool_pmids"]}
    labels = np.array([1 if p in pos_set else 0 for p in pool_pmids], dtype=int)

    # Deterministic slight jitter on exact ties averaged over 10 tie-breaks for Stage-1 alone
    # and fixed seed=42 for deterministic subgroup interleaving
    rng = np.random.default_rng(42)
    scores_j = scores + rng.uniform(0.0, 1e-6, size=n)

    m_plaus = min(n, max(60, plausible_top_m))
    plaus_idx = np.argsort(-scores_j)[:m_plaus]
    rec_list = [records.get(p, {"title": "", "abstract": ""}) for p in pool_pmids]

    if prop_mode == "tfidf_concepts":
        df_attr = propositionalize_tfidf_concepts(
            rec_list, plausible_indices=plaus_idx, max_concepts=60, min_df=3, max_df_frac=0.55
        )
    elif prop_mode == "llm_clinical":
        assert clinical_table is not None and len(clinical_table) == n
        df_attr = clinical_table.reset_index(drop=True)
    elif prop_mode == "hybrid_clinical_tfidf":
        assert clinical_table is not None and len(clinical_table) == n
        df_tf = propositionalize_tfidf_concepts(
            rec_list, plausible_indices=plaus_idx, max_concepts=30, min_df=3, max_df_frac=0.55
        )
        df_attr = pd.concat([clinical_table.reset_index(drop=True), df_tf.reset_index(drop=True)], axis=1)
    else:
        raise ValueError(f"Unknown prop_mode '{prop_mode}'")

    # Normalize scores to [0, 1] target for tabular SD/DSSD
    s_min, s_max = float(scores.min()), float(scores.max())
    y_hat = (scores - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)

    # Compute dense TF-IDF document representation for embedding k-means baseline
    texts = [f"{r.get('title', '')}. {r.get('abstract', '')}" for r in rec_list]
    X_tfidf = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), stop_words="english").fit_transform(texts).toarray()

    # 1. Stage-1 alone (averaged over 20 tie-breaks so ties are evaluated fairly)
    s1_evals = []
    for tseed in range(20):
        trng = np.random.default_rng(42 + tseed)
        ord_s1 = list(np.argsort(-(scores + trng.uniform(0.0, 1e-5, size=n))))
        s1_evals.append(_eval_order_summary(rev, pool_pmids, ord_s1))
    stage1_summary = {
        "avgK_sub_ge3": round(float(np.mean([e["avgK_sub_ge3"] for e in s1_evals])), 4),
        "avgK_trial_rec": round(float(np.mean([e["avgK_trial_rec"] for e in s1_evals])), 4),
        "budgets": {
            bk: {
                "trial_rec": round(float(np.mean([e["budgets"][bk]["trial_rec"] for e in s1_evals])), 4),
                "sub_ge3": round(float(np.mean([e["budgets"][bk]["sub_ge3"] for e in s1_evals])), 4),
                "worst_ge3_val": round(float(np.mean([e["budgets"][bk]["worst_ge3_val"] for e in s1_evals])), 4),
                "worst_ge3_group": s1_evals[0]["budgets"][bk]["worst_ge3_group"],
                "small_missed": round(float(np.mean([e["budgets"][bk]["small_missed"] for e in s1_evals])), 4),
                **(
                    {"abs_effect_error": round(float(np.mean([e["budgets"][bk]["abs_effect_error"] for e in s1_evals])), 4)}
                    if "abs_effect_error" in s1_evals[0]["budgets"][bk]
                    else {}
                ),
            }
            for bk in ("K=25", "K=50", "K=100")
        },
    }

    # 1b. Equalized online active-feedback suite (every method shares the EXACT same
    # Stage-1 + logistic-regression relevance estimator p_t over X_tfidf + clinical one-hot!)
    X_attr = pd.get_dummies(df_attr, dummy_na=False).to_numpy(dtype=float)
    X_joint = np.hstack([X_tfidf, 0.35 * X_attr]) if X_attr.shape[1] > 0 else X_tfidf
    active_results: Dict[str, dict] = {}
    active_last_rules: Dict[str, List[str]] = {}
    for astrat in (
        "active_greedy",
        "active_beam_sd",
        "active_cn2_sd",
        "active_dssd_van_leeuwen",
        "active_dssd_doc_aperture",
    ):
        a_ord, a_sgs = active_dssd_screen(
            df_attr,
            X_joint,
            scores,
            labels,
            strategy=astrat,
            k_subgroups=k_subgroups,
            refresh_every=10,
            plausible_top_m=m_plaus,
            budget_limit=min(n, 150),
        )
        # Pad remaining indices by Stage-1 score if n > 150 (all eval budgets are <= 100)
        if len(a_ord) < n:
            seen_set = set(a_ord)
            a_ord = a_ord + [int(i) for i in np.argsort(-scores_j) if int(i) not in seen_set]
        active_results[astrat] = _eval_order_summary(rev, pool_pmids, a_ord)
        if a_sgs:
            active_last_rules[astrat] = [
                f"{g.description} (sup={g.support}, mean_p={g.mean_target:.2f})" for g in a_sgs
            ]

    # 2. Discover subgroups with each static SD / non-SD algorithm
    sgs_kmeans = embedding_cluster_subgroups(X_tfidf, scores_j, k=k_subgroups, plausible_top_m=m_plaus)

    # Naive all raw atomic selectors inside plausible pool (no DSSD filtering!)
    raw_sels = extract_atomic_selectors(df_attr.iloc[plaus_idx], min_support=3, max_support_frac=0.60)
    sgs_naive: List[Subgroup] = []
    for cond, _ in raw_sels:
        series = df_attr[cond.attribute]
        if pd.api.types.is_bool_dtype(series) or (
            pd.api.types.is_numeric_dtype(series) and set(series.dropna().unique()).issubset({0, 1, 0.0, 1.0})
        ):
            fm = series.fillna(0).to_numpy(dtype=float) > 0.5
        else:
            fm = series.fillna("unknown").astype(str).str.strip().to_numpy() == cond.value
        if int(fm.sum()) >= 3:
            sgs_naive.append(Subgroup((cond,), fm, float(y_hat[fm].mean()), int(fm.sum()), float(y_hat[fm].mean())))

    sgs_beam = beam_sd(df_attr, y_hat, k=k_subgroups, max_depth=2, min_support=3, metric="wracc")
    sgs_cn2 = cn2_sd(df_attr, y_hat, k=k_subgroups, max_depth=2, min_support=3, metric="zscore", weight_scheme="multiplicative", gamma=0.3)
    sgs_dssd_orig = dssd_van_leeuwen(df_attr, y_hat, k=k_subgroups, max_depth=2, min_support=3, metric="zscore", alpha=0.3)
    # Adaptive plausibility floor: NEVER interleave clearly-irrelevant papers ahead of high-scoring ones!
    # Interleave strictly among records within the plausible score band (top_m AND >= 70% of max score,
    # or >= 0.70 on 0..1 normalized scale when scores are on a 0..100 rubric).
    top_cut = float(np.sort(scores)[::-1][min(n - 1, m_plaus - 1)])
    p_cut_norm = (top_cut - s_min) / (s_max - s_min) if s_max > s_min else 0.0
    plaus_ratio = max(0.70, p_cut_norm) if s_max > 1.5 else max(0.50, p_cut_norm)
    # Restrict plausible mask to records that actually clear the plausibility floor (at least 30 records)
    n_above_floor = int(np.sum(((scores - s_min) / max(s_max - s_min, 1e-9)) >= plaus_ratio))
    eff_plaus_m = max(30, min(m_plaus, n_above_floor))

    sgs_dssd_doc = dssd_document_aperture(
        df_attr,
        scores_j,
        k=k_subgroups,
        plausible_top_m=eff_plaus_m,
        max_depth=2,
        min_support=3,
        max_support_frac=0.55,
        size_exponent=0.4,
        alpha=0.25,
    )
    sgs_oracle = _oracle_subgroups(rev, pool_pmids, scores_j)

    methods: Dict[str, dict] = {"stage1_alone": stage1_summary}
    discovered_rules: Dict[str, List[str]] = dict(active_last_rules)

    specs = [
        ("embed_kmeans_rr", sgs_kmeans, "round_robin", None, plaus_ratio),
        ("naive_all_attrs_rr", sgs_naive, "round_robin", None, plaus_ratio),
        ("beam_sd_wracc_rr", sgs_beam, "round_robin", None, plaus_ratio),
        ("cn2_sd_zscore_rr", sgs_cn2, "round_robin", None, plaus_ratio),
        ("dssd_van_leeuwen_rr", sgs_dssd_orig, "round_robin", None, plaus_ratio),
        ("dssd_doc_aperture_rr", sgs_dssd_doc, "round_robin", None, plaus_ratio),
    ]
    for mname, sgs, imode, ilab, msr in specs:
        ord_m = interleave_subgroups(sgs, scores_j, mode=imode, labels=ilab, min_score_ratio=msr)
        methods[mname] = _eval_order_summary(rev, pool_pmids, ord_m)
        if mname in {"beam_sd_wracc_rr", "cn2_sd_zscore_rr", "dssd_van_leeuwen_rr", "dssd_doc_aperture_rr"}:
            discovered_rules[mname] = [
                f"{g.description} (sup={g.support}, mean_p={g.mean_target:.2f})" for g in sgs
            ]
    # Add equalized active-feedback methods
    for astrat, ares in active_results.items():
        methods[astrat] = ares
    # Add oracle upper bound
    ord_or = interleave_subgroups(sgs_oracle, scores_j, mode="round_robin", min_score_ratio=0.0)
    methods["oracle_axis_rr"] = _eval_order_summary(rev, pool_pmids, ord_or)

    return {
        "review_id": rev["review_id"],
        "prop_mode": prop_mode,
        "n_pool": n,
        "n_plausible": m_plaus,
        "n_attr_cols": len(df_attr.columns),
        "methods": methods,
        "discovered_rules": discovered_rules,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Document-DSSD comparative study on synthetic or Dev-6 reviews.")
    parser.add_argument("--benchmark-dir", type=pathlib.Path, required=True)
    parser.add_argument("--records-cache", type=pathlib.Path, default=None, help="Shared pubmed_records.json (for ccby_v1).")
    parser.add_argument("--scores-dir", type=pathlib.Path, default=None, help="Directory of Stage-1 <rid>.scores.json.gz files.")
    parser.add_argument("--clinical-tables-dir", type=pathlib.Path, default=None, help="Directory of LLM-extracted <rid>.clinical.json.gz tables.")
    parser.add_argument("--prop-mode", choices=["tfidf_concepts", "llm_clinical", "hybrid_clinical_tfidf"], default="tfidf_concepts")
    parser.add_argument("--k-subgroups", type=int, default=6)
    parser.add_argument("--plausible-top-m", type=int, default=120)
    parser.add_argument("--output-json", type=pathlib.Path, required=True)
    args = parser.parse_args()

    bdir = args.benchmark_dir
    manifest = load_benchmark_manifest(bdir / "manifest.json")
    reviews = manifest["reviews"]
    # Strict zero-Test-peeking guard on ccby_v1!
    if "ccby" in manifest.get("benchmark_name", "").lower() or any(r.get("eval_split") == "dev_6_probed" for r in reviews):
        reviews = [r for r in reviews if r.get("eval_split") == "dev_6_probed"]
        assert len(reviews) == 6, "Expected exactly 6 dev_6_probed reviews."

    shared_cache = json.loads(args.records_cache.read_text(encoding="utf-8")) if args.records_cache else None

    per_review: Dict[str, dict] = {}
    for rev in reviews:
        rid = rev["review_id"]
        pool = load_pool_pmids(bdir / rev["pool_pmids_file"])
        if shared_cache is not None:
            records = shared_cache
        else:
            with gzip.open(bdir / rev["records_file"], "rt", encoding="utf-8") as fh:
                records = json.load(fh)

        scores = _load_stage1_scores(bdir, rev, pool, args.scores_dir, records)
        clin_df = None
        if args.prop_mode in {"llm_clinical", "hybrid_clinical_tfidf"}:
            assert args.clinical_tables_dir is not None, "--clinical-tables-dir required for llm_clinical mode"
            with gzip.open(args.clinical_tables_dir / f"{rid}.clinical.json.gz", "rt", encoding="utf-8") as fh:
                raw_map = json.load(fh)["rows"]
            clin_df = canonicalize_clinical_table([raw_map.get(p, {}) for p in pool])

        res = run_study_on_review(
            rev,
            pool,
            records,
            scores,
            prop_mode=args.prop_mode,
            clinical_table=clin_df,
            k_subgroups=args.k_subgroups,
            plausible_top_m=args.plausible_top_m,
        )
        per_review[rid] = res

    # Macro table across reviews
    method_names = list(next(iter(per_review.values()))["methods"].keys())
    macro = {}
    print(f"\n=== DOCUMENT-DSSD STUDY: {bdir.name} | prop={args.prop_mode} | N_rev={len(per_review)} ===")
    print(f"{'Method':<24} | {'AvgK Sub':>8} | {'AvgK Tri':>8} | {'K=25 Sub':>8} | {'K=50 Sub':>8} | {'K=100 Sub':>9} | {'K=25 Wst':>8}")
    print("-" * 92)
    for m in method_names:
        avg_s = float(np.mean([per_review[r]["methods"][m]["avgK_sub_ge3"] for r in per_review]))
        avg_t = float(np.mean([per_review[r]["methods"][m]["avgK_trial_rec"] for r in per_review]))
        k25_s = float(np.mean([per_review[r]["methods"][m]["budgets"]["K=25"]["sub_ge3"] for r in per_review]))
        k50_s = float(np.mean([per_review[r]["methods"][m]["budgets"]["K=50"]["sub_ge3"] for r in per_review]))
        k100_s = float(np.mean([per_review[r]["methods"][m]["budgets"]["K=100"]["sub_ge3"] for r in per_review]))
        k25_w = float(np.mean([per_review[r]["methods"][m]["budgets"]["K=25"]["worst_ge3_val"] for r in per_review]))
        macro[m] = {
            "avgK_sub_ge3": round(avg_s, 4),
            "avgK_trial_rec": round(avg_t, 4),
            "K25_sub_ge3": round(k25_s, 4),
            "K50_sub_ge3": round(k50_s, 4),
            "K100_sub_ge3": round(k100_s, 4),
            "K25_worst_ge3": round(k25_w, 4),
        }
        print(f"{m:<24} | {avg_s:>7.1%} | {avg_t:>7.1%} | {k25_s:>7.1%} | {k50_s:>7.1%} | {k100_s:>8.1%} | {k25_w:>7.1%}")

    print("\n--- Sample Discovered Subgroups (dssd_doc_aperture_rr) ---")
    for rid, res in per_review.items():
        print(f"  [{rid}]")
        for rule in res["discovered_rules"]["dssd_doc_aperture_rr"]:
            print(f"    * {rule}")

    out = {
        "benchmark": str(bdir),
        "prop_mode": args.prop_mode,
        "scores_dir": str(args.scores_dir) if args.scores_dir else "protocol_tfidf",
        "k_subgroups": args.k_subgroups,
        "plausible_top_m": args.plausible_top_m,
        "macro": macro,
        "per_review": per_review,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Document-DSSD study -> {args.output_json}")


if __name__ == "__main__":
    main()
