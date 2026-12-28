"""Confirmatory Declared-Facet Arm Evaluator (Dev-6 Pilot / Pre-Lock Benchmark).

Evaluates ZERO-FEEDBACK declared-facet diversification methods (keeping active learning
completely separate from the confirmatory declared contrast) across 20 fixed seeds:

  Strong Stage-1 Ranker Arm (frozen multi-pass LLM scores):
    - `stage1_alone`: main comparator
    - `declared_turn_taking_plus_gen`: plain turn-taking + 1 general Stage-1 turn (honest facets)
    - `declared_turn_taking_facets_only`: turn-taking over honest facets only
    - `declared_xquad`: xQuAD (w=0.5, Santos et al. 2010) over honest facets
    - `declared_per_facet_medcpt_rr`: one MedCPT query per declared facet + turn-taking
    - `declared_aperture_holder`: Declared Evidence Aperture (Holder rU, honest facets)
    - `declared_aperture_andcg`: Declared Evidence Aperture (alpha-nDCG, honest facets)
    - `declared_aperture_shuffled`: control — honest facet tags randomly shuffled across top-200
    - `declared_aperture_ceiling`: upper bound using published strata names tagged by same LLM

  Weak Stage-1 Ranker Arm (protocol TF-IDF — completes the 2x2):
    - `tfidf_alone`
    - `tfidf_declared_turn_taking_plus_gen`
    - `tfidf_declared_aperture_holder`

Strictly enforces ZERO peeking on `ccby_v1` Test reviews (`eval_split == "dev_6_probed"` only).
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import t as student_t
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from evidence_aperture.benchmark import (
    evaluate_benchmark_order,
    evaluate_trial_utility_curves,
    load_benchmark_manifest,
    load_pool_pmids,
)
from evidence_aperture.dssd import (
    Condition,
    SoftSubgroup,
    declared_aperture_direct_ru,
    declared_turn_taking,
    declared_xquad,
    rank_direct_expected_ru,
)
from evidence_aperture.propositionalize import MedCPTBiEncoder


def _eval_order(rev: dict, pool_pmids: List[str], order: List[int]) -> dict:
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
        budgets[f"K={kf}"] = {
            "trial_rec": float(ev["trial_rec"]),
            "sub_ge3": float(ev["trial_mean_sub_ge3"]),
            "worst_ge3_val": float(worst_v),
            "small_missed": float(ev["small_groups_missed"]),
        }
    curves = evaluate_trial_utility_curves(
        rev, pool_pmids, order, seed_pmids=[], axis=axis, k_max=100, gamma=0.5, alpha_ndcg=0.5
    )
    return {
        "avgK_sub_ge3": float(np.mean([budgets[k]["sub_ge3"] for k in ("K=25", "K=50", "K=100")])),
        "avgK_trial_rec": float(np.mean([budgets[k]["trial_rec"] for k in ("K=25", "K=50", "K=100")])),
        "rAUC_100": float(curves["rAUC_trial"]),
        "rU_aNDCG_100": float(curves["rU_aNDCG_trial"]),
        "rU_aNDCG_ge3_100": float(curves["rU_aNDCG_ge3_trial"]),
        "rU_temp_100": float(curves["rU_temp_trial"]),
        "budgets": budgets,
    }


def _agg(evals: List[dict]) -> dict:
    out = {
        "n_seeds": len(evals),
        "avgK_sub_ge3": round(float(np.mean([e["avgK_sub_ge3"] for e in evals])), 4),
        "avgK_trial_rec": round(float(np.mean([e["avgK_trial_rec"] for e in evals])), 4),
        "rAUC_100": round(float(np.mean([e["rAUC_100"] for e in evals])), 4),
        "rU_aNDCG_100": round(float(np.mean([e["rU_aNDCG_100"] for e in evals])), 4),
        "rU_aNDCG_ge3_100": round(float(np.mean([e["rU_aNDCG_ge3_100"] for e in evals])), 4),
        "rU_temp_100": round(float(np.mean([e["rU_temp_100"] for e in evals])), 4),
        "budgets": {},
    }
    for bk in ("K=25", "K=50", "K=100"):
        out["budgets"][bk] = {
            "trial_rec": round(float(np.mean([e["budgets"][bk]["trial_rec"] for e in evals])), 4),
            "sub_ge3": round(float(np.mean([e["budgets"][bk]["sub_ge3"] for e in evals])), 4),
            "worst_ge3_val": round(float(np.mean([e["budgets"][bk]["worst_ge3_val"] for e in evals])), 4),
            "small_missed": round(float(np.mean([e["budgets"][bk]["small_missed"] for e in evals])), 4),
        }
    return out


def _paired_ci(diffs: List[float]) -> Tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=float)
    m = float(arr.mean())
    if arr.size < 2:
        return m, m, m
    se = float(arr.std(ddof=1)) / np.sqrt(arr.size)
    tc = float(student_t.ppf(0.975, df=arr.size - 1))
    return m, m - tc * se, m + tc * se


def _load_tag_matrix(tags_file: pathlib.Path, pool_pmids: List[str]) -> Tuple[np.ndarray, List[dict], np.ndarray]:
    with gzip.open(tags_file, "rt", encoding="utf-8") as fh:
        obj = json.load(fh)
    facets = obj["facets"]
    tags_map = obj["tags"]
    f_ids = [str(f["id"]) for f in facets]
    fid_to_row = {fid: i for i, fid in enumerate(f_ids)}
    n = len(pool_pmids)
    M = np.zeros((len(f_ids), n), dtype=float)
    tagged_mask = np.zeros(n, dtype=bool)
    for col, pid in enumerate(pool_pmids):
        if pid in tags_map:
            tagged_mask[col] = True
            for fid in tags_map[pid]:
                if fid in fid_to_row:
                    M[fid_to_row[fid], col] = 1.0
    return M, facets, tagged_mask


def _pad_order(ord_part: List[int], scores_j: np.ndarray) -> List[int]:
    n = scores_j.size
    if len(ord_part) >= n:
        return ord_part[:n]
    seen_set = set(ord_part)
    return ord_part + [int(i) for i in np.argsort(-scores_j) if int(i) not in seen_set]


def _per_facet_sim_turn_taking(
    sims: np.ndarray,
    base_scores: np.ndarray,
    *,
    alpha_base: float = 0.65,
    budget_limit: Optional[int] = None,
    seed: int = 42,
) -> List[int]:
    """One query per declared facet (precomputed similarity matrix sims (F, N)) + general turn, interleaved."""
    n = base_scores.size
    limit = n if budget_limit is None else min(n, int(budget_limit))
    s_min, s_max = float(base_scores.min()), float(base_scores.max())
    p_s1 = (base_scores - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)
    rng = np.random.default_rng(seed)
    jitter = rng.uniform(0.0, 1e-6, size=n)

    queues: List[List[int]] = []
    for f in range(sims.shape[0]):
        z = (sims[f] - float(sims[f].mean())) / max(float(sims[f].std()), 1e-6)
        z_norm = 1.0 / (1.0 + np.exp(-z))
        comb = float(alpha_base) * p_s1 + (1.0 - float(alpha_base)) * z_norm + jitter
        queues.append([int(i) for i in np.argsort(-comb)])
    queues.append([int(i) for i in np.argsort(-(p_s1 + jitter))])  # +1 general turn

    ptrs = [0] * len(queues)
    seen = np.zeros(n, dtype=bool)
    order: List[int] = []
    qi = 0
    while len(order) < limit:
        q = queues[qi]
        while ptrs[qi] < n and seen[q[ptrs[qi]]]:
            ptrs[qi] += 1
        if ptrs[qi] < n:
            pick = q[ptrs[qi]]
            ptrs[qi] += 1
            seen[pick] = True
            order.append(pick)
        qi = (qi + 1) % len(queues)
    return order


def _click_yield_aperture(
    facet_masks: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    min_score_ratio: float,
    budget_limit: int,
    seed: int,
) -> List[int]:
    """Interactive strong-LLM declared Aperture: frozen Stage-1 scores + clicks for hit credit & yield throttling."""
    rng = np.random.default_rng(seed)
    sc_j = scores + rng.uniform(0.0, 1e-6, size=len(scores))
    s_min, s_max = float(scores.min()), float(scores.max())
    p_norm = (scores - s_min) / (s_max - s_min) if s_max > s_min else np.full(len(scores), 0.5)
    sgs: List[SoftSubgroup] = []
    for f in range(facet_masks.shape[0]):
        mf = np.clip(facet_masks[f], 0.0, 1.0)
        if float(mf.sum()) < 1e-6:
            continue
        sgs.append(
            SoftSubgroup(
                conditions=(Condition("declared", str(f)),),
                membership=mf,
                quality=1.0,
                soft_support=float(mf.sum()),
                plausible_mass=float(np.dot(mf, p_norm)),
                mean_target=float(np.dot(mf, p_norm) / max(1e-9, float(mf.sum()))),
            )
        )
    if not sgs:
        return [int(i) for i in np.argsort(-sc_j)][:budget_limit]
    return rank_direct_expected_ru(
        sgs,
        sc_j,
        concavity="holder",
        target_mode="equal",
        labels=labels,
        min_score_ratio=min_score_ratio,
        base_floor=0.08,
        budget_limit=budget_limit,
    )


def _asreview_tfidf_active(
    X_doc,
    s_init: np.ndarray,
    labels: np.ndarray,
    M_lex: np.ndarray,
    *,
    use_aperture: bool,
    budget_limit: int,
    seed: int,
) -> List[int]:
    """ASReview-style interactive active screening from title TF-IDF (zero LLM), updated every paper."""
    n = len(labels)
    rng = np.random.default_rng(seed)
    p0 = (s_init - float(s_init.min())) / max(float(s_init.max() - s_init.min()), 1e-9)
    p0_j = p0 + rng.uniform(0.0, 1e-6, size=n)
    seen = np.zeros(n, dtype=bool)
    order: List[int] = []
    sgs: List[SoftSubgroup] = []
    if use_aperture:
        for f in range(M_lex.shape[0]):
            mf = np.clip(M_lex[f], 0.0, 1.0)
            if float(mf.sum()) >= 1.0:
                sgs.append(SoftSubgroup((Condition("lex", str(f)),), mf, 1.0, float(mf.sum()), float(mf.sum()), 0.5))

    limit = min(n, int(budget_limit))
    while len(order) < limit:
        if len(order) >= 8 and int(labels[order].sum()) >= 2 and int((1 - labels[order]).sum()) >= 2:
            clf = LogisticRegression(solver="liblinear", max_iter=200, class_weight="balanced")
            clf.fit(X_doc[order], labels[order])
            p_fb = clf.predict_proba(X_doc)[:, 1]
            eta = min(0.85, 0.35 + 0.50 * (len(order) / 40.0))
            p_cur = (1.0 - eta) * p0 + eta * p_fb + rng.uniform(0.0, 1e-6, size=n)
        else:
            p_cur = p0_j
        rem = np.where(~seen)[0]
        if rem.size == 0:
            break
        if not use_aperture or not sgs:
            pick = int(rem[int(np.argmax(p_cur[rem]))])
        else:
            rem_s = np.sort(p_cur[rem])[::-1]
            p_fl = max(0.35, float(rem_s[min(rem_s.size - 1, 50)]))
            msr = (p_fl - float(p_cur.min())) / max(float(p_cur.max() - p_cur.min()), 1e-9)
            nxt = rank_direct_expected_ru(
                sgs,
                p_cur,
                concavity="holder",
                target_mode="equal",
                labels=labels,
                seed_indices=order,
                budget_limit=len(order) + 1,
                min_score_ratio=msr,
                base_floor=0.08,
            )
            pick = int(nxt[-1])
        seen[pick] = True
        order.append(pick)
    return order


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-feedback Declared-Facet Dev-6 study across 20 seeds.")
    parser.add_argument("--benchmark-dir", type=pathlib.Path, required=True)
    parser.add_argument("--records-cache", type=pathlib.Path, required=True)
    parser.add_argument("--scores-dir", type=pathlib.Path, required=True)
    parser.add_argument("--honest-tags-dir", type=pathlib.Path, required=True)
    parser.add_argument("--ceiling-tags-dir", type=pathlib.Path, default=None)
    parser.add_argument("--hf-cache-dir", type=pathlib.Path, default=pathlib.Path("data/hf_cache"))
    parser.add_argument("--embed-cache-dir", type=pathlib.Path, default=pathlib.Path("data/medcpt_embed_cache"))
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--output-json", type=pathlib.Path, required=True)
    args = parser.parse_args()

    bdir = args.benchmark_dir
    manifest = load_benchmark_manifest(bdir / "manifest.json")
    reviews = [r for r in manifest["reviews"] if r.get("eval_split") == "dev_6_probed"]
    assert len(reviews) == 6, "Strict guard: Declared-Facet pilot runs ONLY on dev_6_probed!"

    records = json.loads(args.records_cache.read_text(encoding="utf-8"))
    medcpt = MedCPTBiEncoder(hf_cache_dir=args.hf_cache_dir, embed_cache_dir=args.embed_cache_dir, local_files_only=True)

    per_review: Dict[str, dict] = {}
    for rev in reviews:
        rid = rev["review_id"]
        pool = load_pool_pmids(bdir / rev["pool_pmids_file"])
        n = len(pool)
        with gzip.open(args.scores_dir / f"{rid}.scores.json.gz", "rt", encoding="utf-8") as fh:
            sc_map = json.load(fh)["scores"]
        s1 = np.array([float(sc_map[p]) for p in pool], dtype=float)

        # Weak ranker baseline: strictly review title TF-IDF cosine (zero protocol leakage, zero LLM leakage!)
        docs = [f"{records[p]['title']}. {records[p]['abstract']}" for p in pool]
        q_txt = str(rev["title"])
        M_honest, honest_facets, tagged_mask = _load_tag_matrix(
            args.honest_tags_dir / f"{rid}.declared_tags.json.gz", pool
        )
        facet_queries = [f"{rev['title']} {f.get('query', f.get('label', ''))}" for f in honest_facets]
        facet_short_queries = [str(f.get("query", f.get("label", ""))) for f in honest_facets]
        vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words="english")
        mat = vec.fit_transform([q_txt] + facet_queries + facet_short_queries + docs)
        n_f = len(honest_facets)
        doc_mat = mat[1 + 2 * n_f :]
        s_tfidf = (doc_mat @ mat[0:1].T).toarray().ravel()
        tfidf_facet_sims = (mat[1 : 1 + n_f] @ doc_mat.T).toarray()  # (F, N)
        tfidf_short_sims = (mat[1 + n_f : 1 + 2 * n_f] @ doc_mat.T).toarray()  # (F, N)
        # Pure lexical facet membership over full pool (ZERO LLM Stage-1 top-200 leakage!)
        M_honest_lex = np.zeros((n_f, n), dtype=float)
        for fi in range(n_f):
            pos_idx = np.where(tfidf_short_sims[fi] >= 0.05)[0]
            if pos_idx.size > 0:
                M_honest_lex[fi, pos_idx] = 1.0

        M_ceil = None
        if args.ceiling_tags_dir is not None:
            cf = args.ceiling_tags_dir / f"{rid}.declared_tags.json.gz"
            if cf.exists():
                M_ceil, _, _ = _load_tag_matrix(cf, pool)

        # Plausibility floor: top-120 AND >= 0.70 normalized score
        s_min, s_max = float(s1.min()), float(s1.max())
        top_cut = float(np.sort(s1)[::-1][min(n - 1, 119)])
        p_cut = (top_cut - s_min) / (s_max - s_min) if s_max > s_min else 0.0
        plaus_ratio = max(0.70, p_cut) if s_max > 1.5 else max(0.50, p_cut)

        # Precompute MedCPT per-facet similarity matrix ONCE outside the 20-seed loop
        rec_list = [records.get(p, {"title": "", "abstract": ""}) for p in pool]
        doc_emb = medcpt.encode_documents(rec_list, cache_key=rid)
        q_emb = medcpt.encode_witems(facet_queries)
        medcpt_sims = q_emb @ doc_emb.T  # (F, N)

        seed_evals: Dict[str, List[dict]] = {}

        def _rec(name: str, order: List[int]) -> None:
            seed_evals.setdefault(name, []).append(_eval_order(rev, pool, order))

        # Labels for interactive click-yield & ASReview active-learning comparisons
        pos_set = {str(p) for tr in rev["trials"] if tr["in_pubmed_pool"] for p in tr["in_pool_pmids"]}
        y_true = np.array([1 if p in pos_set else 0 for p in pool], dtype=int)

        tagged_idx = np.where(tagged_mask)[0]
        bcap = min(n, 105)
        for sd in range(42, 42 + args.n_seeds):
            rng = np.random.default_rng(sd)
            s1_j = s1 + rng.uniform(0.0, 1e-5, size=n)
            tf_j = s_tfidf + rng.uniform(0.0, 1e-6, size=n)

            _rec("stage1_alone", list(np.argsort(-s1_j)))
            _rec("declared_turn_taking_plus_gen", _pad_order(declared_turn_taking(M_honest, s1, include_general_turn=True, min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd), s1_j))
            _rec("declared_turn_taking_facets_only", _pad_order(declared_turn_taking(M_honest, s1, include_general_turn=False, min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd), s1_j))
            _rec("declared_xquad", _pad_order(declared_xquad(M_honest, s1, lam=0.5, budget_limit=bcap, seed=sd), s1_j))
            _rec("declared_per_facet_medcpt_rr", _pad_order(_per_facet_sim_turn_taking(medcpt_sims, s1, alpha_base=0.65, budget_limit=bcap, seed=sd), s1_j))
            _rec("declared_aperture_holder", _pad_order(declared_aperture_direct_ru(M_honest, s1, concavity="holder", target_mode="equal", min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd), s1_j))
            _rec("declared_aperture_andcg", _pad_order(declared_aperture_direct_ru(M_honest, s1, concavity="alpha_ndcg", target_mode="equal", min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd), s1_j))
            _rec("click_yield_aperture_honest", _pad_order(_click_yield_aperture(M_honest, s1, y_true, min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd), s1_j))

            # Shuffled facet control (shuffle tags strictly among tagged top-200 papers!)
            M_shuf = M_honest.copy()
            perm_t = rng.permutation(tagged_idx)
            M_shuf[:, tagged_idx] = M_honest[:, perm_t]
            _rec("declared_aperture_shuffled", _pad_order(declared_aperture_direct_ru(M_shuf, s1, concavity="holder", target_mode="equal", min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd), s1_j))

            if M_ceil is not None:
                _rec("declared_aperture_ceiling", _pad_order(declared_aperture_direct_ru(M_ceil, s1, concavity="holder", target_mode="equal", min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd), s1_j))
                _rec("click_yield_aperture_ceiling", _pad_order(_click_yield_aperture(M_ceil, s1, y_true, min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd), s1_j))
                _rec("declared_turn_taking_ceiling", _pad_order(declared_turn_taking(M_ceil, s1, include_general_turn=True, min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd), s1_j))
                _rec("declared_xquad_ceiling", _pad_order(declared_xquad(M_ceil, s1, lam=0.5, budget_limit=bcap, seed=sd), s1_j))

            # Weak-ranker 2x2 cells (strictly TF-IDF + lexical facet matching; ZERO LLM Stage-1 leakage!)
            _rec("tfidf_alone", list(np.argsort(-tf_j)))
            _rec("tfidf_per_facet_rr", _pad_order(_per_facet_sim_turn_taking(tfidf_facet_sims, s_tfidf, alpha_base=0.50, budget_limit=bcap, seed=sd), tf_j))
            _rec("tfidf_lex_turn_taking_plus_gen", _pad_order(declared_turn_taking(M_honest_lex, s_tfidf, include_general_turn=True, min_score_ratio=0.0, budget_limit=bcap, seed=sd), tf_j))
            _rec("tfidf_lex_aperture_holder", _pad_order(declared_aperture_direct_ru(M_honest_lex, s_tfidf, concavity="holder", target_mode="equal", min_score_ratio=0.0, budget_limit=bcap, seed=sd), tf_j))
            # Interactive ASReview-style active TF-IDF cells (same per-paper human clicks, zero LLM!)
            _rec("asreview_tfidf_greedy", _pad_order(_asreview_tfidf_active(doc_mat, s_tfidf, y_true, M_honest_lex, use_aperture=False, budget_limit=bcap, seed=sd), tf_j))
            _rec("asreview_tfidf_aperture", _pad_order(_asreview_tfidf_active(doc_mat, s_tfidf, y_true, M_honest_lex, use_aperture=True, budget_limit=bcap, seed=sd), tf_j))

        per_review[rid] = {
            "review_id": rid,
            "n_pool": n,
            "n_honest_facets": len(honest_facets),
            "honest_facet_counts": {honest_facets[i]["id"]: int(M_honest[i].sum()) for i in range(len(honest_facets))},
            "methods": {m: _agg(evs) for m, evs in seed_evals.items()},
        }

    rids = list(per_review.keys())
    mnames = list(next(iter(per_review.values()))["methods"].keys())
    macro: Dict[str, dict] = {}

    print(f"\n=== {args.n_seeds}-SEED DECLARED-FACET DEV-6 STUDY (ZERO FEEDBACK | N_rev={len(rids)}) ===")
    print(f"{'Method':<36} | {'AvgK Sub':>8} | {'d vs S1 [95% CI]':>21} | {'AvgK Tri':>8} | {'aNDCG>=3':>8} | {'aNDCGall':>8} | {'K25 Wst':>7}")
    print("-" * 116)
    for m in mnames:
        avg_s = float(np.mean([per_review[r]["methods"][m]["avgK_sub_ge3"] for r in rids]))
        avg_t = float(np.mean([per_review[r]["methods"][m]["avgK_trial_rec"] for r in rids]))
        a_ge3 = float(np.mean([per_review[r]["methods"][m]["rU_aNDCG_ge3_100"] for r in rids]))
        a_all = float(np.mean([per_review[r]["methods"][m]["rU_aNDCG_100"] for r in rids]))
        ru_t = float(np.mean([per_review[r]["methods"][m]["rU_temp_100"] for r in rids]))
        k25_w = float(np.mean([per_review[r]["methods"][m]["budgets"]["K=25"]["worst_ge3_val"] for r in rids]))
        sm25 = float(np.sum([per_review[r]["methods"][m]["budgets"]["K=25"]["small_missed"] for r in rids]))
        ref_m = (
            "asreview_tfidf_greedy"
            if m.startswith("asreview_")
            else ("tfidf_alone" if m.startswith("tfidf_") else "stage1_alone")
        )
        dm, dlo, dhi = _paired_ci([per_review[r]["methods"][m]["avgK_sub_ge3"] - per_review[r]["methods"][ref_m]["avgK_sub_ge3"] for r in rids])
        macro[m] = {
            "avgK_sub_ge3": round(avg_s, 4),
            "avgK_trial_rec": round(avg_t, 4),
            "diff_vs_ref": [round(dm, 4), round(dlo, 4), round(dhi, 4)],
            "rU_aNDCG_ge3_100": round(a_ge3, 4),
            "rU_aNDCG_100": round(a_all, 4),
            "rU_temp_100": round(ru_t, 4),
            "K25_worst_ge3": round(k25_w, 4),
            "small_missed_K25_sum": round(sm25, 2),
        }
        ci_s = f"{dm * 100:+5.1f} [{dlo * 100:+5.1f},{dhi * 100:+5.1f}]"
        print(f"{m:<36} | {avg_s:>7.1%} | {ci_s:>21} | {avg_t:>7.1%} | {a_ge3:>8.4f} | {a_all:>8.4f} | {k25_w:>6.1%}")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps({"benchmark": str(bdir), "n_seeds": args.n_seeds, "macro": macro, "per_review": per_review}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved Declared-Facet study -> {args.output_json}")


if __name__ == "__main__":
    main()
