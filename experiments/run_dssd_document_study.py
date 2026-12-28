"""Document-DSSD & Evidence Aperture Multi-Seed Comparative Study (Synthetic & Dev-6 Real Reviews).

Compares standard and adapted Subgroup Discovery / Evidence Aperture algorithms across
`n_seeds` (default 20) fixed seeds with strictly equalized per-paper active-feedback timing
and a full 2x2 discovery-vs-ranking ablation against official `pysubgroup` 2.0.0:

  - Stage-1 ranker alone (`stage1_alone`)
  - Unsupervised clustering (`embed_kmeans_rr`)
  - Official `pysubgroup` 2.0.0:
      * `pysubgroup_beam_rr` (`ps.BeamSearch`)
      * `pysubgroup_dssd_rr` (`ps.DSSD`, full pool + round-robin)
      * `pysubgroup_dssd_plaus_rr` (`ps.DSSD`, plausible slice + round-robin)
      * `pysubgroup_dssd_direct_ru_0fb` (`ps.DSSD` rules + Aperture's direct-rU ranker — 2x2 ablation!)
      * `active_pysubgroup_dssd` (active `ps.DSSD` + round-robin)
      * `active_pysubgroup_dssd_direct_ru` (active `ps.DSSD` + Aperture's direct-rU ranker — 2x2 ablation!)
  - Equalized active baselines:
      * `active_greedy` (updated after EVERY paper — matches Aperture's per-paper label cadence!)
      * `active_greedy_batch10` (reference: old batch-of-10 update timing)
      * `active_cn2_sd`, `active_dssd_doc_aperture`
  - Unified Evidence Aperture (Soft Wordification + SoftBiasLens + Direct Expected-rU):
      * `ea_soft_holder_0fb`, `ea_soft_andcg_0fb`, `ea_soft_rules_rr_0fb` (Aperture rules + round-robin — 2x2!)
      * `active_ea_soft_holder`, `active_ea_soft_andcg`, `active_ea_soft_flat`
      * `active_ea_soft_rules_rr` (Aperture rules + round-robin — 2x2 ablation!)
      * `active_ea_soft_holder_shuffled` (negative control: shuffled facet rows!)
  - Upper-bound reference: `oracle_axis_rr` (hidden-axis turn-taking — never seen by blind methods)

Strictly enforces ZERO peeking on `ccby_v1` Test reviews (`eval_split == "dev_6_probed"` only).
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.feature_extraction.text import TfidfVectorizer

from evidence_aperture.benchmark import (
    evaluate_benchmark_order,
    evaluate_trial_utility_curves,
    load_benchmark_manifest,
    load_pool_pmids,
)
from evidence_aperture.dssd import (
    Condition,
    SoftSubgroup,
    Subgroup,
    active_dssd_screen,
    active_evidence_aperture_screen,
    cn2_sd,
    default_clinical_lens,
    discover_soft_aperture_subgroups,
    dssd_document_aperture,
    embedding_cluster_subgroups,
    flat_unbiased_lens,
    interleave_subgroups,
    pysubgroup_beam_sd,
    pysubgroup_dssd,
    rank_direct_expected_ru,
)
from evidence_aperture.propositionalize import (
    MedCPTBiEncoder,
    SoftWordificationTable,
    TfidfSvdEncoder,
    canonicalize_clinical_table,
    propositionalize_tfidf_concepts,
    soft_transformer_wordify,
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
            "trial_rec": float(ev["trial_rec"]),
            "sub_ge3": float(ev["trial_mean_sub_ge3"]),
            "worst_ge3_group": worst_g,
            "worst_ge3_val": float(worst_v),
            "small_missed": float(ev["small_groups_missed"]),
        }
        if ev["synthesis"]["available"]:
            entry["abs_effect_error"] = float(ev["synthesis"]["abs_effect_error"])
            entry["info_share_re"] = float(ev["synthesis"]["info_share_re_overall"])
        budgets[f"K={kf}"] = entry

    curves = evaluate_trial_utility_curves(
        rev, pool_pmids, order, seed_pmids=[], axis=axis, k_max=100, gamma=0.5, alpha_ndcg=0.5
    )
    return {
        "avgK_sub_ge3": float(np.mean([budgets[k]["sub_ge3"] for k in ("K=25", "K=50", "K=100")])),
        "avgK_trial_rec": float(np.mean([budgets[k]["trial_rec"] for k in ("K=25", "K=50", "K=100")])),
        "rAUC_100": float(curves["rAUC_trial"]),
        "rU_aNDCG_100": float(curves["rU_aNDCG_trial"]),
        "rU_aNDCG_ge3_100": float(curves["rU_aNDCG_ge3_trial"]),
        "rU_aNDCG_k25": float(curves["rU_aNDCG_k25_trial"]),
        "rU_aNDCG_k25_100": float(curves["rU_aNDCG_k25_100"]),
        "rU_temp_100": float(curves["rU_temp_trial"]),
        "rU_eq_100": float(curves["rU_eq_trial"]),
        "budgets": budgets,
    }


def _aggregate_seed_evals(evals: List[dict]) -> dict:
    """Average per-seed evaluation dicts and attach seed-level standard deviations."""
    scalar_keys = [
        "avgK_sub_ge3",
        "avgK_trial_rec",
        "rAUC_100",
        "rU_aNDCG_100",
        "rU_aNDCG_ge3_100",
        "rU_aNDCG_k25",
        "rU_aNDCG_k25_100",
        "rU_temp_100",
        "rU_eq_100",
    ]
    out: Dict[str, object] = {
        "n_seeds": len(evals),
        "seed_std_avgK_sub_ge3": round(float(np.std([e["avgK_sub_ge3"] for e in evals], ddof=1)) if len(evals) > 1 else 0.0, 4),
    }
    for k in scalar_keys:
        out[k] = round(float(np.mean([e[k] for e in evals])), 4)

    budgets: Dict[str, dict] = {}
    for bk in ("K=25", "K=50", "K=100"):
        b_ent = {
            "trial_rec": round(float(np.mean([e["budgets"][bk]["trial_rec"] for e in evals])), 4),
            "sub_ge3": round(float(np.mean([e["budgets"][bk]["sub_ge3"] for e in evals])), 4),
            "worst_ge3_val": round(float(np.mean([e["budgets"][bk]["worst_ge3_val"] for e in evals])), 4),
            "small_missed": round(float(np.mean([e["budgets"][bk]["small_missed"] for e in evals])), 4),
        }
        if "abs_effect_error" in evals[0]["budgets"][bk]:
            b_ent["abs_effect_error"] = round(
                float(np.mean([e["budgets"][bk]["abs_effect_error"] for e in evals])), 4
            )
            b_ent["info_share_re"] = round(
                float(np.mean([e["budgets"][bk]["info_share_re"] for e in evals])), 4
            )
        budgets[bk] = b_ent
    out["budgets"] = budgets
    return out


def _paired_t_ci(diffs: List[float]) -> Tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=float)
    mean = float(arr.mean())
    if arr.size < 2:
        return mean, mean, mean
    sd = float(arr.std(ddof=1))
    se = sd / np.sqrt(arr.size)
    tcrit = float(student_t.ppf(0.975, df=arr.size - 1))
    return mean, mean - tcrit * se, mean + tcrit * se


def _oracle_subgroups(rev: dict, pool_pmids: List[str], scores: np.ndarray) -> List[Subgroup]:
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
    rev: dict,
    pool_pmids: List[str],
    scores_dir: Optional[pathlib.Path],
    records: Dict[str, dict],
) -> np.ndarray:
    rid = rev["review_id"]
    if scores_dir is not None:
        p = scores_dir / f"{rid}.scores.json.gz"
        if p.exists():
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                sc_map = json.load(fh)["scores"]
            return np.array([float(sc_map[pid]) for pid in pool_pmids], dtype=float)
    proto = rev["protocol"]
    query = (
        f"{rev['title']} {proto.get('population', '')} {proto.get('intervention', '')} "
        f"{proto.get('comparator', '')} {proto.get('outcome', '')} {proto.get('study_design', '')}"
    )
    docs = [f"{records[pid]['title']}. {records[pid]['abstract']}" for pid in pool_pmids]
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words="english")
    mat = vec.fit_transform([query] + docs)
    return (mat[1:] @ mat[0:1].T).toarray().ravel()


def _pad_order(ord_part: List[int], scores_j: np.ndarray) -> List[int]:
    n = scores_j.size
    if len(ord_part) >= n:
        return ord_part[:n]
    seen_set = set(ord_part)
    return ord_part + [int(i) for i in np.argsort(-scores_j) if int(i) not in seen_set]


def run_study_on_review(
    rev: dict,
    pool_pmids: List[str],
    records: Dict[str, dict],
    scores: np.ndarray,
    *,
    prop_mode: str = "llm_clinical",
    clinical_table: Optional[pd.DataFrame] = None,
    soft_encoder: Optional[object] = None,
    k_subgroups: int = 6,
    plausible_top_m: int = 120,
    n_seeds: int = 20,
    seed_start: int = 42,
) -> dict:
    n = len(pool_pmids)
    pos_set = {str(p) for tr in rev["trials"] if tr["in_pubmed_pool"] for p in tr["in_pool_pmids"]}
    labels = np.array([1 if p in pos_set else 0 for p in pool_pmids], dtype=int)
    rid = rev["review_id"]

    # Deterministic plausible mask for feature extraction (fixed across seeds)
    rng_init = np.random.default_rng(seed_start)
    scores_init = scores + rng_init.uniform(0.0, 1e-6, size=n)
    m_plaus = min(n, max(60, plausible_top_m))
    plaus_idx = np.argsort(-scores_init)[:m_plaus]
    rec_list = [records.get(p, {"title": "", "abstract": ""}) for p in pool_pmids]

    if prop_mode == "tfidf_concepts":
        df_attr = propositionalize_tfidf_concepts(
            rec_list, plausible_indices=plaus_idx, max_concepts=60, min_df=3, max_df_frac=0.55
        )
        soft_table = soft_transformer_wordify(
            rec_list, df_hard=df_attr, plausible_indices=plaus_idx, encoder=TfidfSvdEncoder()
        )
    elif prop_mode == "llm_clinical":
        assert clinical_table is not None and len(clinical_table) == n
        df_attr = clinical_table.reset_index(drop=True)
        soft_table = soft_transformer_wordify(
            rec_list, df_hard=df_attr, plausible_indices=plaus_idx, encoder=TfidfSvdEncoder()
        )
    elif prop_mode == "soft_tfidf_medcpt":
        soft_table = soft_transformer_wordify(
            rec_list, df_hard=None, plausible_indices=plaus_idx, encoder=soft_encoder, cache_key=rid, max_tfidf_witems=50, min_hard_support=3
        )
        df_attr = soft_table.hard_df
    elif prop_mode == "soft_clinical_medcpt":
        assert clinical_table is not None and len(clinical_table) == n
        soft_table = soft_transformer_wordify(
            rec_list, df_hard=clinical_table.reset_index(drop=True), plausible_indices=plaus_idx, encoder=soft_encoder, cache_key=rid, include_tfidf_witems=False, min_hard_support=2
        )
        df_attr = soft_table.hard_df
    elif prop_mode == "soft_hybrid_medcpt":
        assert clinical_table is not None and len(clinical_table) == n
        soft_table = soft_transformer_wordify(
            rec_list, df_hard=clinical_table.reset_index(drop=True), plausible_indices=plaus_idx, encoder=soft_encoder, cache_key=rid, include_tfidf_witems=True, max_tfidf_witems=30, min_hard_support=2
        )
        df_attr = soft_table.hard_df
    else:
        raise ValueError(f"Unknown prop_mode '{prop_mode}'")

    s_min, s_max = float(scores.min()), float(scores.max())
    y_hat = (scores - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)
    top_cut = float(np.sort(scores)[::-1][min(n - 1, m_plaus - 1)])
    p_cut_norm = (top_cut - s_min) / (s_max - s_min) if s_max > s_min else 0.0
    plaus_ratio = max(0.70, p_cut_norm) if s_max > 1.5 else max(0.50, p_cut_norm)
    n_above_floor = int(np.sum(((scores - s_min) / max(s_max - s_min, 1e-9)) >= plaus_ratio))
    eff_plaus_m = max(30, min(m_plaus, n_above_floor))

    from scipy import sparse

    texts = [f"{r.get('title', '')}. {r.get('abstract', '')}" for r in rec_list]
    X_tfidf_sp = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), stop_words="english").fit_transform(texts)
    X_attr = pd.get_dummies(df_attr, dummy_na=False).to_numpy(dtype=np.float32)
    X_joint = sparse.hstack([X_tfidf_sp, sparse.csr_matrix(0.35 * X_attr)], format="csr") if X_attr.shape[1] > 0 else X_tfidf_sp.tocsr()
    X_cluster = soft_table.doc_embeddings if prop_mode.endswith("_medcpt") else X_tfidf_sp.toarray()

    # Pre-discover deterministic static subgroup sets once (scores without jitter -> tie-breaking averaged over n_seeds!)
    sgs_ps_beam = pysubgroup_beam_sd(df_attr, y_hat, k=k_subgroups, max_depth=2, min_support=3, size_exponent=1.0)
    sgs_ps_dssd = pysubgroup_dssd(df_attr, y_hat, k=k_subgroups, selection="cover", max_depth=2, min_support=3, size_exponent=0.5, alpha=0.5)
    sgs_ps_dssd_plaus = pysubgroup_dssd(
        df_attr, y_hat, k=k_subgroups, selection="cover", max_depth=2, min_support=3, max_support_frac=0.55, size_exponent=0.5, alpha=0.5, plausible_top_m=eff_plaus_m
    )
    sgs_cn2 = cn2_sd(df_attr, y_hat, k=k_subgroups, max_depth=2, min_support=3, metric="zscore", weight_scheme="multiplicative", gamma=0.3)
    sgs_dssd_doc = dssd_document_aperture(
        df_attr, y_hat, k=k_subgroups, plausible_top_m=eff_plaus_m, max_depth=2, min_support=3, max_support_frac=0.55, size_exponent=0.4, alpha=0.25
    )
    sgs_ea_clin = discover_soft_aperture_subgroups(
        soft_table, y_hat, lens=default_clinical_lens(), k=k_subgroups, plausible_top_m=eff_plaus_m
    )
    sgs_ps_as_soft = [
        SoftSubgroup(g.conditions, g.mask.astype(float), g.quality, float(g.support), float(np.dot(g.mask.astype(float), y_hat)), g.mean_target)
        for g in sgs_ps_dssd
    ]
    sgs_ea_as_hard = [
        Subgroup(g.conditions, (g.membership >= 0.5), g.quality, int((g.membership >= 0.5).sum()), g.mean_target)
        for g in sgs_ea_clin
        if int((g.membership >= 0.5).sum()) >= 1
    ]
    sgs_oracle = _oracle_subgroups(rev, pool_pmids, scores_init)

    per_seed_evals: Dict[str, List[dict]] = {}

    def _rec(name: str, order: List[int]) -> None:
        per_seed_evals.setdefault(name, []).append(_eval_order_summary(rev, pool_pmids, order))

    seeds = list(range(seed_start, seed_start + n_seeds))
    budget_cap = min(n, 105)

    for sd in seeds:
        trng = np.random.default_rng(sd)
        sc_j = scores + trng.uniform(0.0, 1e-5, size=n)

        # 1. Stage-1 alone
        _rec("stage1_alone", list(np.argsort(-sc_j)))

        # 2. Zero-feedback static baselines & 2x2 discovery-vs-ranking ablation
        sgs_km = embedding_cluster_subgroups(X_cluster, sc_j, k=k_subgroups, plausible_top_m=m_plaus, seed=sd)
        _rec("embed_kmeans_rr", interleave_subgroups(sgs_km, sc_j, mode="round_robin", min_score_ratio=plaus_ratio))
        _rec("pysubgroup_beam_rr", interleave_subgroups(sgs_ps_beam, sc_j, mode="round_robin", min_score_ratio=plaus_ratio))
        _rec("pysubgroup_dssd_rr", interleave_subgroups(sgs_ps_dssd, sc_j, mode="round_robin", min_score_ratio=plaus_ratio))
        _rec("pysubgroup_dssd_plaus_rr", interleave_subgroups(sgs_ps_dssd_plaus, sc_j, mode="round_robin", min_score_ratio=plaus_ratio))
        _rec("pysubgroup_dssd_direct_ru_0fb", rank_direct_expected_ru(sgs_ps_as_soft, sc_j, concavity="holder", target_mode="tempered", min_score_ratio=plaus_ratio))
        _rec("cn2_sd_zscore_rr", interleave_subgroups(sgs_cn2, sc_j, mode="round_robin", min_score_ratio=plaus_ratio))
        _rec("dssd_doc_aperture_rr", interleave_subgroups(sgs_dssd_doc, sc_j, mode="round_robin", min_score_ratio=plaus_ratio))
        _rec("ea_soft_rules_rr_0fb", interleave_subgroups(sgs_ea_as_hard, sc_j, mode="round_robin", min_score_ratio=plaus_ratio))
        _rec("ea_soft_holder_0fb", rank_direct_expected_ru(sgs_ea_clin, sc_j, concavity="holder", target_mode="tempered", min_score_ratio=plaus_ratio))
        _rec("ea_soft_andcg_0fb", rank_direct_expected_ru(sgs_ea_clin, sc_j, concavity="alpha_ndcg", target_mode="equal", min_score_ratio=plaus_ratio))

        # 3. Equalized online active-feedback methods (active_greedy updates EVERY paper!)
        for astrat in (
            "active_greedy",
            "active_greedy_batch10",
            "active_cn2_sd",
            "active_pysubgroup_dssd",
            "active_pysubgroup_dssd_direct_ru",
            "active_dssd_doc_aperture",
        ):
            a_ord, _ = active_dssd_screen(
                df_attr, X_joint, scores, labels,
                strategy=astrat, k_subgroups=k_subgroups, refresh_every=10,
                plausible_top_m=m_plaus, budget_limit=budget_cap, seed=sd,
            )
            _rec(astrat, _pad_order(a_ord, sc_j))

        # 4. Unified Evidence Aperture (Direct-rU + 2x2 round-robin ablation + flat ablation + shuffled-facets control)
        for ename, elens, econc, etarg, rmode in (
            ("active_ea_soft_holder", default_clinical_lens(), "holder", "tempered", "direct_ru"),
            ("active_ea_soft_andcg", default_clinical_lens(), "alpha_ndcg", "equal", "direct_ru"),
            ("active_ea_soft_flat", flat_unbiased_lens(), "alpha_ndcg", "equal", "direct_ru"),
            ("active_ea_soft_rules_rr", default_clinical_lens(), "holder", "tempered", "round_robin"),
        ):
            ea_ord, _ = active_evidence_aperture_screen(
                soft_table, X_joint, scores, labels,
                lens=elens, concavity=econc, target_mode=etarg, ranking_mode=rmode,
                k_subgroups=k_subgroups, refresh_every=10, plausible_top_m=m_plaus,
                budget_limit=budget_cap, seed=sd,
            )
            _rec(ename, _pad_order(ea_ord, sc_j))

        # Negative control: shuffle soft_table rows (keeps X_joint intact so only facet alignment is broken)
        perm = trng.permutation(n)
        shuf_table = SoftWordificationTable(
            witems=soft_table.witems,
            memberships=soft_table.memberships[perm],
            hard_df=soft_table.hard_df.iloc[perm].reset_index(drop=True),
            doc_embeddings=soft_table.doc_embeddings,
            witem_embeddings=soft_table.witem_embeddings,
            encoder_name=soft_table.encoder_name + "+shuffled",
        )
        shuf_ord, _ = active_evidence_aperture_screen(
            shuf_table, X_joint, scores, labels,
            lens=default_clinical_lens(), concavity="holder", target_mode="tempered",
            k_subgroups=k_subgroups, refresh_every=10, plausible_top_m=m_plaus,
            budget_limit=budget_cap, seed=sd,
        )
        _rec("active_ea_soft_holder_shuffled", _pad_order(shuf_ord, sc_j))

        # 5. Oracle ceiling
        _rec("oracle_axis_rr", interleave_subgroups(sgs_oracle, sc_j, mode="round_robin", min_score_ratio=0.0))

    methods = {m: _aggregate_seed_evals(ev_list) for m, ev_list in per_seed_evals.items()}
    discovered_rules = {
        "pysubgroup_dssd_rr": [f"{g.description} (sup={g.support}, mean_p={g.mean_target:.2f})" for g in sgs_ps_dssd],
        "ea_soft_holder_0fb": [
            f"{g.description} (pmass={g.plausible_mass:.1f}, bf={g.bias_factor:.2f}, aliases={len(g.aliases)}, mean_p={g.mean_target:.2f})"
            for g in sgs_ea_clin
        ],
    }

    return {
        "review_id": rid,
        "prop_mode": prop_mode,
        "encoder": soft_table.encoder_name,
        "n_seeds": n_seeds,
        "n_pool": n,
        "n_plausible": m_plaus,
        "n_soft_witems": len(soft_table.witems),
        "n_merged_aliases": int(sum(max(0, len(w.aliases) - 1) for w in soft_table.witems)),
        "methods": methods,
        "discovered_rules": discovered_rules,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed Evidence Aperture vs pysubgroup 2.0 comparative study.")
    parser.add_argument("--benchmark-dir", type=pathlib.Path, required=True)
    parser.add_argument("--records-cache", type=pathlib.Path, default=None)
    parser.add_argument("--scores-dir", type=pathlib.Path, default=None)
    parser.add_argument("--clinical-tables-dir", type=pathlib.Path, default=None)
    parser.add_argument(
        "--prop-mode",
        choices=["tfidf_concepts", "soft_tfidf_medcpt", "llm_clinical", "soft_clinical_medcpt", "soft_hybrid_medcpt"],
        default="llm_clinical",
    )
    parser.add_argument("--hf-cache-dir", type=pathlib.Path, default=pathlib.Path("data/hf_cache"))
    parser.add_argument("--embed-cache-dir", type=pathlib.Path, default=pathlib.Path("data/medcpt_embed_cache"))
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--k-subgroups", type=int, default=6)
    parser.add_argument("--plausible-top-m", type=int, default=120)
    parser.add_argument("--output-json", type=pathlib.Path, required=True)
    args = parser.parse_args()

    bdir = args.benchmark_dir
    manifest = load_benchmark_manifest(bdir / "manifest.json")
    reviews = manifest["reviews"]
    if "ccby" in manifest.get("benchmark_name", "").lower() or any(r.get("eval_split") == "dev_6_probed" for r in reviews):
        reviews = [r for r in reviews if r.get("eval_split") == "dev_6_probed"]
        assert len(reviews) == 6, "Expected exactly 6 dev_6_probed reviews."

    shared_cache = json.loads(args.records_cache.read_text(encoding="utf-8")) if args.records_cache else None
    soft_enc = (
        MedCPTBiEncoder(hf_cache_dir=args.hf_cache_dir, embed_cache_dir=args.embed_cache_dir, local_files_only=True)
        if args.prop_mode.endswith("_medcpt")
        else None
    )

    per_review: Dict[str, dict] = {}
    for rev in reviews:
        rid = rev["review_id"]
        pool = load_pool_pmids(bdir / rev["pool_pmids_file"])
        records = shared_cache if shared_cache is not None else json.loads(gzip.open(bdir / rev["records_file"], "rt", encoding="utf-8").read())
        scores = _load_stage1_scores(rev, pool, args.scores_dir, records)
        clin_df = None
        if args.prop_mode in {"llm_clinical", "soft_clinical_medcpt", "soft_hybrid_medcpt"}:
            assert args.clinical_tables_dir is not None
            with gzip.open(args.clinical_tables_dir / f"{rid}.clinical.json.gz", "rt", encoding="utf-8") as fh:
                raw_map = json.load(fh)["rows"]
            clin_df = canonicalize_clinical_table([raw_map.get(p, {}) for p in pool])

        per_review[rid] = run_study_on_review(
            rev, pool, records, scores,
            prop_mode=args.prop_mode, clinical_table=clin_df, soft_encoder=soft_enc,
            k_subgroups=args.k_subgroups, plausible_top_m=args.plausible_top_m,
            n_seeds=args.n_seeds,
        )
        print(f"  [{args.prop_mode}] finished {rid} ({args.n_seeds} seeds)", flush=True)

    method_names = list(next(iter(per_review.values()))["methods"].keys())
    rids = list(per_review.keys())
    macro: Dict[str, dict] = {}

    print(f"\n=== {args.n_seeds}-SEED STUDY: {bdir.name} | prop={args.prop_mode} | N_rev={len(rids)} ===")
    print(
        f"{'Method':<31} | {'AvgK Sub':>8} | {'d vs S1 [95% CI]':>21} | {'AvgK Tri':>8} | {'aNDCG>=3':>8} | {'aNDCGall':>8} | {'K25 Wst':>7} | {'SmMiss25':>8}"
    )
    print("-" * 124)
    for m in method_names:
        avg_s = float(np.mean([per_review[r]["methods"][m]["avgK_sub_ge3"] for r in rids]))
        avg_t = float(np.mean([per_review[r]["methods"][m]["avgK_trial_rec"] for r in rids]))
        a_ge3 = float(np.mean([per_review[r]["methods"][m]["rU_aNDCG_ge3_100"] for r in rids]))
        a_all = float(np.mean([per_review[r]["methods"][m]["rU_aNDCG_100"] for r in rids]))
        a_k25 = float(np.mean([per_review[r]["methods"][m]["rU_aNDCG_k25"] for r in rids]))
        a_late = float(np.mean([per_review[r]["methods"][m]["rU_aNDCG_k25_100"] for r in rids]))
        ru_t = float(np.mean([per_review[r]["methods"][m]["rU_temp_100"] for r in rids]))
        ru_e = float(np.mean([per_review[r]["methods"][m]["rU_eq_100"] for r in rids]))
        rauc = float(np.mean([per_review[r]["methods"][m]["rAUC_100"] for r in rids]))
        k25_s = float(np.mean([per_review[r]["methods"][m]["budgets"]["K=25"]["sub_ge3"] for r in rids]))
        k50_s = float(np.mean([per_review[r]["methods"][m]["budgets"]["K=50"]["sub_ge3"] for r in rids]))
        k100_s = float(np.mean([per_review[r]["methods"][m]["budgets"]["K=100"]["sub_ge3"] for r in rids]))
        k25_w = float(np.mean([per_review[r]["methods"][m]["budgets"]["K=25"]["worst_ge3_val"] for r in rids]))
        sm25 = float(np.sum([per_review[r]["methods"][m]["budgets"]["K=25"]["small_missed"] for r in rids]))
        sm50 = float(np.sum([per_review[r]["methods"][m]["budgets"]["K=50"]["small_missed"] for r in rids]))

        d_s1_m, d_s1_lo, d_s1_hi = _paired_t_ci(
            [per_review[r]["methods"][m]["avgK_sub_ge3"] - per_review[r]["methods"]["stage1_alone"]["avgK_sub_ge3"] for r in rids]
        )
        d_ag_m, d_ag_lo, d_ag_hi = _paired_t_ci(
            [per_review[r]["methods"][m]["avgK_sub_ge3"] - per_review[r]["methods"]["active_greedy"]["avgK_sub_ge3"] for r in rids]
        )
        macro[m] = {
            "avgK_sub_ge3": round(avg_s, 4),
            "avgK_trial_rec": round(avg_t, 4),
            "diff_vs_stage1": [round(d_s1_m, 4), round(d_s1_lo, 4), round(d_s1_hi, 4)],
            "diff_vs_active_greedy": [round(d_ag_m, 4), round(d_ag_lo, 4), round(d_ag_hi, 4)],
            "rAUC_100": round(rauc, 4),
            "rU_aNDCG_100": round(a_all, 4),
            "rU_aNDCG_ge3_100": round(a_ge3, 4),
            "rU_aNDCG_k25": round(a_k25, 4),
            "rU_aNDCG_k25_100": round(a_late, 4),
            "rU_temp_100": round(ru_t, 4),
            "rU_eq_100": round(ru_e, 4),
            "K25_sub_ge3": round(k25_s, 4),
            "K50_sub_ge3": round(k50_s, 4),
            "K100_sub_ge3": round(k100_s, 4),
            "K25_worst_ge3": round(k25_w, 4),
            "small_missed_K25_sum": round(sm25, 2),
            "small_missed_K50_sum": round(sm50, 2),
        }
        ci_str = f"{d_s1_m * 100:+5.1f} [{d_s1_lo * 100:+5.1f},{d_s1_hi * 100:+5.1f}]"
        print(
            f"{m:<31} | {avg_s:>7.1%} | {ci_str:>21} | {avg_t:>7.1%} | {a_ge3:>8.4f} | {a_all:>8.4f} | {k25_w:>6.1%} | {sm25:>8.2f}"
        )

    # Report complete all-scenario meta-analysis errors across K=25, 50, 100 when available
    quant_rids = [r for r in rids if "abs_effect_error" in per_review[r]["methods"]["stage1_alone"]["budgets"]["K=25"]]
    if quant_rids:
        print(f"\n--- Full Meta-Analysis Abs Effect Error across ALL {len(quant_rids)} Quantitative Scenarios (K=25 / K=50 / K=100) ---")
        for m in ("stage1_alone", "active_greedy", "active_pysubgroup_dssd", "active_ea_soft_holder", "active_ea_soft_andcg", "oracle_axis_rr"):
            if m not in macro:
                continue
            parts = []
            for r in quant_rids:
                b = per_review[r]["methods"][m]["budgets"]
                parts.append(f"{r[:5]}:{b['K=25']['abs_effect_error']:.2f}/{b['K=50']['abs_effect_error']:.2f}/{b['K=100']['abs_effect_error']:.2f}")
            print(f"  {m:<24} | " + " | ".join(parts))

    out = {
        "benchmark": str(bdir),
        "prop_mode": args.prop_mode,
        "n_seeds": args.n_seeds,
        "k_subgroups": args.k_subgroups,
        "plausible_top_m": args.plausible_top_m,
        "macro": macro,
        "per_review": per_review,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.n_seeds}-seed study -> {args.output_json}")


if __name__ == "__main__":
    main()
