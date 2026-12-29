"""Post-hoc Round-7 peer-review diagnostics (strictly read-only against locked Test-25 artifacts).

Computes and saves `paper/round7_diagnostics.json`:
1. Blocker-1 leak-isolation controls on `correct_tags_bound`:
   - `correct_tags_bound_id_shuffled` (exact same oracle-tagged papers & tag counts, permuting stratum IDs in 5-pt bands)
   - `correct_tags_bound_any_tag` (collapsing all tags to 1 binary "has any tag" facet)
   - Top-200 tag density (mean tags/doc and fraction tagged) for relevant vs irrelevant papers under M_pub vs M_ct.
2. Blocker-2 robustness on tagger accuracy correlation:
   - Spearman rho & p, Pearson r & p, full leave-one-out range across all 25 reviews.
   - Exact two-sided binomial sign test on Early Breadth (15/25).
3. Distribution-free inference (Wilcoxon signed-rank p & 10,000-resample paired bootstrap 95% CI)
   alongside paired t-CIs for all headline contrasts.
4. Post-hoc hyperparameter sensitivity on `declared_aperture_holder` over gamma in {0.25, 0.50, 0.75}
   and beta in {0.00, 0.08, 0.25} (explicitly post-hoc, outside the locked verdict).
5. Headroom / power / MDE statistics and within-review 20-seed SD across static vs active arms.
"""

from __future__ import annotations

import gzip
import json
import math
import statistics
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import stats

from evidence_aperture.benchmark import (
    evaluate_benchmark_order,
    evaluate_early_breadth,
    load_benchmark_manifest,
    load_pool_pmids,
)
from evidence_aperture.dssd import (
    build_any_tag_mask,
    build_correct_tags_mask,
    declared_aperture_direct_ru,
    declared_turn_taking,
    shuffle_facet_identity_within_bands,
)

REPO = Path(__file__).resolve().parent.parent
BDIR = REPO / "benchmarks" / "ccby_v1"


def _plausibility_ratio(s1: np.ndarray, top_m: int = 120) -> float:
    n = s1.size
    s_min, s_max = float(s1.min()), float(s1.max())
    top_cut = float(np.sort(s1)[::-1][min(n - 1, top_m - 1)])
    p_cut = (top_cut - s_min) / (s_max - s_min) if s_max > s_min else 0.0
    return max(0.70, p_cut) if s_max > 1.5 else max(0.50, p_cut)


def _pad_to_cap(idxs: List[int], s_tie: np.ndarray, cap: int) -> List[int]:
    seen = set(idxs)
    out = list(idxs)
    if len(out) < cap:
        for i in np.argsort(-s_tie):
            ii = int(i)
            if ii not in seen:
                seen.add(ii)
                out.append(ii)
                if len(out) >= cap:
                    break
    return out[:cap]


def _eval_indices(rev: dict, pool: List[str], order_indices: List[int]) -> Dict[str, float]:
    axis = rev["primary_subgroup_axis"]
    sub_vals, tr_vals = [], []
    for kf in (25, 50, 100):
        ev = evaluate_benchmark_order(
            rev, pool, order_indices, seed_pmids=[],
            rate=(kf + 0.001) / len(pool), axis=axis, min_trials_primary=3,
        )
        sub_vals.append(float(ev["trial_mean_sub_ge3"]))
        tr_vals.append(float(ev["trial_rec"]))
    eb = float(evaluate_early_breadth(rev, pool, order_indices, seed_pmids=[], axis=axis, ks=(5, 10, 15, 20))["early_breadth_mean"])
    return {"sub": float(np.mean(sub_vals)), "tr": float(np.mean(tr_vals)), "eb": eb}


def paired_summary(a: List[float], b: List[float], n_boot: int = 10000, seed: int = 12345) -> dict:
    d = (np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) * 100.0
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = sd / math.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, df=n - 1))
    t_lo, t_hi = mean - tcrit * se, mean + tcrit * se
    # Wilcoxon signed-rank (handle all-zero edge cleanly)
    nonzero = d[np.abs(d) > 1e-12]
    if nonzero.size > 0:
        w_stat, w_p = stats.wilcoxon(nonzero, alternative="two-sided")
        w_p = float(w_p)
    else:
        w_p = 1.0
    # Paired bootstrap percentile 95% CI
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    b_lo, b_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    return {
        "mean": round(mean, 2),
        "sd": round(sd, 2),
        "se": round(se, 2),
        "t_ci": [round(t_lo, 2), round(t_hi, 2)],
        "boot_ci": [round(b_lo, 2), round(b_hi, 2)],
        "wilcoxon_p": round(w_p, 4),
    }


def main() -> None:
    manifest = load_benchmark_manifest(BDIR / "manifest.json")
    rev_map = {r["review_id"]: r for r in manifest["reviews"]}
    t25 = json.loads((BDIR / "test25_locked_protocol_results.json").read_text())
    rids = t25["subsets"]["all"]["review_ids"]
    seeds = list(range(42, 62))
    bcap = 105

    # 1. Blocker-1 leak-isolation controls + hyperparameter sensitivity
    arms = [
        "ct_bound",
        "ct_id_shuf",
        "ct_any_tag",
        "ct_tt",
        # Sensitivity grid on honest facets (post-hoc)
        "hon_g25_b08",
        "hon_g50_b08",
        "hon_g75_b08",
        "hon_g50_b00",
        "hon_g50_b25",
    ]
    per_rev = {m: {"sub": [], "tr": [], "eb": []} for m in arms}
    per_rev["stage1_alone"] = {"sub": [], "tr": [], "eb": []}
    per_rev["pub_llm"] = {"sub": [], "tr": [], "eb": []}

    tag_diag = {
        "pub_rel_tags": [],
        "pub_irrel_tags": [],
        "pub_rel_tagged_frac": [],
        "pub_irrel_tagged_frac": [],
        "pub_rel_multi_frac": [],
        "pub_irrel_multi_frac": [],
        "ct_rel_tags": [],
        "ct_irrel_tags": [],
        "ct_rel_tagged_frac": [],
        "ct_irrel_tagged_frac": [],
        "ct_rel_multi_frac": [],
        "ct_irrel_multi_frac": [],
        "top200_rel_share": [],
    }
    static_seed_sds = {"stage1_alone": [], "declared_aperture_holder": [], "ct_bound": []}

    # Also read frozen rankings to measure exact 20-seed within-review SD for stage1 & aperture
    rk = json.loads(gzip.open(BDIR / "test25_locked_rankings.json.gz", "rt").read())["rankings"]

    for rid in rids:
        rev = rev_map[rid]
        pool = load_pool_pmids(BDIR / rev["pool_pmids_file"])
        n = len(pool)
        pmid_to_idx = {p: i for i, p in enumerate(pool)}

        sc_obj = json.loads(gzip.open(BDIR / "test25_gemini35_flash_lite_3pass_scores" / f"{rid}.scores.json.gz", "rt").read())
        s1 = np.array([float(sc_obj["scores"][p]) for p in pool], dtype=float)
        plaus_ratio = _plausibility_ratio(s1, top_m=120)

        # Published tags
        pub_obj = json.loads(gzip.open(BDIR / "test25_llama31_8b_published_tags" / f"{rid}.declared_tags.json.gz", "rt").read())
        pub_fids = [str(f["id"]) for f in pub_obj["facets"]]
        M_pub = np.zeros((len(pub_fids), n), dtype=float)
        for p, flist in pub_obj["tags"].items():
            if p in pmid_to_idx:
                col = pmid_to_idx[p]
                fset = set(str(x) for x in flist)
                for ri, fid in enumerate(pub_fids):
                    if fid in fset:
                        M_pub[ri, col] = 1.0

        # Honest tags
        hon_obj = json.loads(gzip.open(BDIR / "test25_llama31_8b_honest_tags" / f"{rid}.declared_tags.json.gz", "rt").read())
        hon_fids = [str(f["id"]) for f in hon_obj["facets"]]
        M_hon = np.zeros((len(hon_fids), n), dtype=float)
        for p, flist in hon_obj["tags"].items():
            if p in pmid_to_idx:
                col = pmid_to_idx[p]
                fset = set(str(x) for x in flist)
                for ri, fid in enumerate(hon_fids):
                    if fid in fset:
                        M_hon[ri, col] = 1.0

        M_ct = build_correct_tags_mask(rev, pool, M_pub, pub_fids)
        M_ct_any = build_any_tag_mask(M_ct)

        # Top-200 tag density diagnostic
        top200 = list(np.argsort(-s1)[: min(n, 200)])
        rel_cols = set()
        for tr in rev["trials"]:
            if tr.get("in_pubmed_pool"):
                for p in tr.get("in_pool_pmids", []):
                    if str(p) in pmid_to_idx:
                        rel_cols.add(pmid_to_idx[str(p)])
        t200_rel = [c for c in top200 if c in rel_cols]
        t200_irrel = [c for c in top200 if c not in rel_cols]
        tag_diag["top200_rel_share"].append(len(t200_rel) / len(top200))
        if t200_rel and t200_irrel:
            p_r = M_pub[:, t200_rel].sum(axis=0)
            p_i = M_pub[:, t200_irrel].sum(axis=0)
            c_r = M_ct[:, t200_rel].sum(axis=0)
            c_i = M_ct[:, t200_irrel].sum(axis=0)
            tag_diag["pub_rel_tags"].append(float(np.mean(p_r)))
            tag_diag["pub_irrel_tags"].append(float(np.mean(p_i)))
            tag_diag["pub_rel_tagged_frac"].append(float(np.mean(p_r > 0)))
            tag_diag["pub_irrel_tagged_frac"].append(float(np.mean(p_i > 0)))
            tag_diag["pub_rel_multi_frac"].append(float(np.mean(p_r > 1)))
            tag_diag["pub_irrel_multi_frac"].append(float(np.mean(p_i > 1)))
            tag_diag["ct_rel_tags"].append(float(np.mean(c_r)))
            tag_diag["ct_irrel_tags"].append(float(np.mean(c_i)))
            tag_diag["ct_rel_tagged_frac"].append(float(np.mean(c_r > 0)))
            tag_diag["ct_irrel_tagged_frac"].append(float(np.mean(c_i > 0)))
            tag_diag["ct_rel_multi_frac"].append(float(np.mean(c_r > 1)))
            tag_diag["ct_irrel_multi_frac"].append(float(np.mean(c_i > 1)))

        # Seed SDs on frozen static rankings
        for fm in ("stage1_alone", "declared_aperture_holder"):
            vals = [_eval_indices(rev, pool, [pmid_to_idx[p] for p in ord_p])["sub"] * 100.0 for ord_p in rk[rid][fm]]
            static_seed_sds[fm].append(float(np.std(vals, ddof=1)))

        # Run 20 seeds for controls & sensitivity
        s_acc = {m: {"sub": [], "tr": [], "eb": []} for m in arms}
        for sd in seeds:
            rng = np.random.default_rng(sd)
            s1_j = s1 + rng.uniform(0.0, 1e-5, size=n)
            M_ct_idsh = shuffle_facet_identity_within_bands(M_ct, s1, band_width=5.0, seed=sd)
            ords = {
                "ct_bound": declared_aperture_direct_ru(M_ct, s1, concavity="holder", target_mode="equal", min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd),
                "ct_id_shuf": declared_aperture_direct_ru(M_ct_idsh, s1, concavity="holder", target_mode="equal", min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd),
                "ct_any_tag": declared_aperture_direct_ru(M_ct_any, s1, concavity="holder", target_mode="equal", min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd),
                "ct_tt": declared_turn_taking(M_ct, s1, include_general_turn=True, min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd),
                "hon_g25_b08": declared_aperture_direct_ru(M_hon, s1, concavity="holder", target_mode="equal", holder_gamma=0.25, base_floor=0.08, min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd),
                "hon_g50_b08": declared_aperture_direct_ru(M_hon, s1, concavity="holder", target_mode="equal", holder_gamma=0.50, base_floor=0.08, min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd),
                "hon_g75_b08": declared_aperture_direct_ru(M_hon, s1, concavity="holder", target_mode="equal", holder_gamma=0.75, base_floor=0.08, min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd),
                "hon_g50_b00": declared_aperture_direct_ru(M_hon, s1, concavity="holder", target_mode="equal", holder_gamma=0.50, base_floor=0.00, min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd),
                "hon_g50_b25": declared_aperture_direct_ru(M_hon, s1, concavity="holder", target_mode="equal", holder_gamma=0.50, base_floor=0.25, min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd),
            }
            for mname, idxs in ords.items():
                padded = _pad_to_cap(idxs, s1_j, bcap)
                ev = _eval_indices(rev, pool, padded)
                for met in ("sub", "tr", "eb"):
                    s_acc[mname][met].append(ev[met])

        static_seed_sds["ct_bound"].append(float(np.std([v * 100.0 for v in s_acc["ct_bound"]["sub"]], ddof=1)))
        for met, jkey in (("sub", "avgK_sub_ge3"), ("tr", "avgK_trial_rec"), ("eb", "early_breadth")):
            per_rev["stage1_alone"][met].append(t25["per_review"][rid]["methods"]["stage1_alone"][jkey])
            per_rev["pub_llm"][met].append(t25["per_review"][rid]["methods"]["declared_aperture_published_llm_tagged"][jkey])
        for mname in arms:
            for met in ("sub", "tr", "eb"):
                per_rev[mname][met].append(float(np.mean(s_acc[mname][met])))

    # 2. Blocker-2 correlation robustness
    accs = [t25["per_review"][r]["llm_published_tag_exact_acc_on_rel"] * 100.0 for r in rids]
    pub_gains = [
        (t25["per_review"][r]["methods"]["declared_aperture_published_llm_tagged"]["avgK_sub_ge3"]
         - t25["per_review"][r]["methods"]["stage1_alone"]["avgK_sub_ge3"]) * 100.0
        for r in rids
    ]
    pr_r, pr_p = stats.pearsonr(accs, pub_gains)
    sp_r, sp_p = stats.spearmanr(accs, pub_gains)
    loo_p, loo_s = [], []
    for i in range(len(rids)):
        ax = [accs[j] for j in range(len(rids)) if j != i]
        gx = [pub_gains[j] for j in range(len(rids)) if j != i]
        r_i, p_i = stats.pearsonr(ax, gx)
        sr_i, sp_i = stats.spearmanr(ax, gx)
        loo_p.append((rids[i], round(float(r_i), 4), round(float(p_i), 4)))
        loo_s.append((rids[i], round(float(sr_i), 4), round(float(sp_i), 4)))
    eb_up = t25["subsets"]["all"]["decision"]["early_breadth_up_count"]
    sign_p = float(stats.binomtest(eb_up, len(rids), 0.5, alternative="two-sided").pvalue)

    # 3. Distribution-free checks on all key locked contrasts
    def vec(mname: str, key: str) -> List[float]:
        return [t25["per_review"][r]["methods"][mname][key] for r in rids]

    df_checks = {
        "aperture_vs_stage1_sub": paired_summary(vec("declared_aperture_holder", "avgK_sub_ge3"), vec("stage1_alone", "avgK_sub_ge3")),
        "aperture_vs_stage1_eb": paired_summary(vec("declared_aperture_holder", "early_breadth"), vec("stage1_alone", "early_breadth")),
        "aperture_vs_idsh_sub": paired_summary(vec("declared_aperture_holder", "avgK_sub_ge3"), vec("declared_aperture_id_shuffled", "avgK_sub_ge3")),
        "aperture_vs_idsh_eb": paired_summary(vec("declared_aperture_holder", "early_breadth"), vec("declared_aperture_id_shuffled", "early_breadth")),
        "tt_gen_vs_stage1_sub": paired_summary(vec("declared_turn_taking_plus_gen", "avgK_sub_ge3"), vec("stage1_alone", "avgK_sub_ge3")),
        "xquad_vs_stage1_sub": paired_summary(vec("declared_xquad", "avgK_sub_ge3"), vec("stage1_alone", "avgK_sub_ge3")),
        "tfidf_ap_vs_tfidf_sub": paired_summary(vec("tfidf_lex_aperture_holder", "avgK_sub_ge3"), vec("tfidf_alone", "avgK_sub_ge3")),
        "active_tfidf_ap_vs_greedy_sub": paired_summary(vec("active_tfidf_aperture", "avgK_sub_ge3"), vec("active_tfidf_greedy", "avgK_sub_ge3")),
        "active_greedy_vs_stage1_sub": paired_summary(vec("active_greedy", "avgK_sub_ge3"), vec("stage1_alone", "avgK_sub_ge3")),
        "active_ea_vs_stage1_sub": paired_summary(vec("active_ea_soft_holder", "avgK_sub_ge3"), vec("stage1_alone", "avgK_sub_ge3")),
        "active_ps_vs_stage1_sub": paired_summary(vec("active_pysubgroup_dssd", "avgK_sub_ge3"), vec("stage1_alone", "avgK_sub_ge3")),
        "ct_bound_vs_stage1_sub": paired_summary(per_rev["ct_bound"]["sub"], per_rev["stage1_alone"]["sub"]),
        "ct_id_shuf_vs_stage1_sub": paired_summary(per_rev["ct_id_shuf"]["sub"], per_rev["stage1_alone"]["sub"]),
        "ct_any_tag_vs_stage1_sub": paired_summary(per_rev["ct_any_tag"]["sub"], per_rev["stage1_alone"]["sub"]),
        "ct_bound_vs_ct_id_shuf_sub": paired_summary(per_rev["ct_bound"]["sub"], per_rev["ct_id_shuf"]["sub"]),
        "ct_bound_vs_ct_any_tag_sub": paired_summary(per_rev["ct_bound"]["sub"], per_rev["ct_any_tag"]["sub"]),
        "ct_bound_vs_ct_tt_sub": paired_summary(per_rev["ct_bound"]["sub"], per_rev["ct_tt"]["sub"]),
        "ct_bound_vs_stage1_eb": paired_summary(per_rev["ct_bound"]["eb"], per_rev["stage1_alone"]["eb"]),
        "ct_id_shuf_vs_stage1_eb": paired_summary(per_rev["ct_id_shuf"]["eb"], per_rev["stage1_alone"]["eb"]),
        "ct_any_tag_vs_stage1_eb": paired_summary(per_rev["ct_any_tag"]["eb"], per_rev["stage1_alone"]["eb"]),
        "ct_bound_vs_ct_id_shuf_eb": paired_summary(per_rev["ct_bound"]["eb"], per_rev["ct_id_shuf"]["eb"]),
        "ct_bound_vs_ct_any_tag_eb": paired_summary(per_rev["ct_bound"]["eb"], per_rev["ct_any_tag"]["eb"]),
        "ct_bound_vs_ct_tt_eb": paired_summary(per_rev["ct_bound"]["eb"], per_rev["ct_tt"]["eb"]),
    }

    # Sensitivity summary
    sens = {}
    for m in ("hon_g25_b08", "hon_g50_b08", "hon_g75_b08", "hon_g50_b00", "hon_g50_b25"):
        sens[m] = {
            "sub_mean": round(float(np.mean(per_rev[m]["sub"]) * 100.0), 2),
            "eb_mean": round(float(np.mean(per_rev[m]["eb"]) * 100.0), 2),
            "diff_sub_vs_s1": paired_summary(per_rev[m]["sub"], per_rev["stage1_alone"]["sub"]),
            "diff_eb_vs_s1": paired_summary(per_rev[m]["eb"], per_rev["stage1_alone"]["eb"]),
        }

    # Power / MDE at N=25 (two-sided alpha=0.05, 80% power -> t_{0.975,24} + t_{0.80,24})
    t_crit_975 = float(stats.t.ppf(0.975, df=24))
    t_crit_80 = float(stats.t.ppf(0.80, df=24))
    sd_prim = df_checks["aperture_vs_stage1_sub"]["sd"]
    sd_eb = df_checks["aperture_vs_stage1_eb"]["sd"]
    mde_prim_80 = (t_crit_975 + t_crit_80) * sd_prim / math.sqrt(25)
    mde_eb_80 = (t_crit_975 + t_crit_80) * sd_eb / math.sqrt(25)
    # 95% half-width (what Claude called MDE at alpha=0.05, i.e. t_crit * SE)
    hw_prim = t_crit_975 * sd_prim / math.sqrt(25)
    hw_eb = t_crit_975 * sd_eb / math.sqrt(25)
    # Power for EB at true effect 5.32 pts
    ncp_eb = 5.32 / (sd_eb / math.sqrt(25))
    pwr_eb_532 = float(1.0 - stats.nct.cdf(t_crit_975, df=24, nc=ncp_eb) + stats.nct.cdf(-t_crit_975, df=24, nc=ncp_eb))

    out = {
        "blocker1_tag_density": {k: round(float(np.mean(v)), 4) for k, v in tag_diag.items()},
        "blocker1_means": {
            m: {met: round(float(np.mean(per_rev[m][met]) * 100.0), 2) for met in ("sub", "tr", "eb")}
            for m in ("stage1_alone", "pub_llm", "ct_bound", "ct_id_shuf", "ct_any_tag", "ct_tt")
        },
        "blocker2_correlation": {
            "pearson_r": round(float(pr_r), 4),
            "pearson_p": round(float(pr_p), 4),
            "spearman_rho": round(float(sp_r), 4),
            "spearman_p": round(float(sp_p), 4),
            "loo_pearson_min": min(loo_p, key=lambda x: x[1]),
            "loo_pearson_max": max(loo_p, key=lambda x: x[1]),
            "loo_pearson_n_nonsig": sum(1 for x in loo_p if x[2] >= 0.05),
            "loo_spearman_min": min(loo_s, key=lambda x: x[1]),
            "loo_spearman_max": max(loo_s, key=lambda x: x[1]),
            "early_breadth_up_count": eb_up,
            "early_breadth_sign_p": round(sign_p, 4),
        },
        "distribution_free_checks": df_checks,
        "hyperparam_sensitivity_posthoc": sens,
        "power_and_headroom": {
            "headroom_mean": round(statistics.mean(t25["per_review"][r]["rebal_headroom_70"] * 100.0 for r in rids), 2),
            "headroom_median": round(statistics.median(t25["per_review"][r]["rebal_headroom_70"] * 100.0 for r in rids), 2),
            "headroom_min": round(min(t25["per_review"][r]["rebal_headroom_70"] * 100.0 for r in rids), 2),
            "headroom_max": round(max(t25["per_review"][r]["rebal_headroom_70"] * 100.0 for r in rids), 2),
            "n_below_5pts": sum(1 for r in rids if t25["per_review"][r]["rebal_headroom_70"] < 0.05),
            "n_zero": sum(1 for r in rids if t25["per_review"][r]["rebal_headroom_70"] <= 1e-6),
            "primary_sd": sd_prim,
            "primary_ci_halfwidth": round(hw_prim, 2),
            "primary_mde_80pct": round(mde_prim_80, 2),
            "eb_sd": sd_eb,
            "eb_ci_halfwidth": round(hw_eb, 2),
            "eb_mde_80pct": round(mde_eb_80, 2),
            "eb_power_at_532": round(pwr_eb_532, 3),
        },
        "static_within_review_seed_sd_mean": {
            k: round(float(np.mean(v)), 3) for k, v in static_seed_sds.items()
        },
    }
    out_path = REPO / "paper" / "round7_diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
