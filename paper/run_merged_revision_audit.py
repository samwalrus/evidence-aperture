"""Reproducible Post-Hoc Audit & Optional Ablations for Merged Revision List (Commit > 1709971).

Strictly read-only against locked pre-registered artifacts (`manifest.json`, `test25_locked_rankings.json.gz`,
`test25_locked_protocol_results.json`, `test25_gemini35_flash_lite_3pass_scores/`, `test25_llama31_8b_*`,
`posthoc_test25_qwen25_14b_*`). Computes and saves all required post-hoc diagnostics (`L4`, `L5`, `C1` BH-FDR,
`M4`, `M5`, `M8`, `R1`-`R4`, `B1`-`B4`, `S2`) plus all three zero-API optional ablations (`X1`, `X2`, `X3`)
to `paper/merged_revision_audit.json`.
"""

from __future__ import annotations

import collections
import gzip
import json
import math
import pathlib
import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.feature_extraction.text import TfidfVectorizer

from evidence_aperture.benchmark import (
    evaluate_benchmark_order,
    evaluate_early_breadth,
    evaluate_trial_utility_curves,
    load_benchmark_manifest,
    load_pool_pmids,
)
from evidence_aperture.dssd import (
    active_dssd_screen,
    declared_aperture_direct_ru,
)
from experiments import verify_ccby_against_xml as vx
from experiments.run_locked_protocol import (
    _plausibility_ratio,
    canonicalize_clinical_table,
    score_memorization_against_truth,
)

REPO = pathlib.Path(__file__).resolve().parent.parent
BDIR = REPO / "benchmarks" / "ccby_v1"
SCORES_DIR = BDIR / "test25_gemini35_flash_lite_3pass_scores"
CLIN_DIR = BDIR / "test25_llama31_8b_clinical_tables"
RECORDS_CACHE = REPO / "data" / "ccby_v1_cache" / "pubmed_records.json"


def _paired_stats(a: Sequence[float], b: Sequence[float], n_boot: int = 10000, seed: int = 2026) -> dict:
    d = (np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) * 100.0
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tc = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    nz = d[np.abs(d) > 1e-12]
    wp = float(stats.wilcoxon(nz, alternative="two-sided").pvalue) if nz.size > 0 else 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = d[idx].mean(axis=1)
    return {
        "n": n,
        "mean": round(mean, 2),
        "t_ci": [round(mean - tc * se, 2), round(mean + tc * se, 2)],
        "boot_ci": [round(float(np.percentile(bm, 2.5)), 2), round(float(np.percentile(bm, 97.5)), 2)],
        "wilcoxon_p": round(wp, 4),
    }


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
    curves = evaluate_trial_utility_curves(
        rev, pool, order_indices, seed_pmids=[], axis=axis, k_max=100, gamma=0.5, alpha_ndcg=0.5
    )
    return {
        "sub": float(np.mean(sub_vals)),
        "tr": float(np.mean(tr_vals)),
        "eb": eb,
        "andcg3": float(curves["rU_aNDCG_ge3_trial"]),
    }


def _declared_aperture_additive_holder(
    facet_masks: np.ndarray,
    stage1_scores: np.ndarray,
    *,
    w_div: float = 0.5,
    holder_gamma: float = 0.5,
    min_score_ratio: float = 0.0,
    budget_limit: int = 105,
    seed: int = 42,
) -> List[int]:
    """Additive-relevance Holder variant (X1): score(d) = p_norm(d) * [(1 - w) + w * norm_gain(d)].

    Untagged records retain full (1 - w) * p_norm(d) relevance instead of multiplicative beta=0.08.
    """
    scores = np.asarray(stage1_scores, dtype=float)
    n = scores.size
    rng = np.random.default_rng(seed)
    scores_j = scores + rng.uniform(0.0, 1e-6, size=n)
    M = np.asarray(facet_masks, dtype=float)
    if M.ndim != 2 or M.shape[0] == 0:
        return [int(i) for i in np.argsort(-scores_j)[:budget_limit]]
    active_rows = [f for f in range(M.shape[0]) if float(M[f].sum()) >= 1e-6]
    if not active_rows:
        return [int(i) for i in np.argsort(-scores_j)[:budget_limit]]
    M_act = np.clip(M[active_rows], 0.0, 1.0)
    F = M_act.shape[0]
    row_sums = M_act.sum(axis=0)
    M_norm = M_act / np.maximum(1.0, row_sums)[None, :]

    s_min, s_max = float(scores.min()), float(scores.max())
    p_norm = (scores - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)
    p_norm_j = p_norm + rng.uniform(0.0, 1e-6, size=n)

    q_star = np.full(F, 1.0 / F, dtype=float)
    weights = q_star ** (1.0 - holder_gamma)
    max_single_gain = float(np.max(weights))  # at x=0, (1^gamma - 0^gamma) = 1.0

    x = np.zeros(F, dtype=float)
    seen = np.zeros(n, dtype=bool)
    order: List[int] = []
    limit = min(n, budget_limit)
    for _ in range(limit):
        rem = np.where(~seen)[0]
        if rem.size == 0:
            break
        plaus = rem[p_norm[rem] >= min_score_ratio]
        cand = plaus if plaus.size > 0 else rem
        du = weights * (((x + 1.0) ** holder_gamma) - (x ** holder_gamma))
        raw_gain = (M_norm[:, cand].T @ du) / max(1e-12, max_single_gain)
        sc = p_norm_j[cand] * ((1.0 - w_div) + w_div * raw_gain)
        best = int(cand[int(np.argmax(sc))])
        seen[best] = True
        order.append(best)
        x += M_act[:, best] * p_norm[best]
    return order


def _dl_meta_with_qbetween(trials: List[dict], axis: str) -> dict:
    """DerSimonian-Laird pooled + per-stratum + Cochrane Handbook 10.11 Q_between test."""
    def _dl(ts):
        y = np.array([t["primary_outcome"]["effect"] for t in ts], dtype=float)
        v = np.array([t["primary_outcome"]["se"] for t in ts], dtype=float) ** 2
        w_fe = 1.0 / v
        if len(y) == 1:
            return {"k": 1, "theta": float(y[0]), "var": float(v[0]), "rr": round(math.exp(float(y[0])), 2),
                    "ci": [round(math.exp(float(y[0]) - 1.96 * math.sqrt(float(v[0]))), 2),
                           round(math.exp(float(y[0]) + 1.96 * math.sqrt(float(v[0]))), 2)], "i2": 0.0}
        th_fe = float(np.sum(w_fe * y) / np.sum(w_fe))
        q = float(np.sum(w_fe * (y - th_fe) ** 2))
        df = len(y) - 1
        c = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
        tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0
        i2 = max(0.0, (q - df) / q * 100.0) if q > 0 else 0.0
        w_re = 1.0 / (v + tau2)
        th_re = float(np.sum(w_re * y) / np.sum(w_re))
        var_re = 1.0 / float(np.sum(w_re))
        se_re = math.sqrt(var_re)
        return {"k": len(y), "theta": th_re, "var": var_re, "rr": round(math.exp(th_re), 2),
                "ci": [round(math.exp(th_re - 1.96 * se_re), 2), round(math.exp(th_re + 1.96 * se_re), 2)],
                "i2": round(i2, 1)}

    strata = sorted({str(t["subgroups"][axis]) for t in trials})
    per_s = {s: _dl([t for t in trials if str(t["subgroups"][axis]) == s]) for s in strata}
    # Cochrane Handbook 10.11.3.1 random-effects test for subgroup differences (Q_between on subgroup RE estimates)
    th_s = np.array([per_s[s]["theta"] for s in strata], dtype=float)
    w_s = np.array([1.0 / per_s[s]["var"] for s in strata], dtype=float)
    th_bar = float(np.sum(w_s * th_s) / np.sum(w_s))
    q_between = float(np.sum(w_s * (th_s - th_bar) ** 2))
    df_b = len(strata) - 1
    p_between = float(stats.chi2.sf(q_between, df=df_b)) if df_b > 0 else 1.0
    i2_between = max(0.0, (q_between - df_b) / q_between * 100.0) if q_between > 0 else 0.0
    return {
        "overall": _dl(trials),
        "strata": per_s,
        "q_between": round(q_between, 3),
        "df": df_b,
        "p_between": round(p_between, 4),
        "i2_between": round(i2_between, 1),
    }


def main() -> None:
    manifest = load_benchmark_manifest(BDIR / "manifest.json")
    all_revs = manifest["reviews"]
    test_revs = [r for r in all_revs if r["eval_split"] != "dev_6_probed"]
    rev_map = {r["review_id"]: r for r in all_revs}
    t25 = json.loads((BDIR / "test25_locked_protocol_results.json").read_text())
    rk_t25 = json.loads(gzip.open(BDIR / "test25_locked_rankings.json.gz", "rt").read())["rankings"]
    ph = json.loads((REPO / "paper" / "posthoc_tagger_results.json").read_text())
    records = json.loads(RECORDS_CACHE.read_text())
    honest_facets_all = json.loads((BDIR / "honest_declared_facets.json").read_text())
    if "reviews" in honest_facets_all:
        honest_facets_all = honest_facets_all["reviews"]

    out: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # S2: Unique PMIDs across all 31 pools & 25 Test pools
    # ------------------------------------------------------------------
    all_entries = 0
    all_unique = set()
    test_entries = 0
    test_unique = set()
    for r in all_revs:
        pool = load_pool_pmids(BDIR / r["pool_pmids_file"])
        all_entries += len(pool)
        all_unique.update(pool)
        if r["eval_split"] != "dev_6_probed":
            test_entries += len(pool)
            test_unique.update(pool)
    out["S2_pool_counts"] = {
        "all_31_entries": all_entries,
        "all_31_unique_pmids": len(all_unique),
        "test_25_entries": test_entries,
        "test_25_unique_pmids": len(test_unique),
    }
    print("S2 pool counts:", out["S2_pool_counts"])

    # ------------------------------------------------------------------
    # L5: Exact match modes in verify_ccby_against_xml.py across all 843 links
    # ------------------------------------------------------------------
    xml_dir = REPO / "data" / "ccby_v1_cache" / "xmls"
    mode_counts = collections.Counter()
    submode_counts = collections.Counter()
    fallback_revs = collections.Counter()
    fallback_non_ay = []

    def _submatch(rf, pmid, rec):
        if rf is None:
            return "none"
        txt = " ".join("".join(rf.itertext()).split())
        pmids = {el.text.strip() for el in rf.iter("pub-id") if el.attrib.get("pub-id-type") == "pmid" and el.text}
        if str(pmid) in pmids:
            return "pmid"
        pdoi = (rec.get("doi") or "").strip().lower()
        if pdoi:
            dois = {el.text.strip().lower() for el in rf.iter("pub-id") if el.attrib.get("pub-id-type") == "doi" and el.text}
            if pdoi in dois or pdoi in txt.lower():
                return "doi"
        pt = (rec.get("title") or "").strip()
        npt = vx._norm(pt)
        if len(npt) >= 20 and npt in vx._norm(txt):
            return "exact_title"
        return "token_overlap"

    for r in all_revs:
        rid = r["review_id"]
        xml_path = vx._resolve_xml(r["pmcid"], [xml_dir], None)
        root = ET.parse(xml_path).getroot()
        if rid.startswith("CD"):
            studies = vx._extract_cochrane_studies(root)
            for tr in r["trials"]:
                tid = vx._norm_study_id(tr["trial_id"])
                xsid = tid if tid in studies else next((k for k in studies if k.lower() == tid.lower()), None)
                refs = studies.get(xsid, []) if xsid else []
                for p in tr.get("in_pool_pmids", []):
                    rec = records.get(str(p), {})
                    mr = next((rf for rf in refs if vx._ref_matches_pubmed_rec(rf, str(p), rec)), None)
                    mode_counts["cochrane_study_block"] += 1
                    submode_counts[f"cochrane_study_block:{_submatch(mr, str(p), rec)}"] += 1
        else:
            bib = list(root.iter("ref"))
            bib_by_num = {}
            for idx, rf in enumerate(bib, 1):
                lbl = "".join(rf.find("label").itertext()).strip().rstrip(".") if rf.find("label") is not None else str(idx)
                bib_by_num[lbl] = rf
                bib_by_num[str(idx)] = rf
            for tr in r["trials"]:
                tid = tr["trial_id"]
                m_nums = re.search(r"\[(\d+(?:\s*,\s*\d+)*)\]", tid)
                ref_nums = [x.strip() for x in m_nums.group(1).split(",")] if m_nums else []
                target_refs = [bib_by_num[n] for n in ref_nums if n in bib_by_num]
                for p in tr.get("in_pool_pmids", []):
                    rec = records.get(str(p), {})
                    if target_refs:
                        mr = next((rf for rf in target_refs if vx._ref_matches_pubmed_rec(rf, str(p), rec)), None)
                        mode_counts["noncochrane_cited_ref"] += 1
                        submode_counts[f"noncochrane_cited_ref:{_submatch(mr, str(p), rec)}"] += 1
                    else:
                        mr = next((rf for rf in bib if vx._ref_matches_pubmed_rec(rf, str(p), rec)), None)
                        mode_counts["noncochrane_whole_bib_fallback"] += 1
                        fallback_revs[rid] += 1
                        sm = _submatch(mr, str(p), rec)
                        submode_counts[f"noncochrane_whole_bib_fallback:{sm}"] += 1
                        rtxt = " ".join("".join(mr.itertext()).split()) if mr is not None else ""
                        m_ay = re.match(r"([A-Za-z\-']+).*?((?:19|20)\d{2})", tid)
                        ay_ok = bool(m_ay and (m_ay.group(1).lower() in rtxt.lower()) and (m_ay.group(2) in rtxt))
                        if not ay_ok:
                            fallback_non_ay.append({
                                "review_id": rid, "trial_id": tid, "pmid": str(p), "match_type": sm,
                                "pubmed_pubdate": rec.get("pubdate", ""),
                                "pubmed_title": (rec.get("title") or "")[:120],
                                "xml_ref_excerpt": rtxt[:220],
                            })

    out["L5_xml_match_modes"] = {
        "total": sum(mode_counts.values()),
        "mode_counts": dict(mode_counts),
        "submode_counts": dict(sorted(submode_counts.items())),
        "fallback_reviews": dict(fallback_revs),
        "n_fallback_reviews": len(fallback_revs),
        "fallback_non_auto_surname_year": fallback_non_ay,
    }
    print("L5 XML modes:", out["L5_xml_match_modes"]["mode_counts"], "n_fallback_revs=", len(fallback_revs))
    for item in fallback_non_ay:
        print("  ADJUDICATE:", item["review_id"], item["trial_id"], item["pmid"], "|", item["xml_ref_excerpt"][:120])

    # ------------------------------------------------------------------
    # L4: Hand-check all 17 recalled trials + exact-year / suffix audit
    # ------------------------------------------------------------------
    l4_details = []
    for r in test_revs:
        rid = r["review_id"]
        sc = json.loads(gzip.open(SCORES_DIR / f"{rid}.scores.json.gz", "rt").read())
        mr = sc.get("memorization_raw", {})
        mt = score_memorization_against_truth(mr.get("recalled_trials", []), r)
        if mt["n_matched_truth"] > 0:
            truth_ids = [t["trial_id"] for t in r["trials"]]
            for mp in mt["matched_trials"]:
                # Does recalled exactly match ANY truth trial (allowing a/b/c suffix on same year)?
                rec_s = mp["recalled"]
                exact_in_truth = any(
                    re.sub(r"[^a-z0-9]+", " ", rec_s.lower()).strip() == re.sub(r"[a-z]$", "", re.sub(r"[^a-z0-9]+", " ", tid.lower()).strip())
                    or re.sub(r"[^a-z0-9]+", " ", rec_s.lower()).strip() == re.sub(r"[^a-z0-9]+", " ", tid.lower()).strip()
                    for tid in truth_ids
                )
                l4_details.append({
                    "review_id": rid, "recalled": rec_s, "code_matched": mp["matched_trial_id"],
                    "exact_year_match_exists_in_truth": exact_in_truth,
                })
    out["L4_recalled_trials_audit"] = {
        "n_code_matched": len(l4_details),
        "n_true_exact_year_in_truth": sum(1 for x in l4_details if x["exact_year_match_exists_in_truth"]),
        "n_code_paired_wrong_suffix_entry": sum(
            1 for x in l4_details if re.findall(r"(?:19|20)\d{2}", x["recalled"]) != re.findall(r"(?:19|20)\d{2}", x["code_matched"])
        ),
        "details": l4_details,
    }
    print("L4 audit:", {k: v for k, v in out["L4_recalled_trials_audit"].items() if k != "details"})

    # ------------------------------------------------------------------
    # M4: Formal pre-specified axes audit (3 formal vs 5 pre_specified flag)
    # ------------------------------------------------------------------
    m4_list = []
    for r in test_revs:
        ax = r["primary_subgroup_axis"]
        am = r["subgroup_axes"][ax]
        if am.get("pre_specified"):
            m4_list.append({
                "review_id": r["review_id"], "axis": ax, "axis_type": am.get("axis_type"),
                "pre_specified": am.get("pre_specified"), "source_sentence": am.get("source_sentence", "")[:140],
            })
    out["M4_pre_specified_audit"] = m4_list
    print("M4 pre_specified test reviews:", [(x["review_id"], x["axis_type"]) for x in m4_list])

    # ------------------------------------------------------------------
    # M5: Post-March-2026 sensitivity analysis (Gemini 3.5 Flash-Lite cutoff = March 2026)
    # ------------------------------------------------------------------
    dates = sorted([(r["pub_date"], r["review_id"], r["temporal_split"], r["eval_split"]) for r in test_revs])
    post_mar_rids = [r["review_id"] for r in test_revs if r["pub_date"] > "2026-03-31"]
    pre_or_mar_post_rids = [r["review_id"] for r in test_revs if r["temporal_split"] == "post_cutoff" and r["pub_date"] <= "2026-03-31"]
    ap_pm = [t25["per_review"][rid]["methods"]["declared_aperture_holder"]["avgK_sub_ge3"] for rid in post_mar_rids]
    s1_pm = [t25["per_review"][rid]["methods"]["stage1_alone"]["avgK_sub_ge3"] for rid in post_mar_rids]
    ap_pm_eb = [t25["per_review"][rid]["methods"]["declared_aperture_holder"]["early_breadth"] for rid in post_mar_rids]
    s1_pm_eb = [t25["per_review"][rid]["methods"]["stage1_alone"]["early_breadth"] for rid in post_mar_rids]
    out["M5_post_march_2026"] = {
        "n_post_march_2026": len(post_mar_rids),
        "reviews_labelled_post_cutoff_but_on_or_before_2026_03_31": pre_or_mar_post_rids,
        "post_march_rids": post_mar_rids,
        "aperture_vs_stage1_primary": _paired_stats(ap_pm, s1_pm),
        "aperture_vs_stage1_eb": _paired_stats(ap_pm_eb, s1_pm_eb),
        "all_test25_dates": dates,
    }
    print("M5 post-March 2026 (n=%d):" % len(post_mar_rids), out["M5_post_march_2026"]["aperture_vs_stage1_primary"], "pre/in March:", pre_or_mar_post_rids)

    # ------------------------------------------------------------------
    # C1: Benjamini-Hochberg FDR across all 40 Table-4 contrasts
    # ------------------------------------------------------------------
    t4_pvals = []
    for tname in ("llama31_8b_locked", "qwen25_14b_posthoc"):
        for fkind in ("honest", "published"):
            for arm in ("aperture_holder", "turn_taking_plus_gen", "xquad", "id_shuffled", "any_tag"):
                for met in ("diff_sub_vs_s1", "diff_eb_vs_s1"):
                    st = ph[tname][fkind]["arms"][arm][met]
                    t4_pvals.append((st["wilcoxon_p"], tname, fkind, arm, met, st["mean"]))
    m_tests = len(t4_pvals)
    order_idx = np.argsort([x[0] for x in t4_pvals])
    q_vals = np.zeros(m_tests)
    prev_q = 1.0
    for rank_rev in range(m_tests - 1, -1, -1):
        i = order_idx[rank_rev]
        p = t4_pvals[i][0]
        q = min(prev_q, p * m_tests / (rank_rev + 1))
        q_vals[i] = q
        prev_q = q
    bh_rows = [
        {"tagger": t4_pvals[i][1], "facet_set": t4_pvals[i][2], "arm": t4_pvals[i][3],
         "metric": t4_pvals[i][4], "mean": t4_pvals[i][5], "wilcoxon_p": t4_pvals[i][0], "bh_q": round(float(q_vals[i]), 4)}
        for i in order_idx
    ]
    pos_bh = [x for x in bh_rows if x["mean"] > 0]
    out["C1_table4_bh_fdr"] = {
        "n_contrasts": m_tests,
        "n_positive_p_lt_005": sum(1 for x in pos_bh if x["wilcoxon_p"] < 0.05),
        "n_positive_q_lt_005": sum(1 for x in pos_bh if x["bh_q"] < 0.05),
        "smallest_positive_q": pos_bh[0] if pos_bh else None,
        "top_10_by_p": bh_rows[:10],
    }
    print("C1 BH-FDR:", out["C1_table4_bh_fdr"]["n_positive_p_lt_005"], "pos p<0.05; smallest pos q:", out["C1_table4_bh_fdr"]["smallest_positive_q"])

    # ------------------------------------------------------------------
    # M8 & R4: Recompute EXACT tag diagnostics from saved tag maps (tagged-set & all-in-pool)
    # ------------------------------------------------------------------
    m8_out = {}
    for tkey, hdir, pdir in [
        ("llama31_8b_locked", BDIR / "test25_llama31_8b_honest_tags", BDIR / "test25_llama31_8b_published_tags"),
        ("qwen25_14b_posthoc", BDIR / "posthoc_test25_qwen25_14b_honest_tags", BDIR / "posthoc_test25_qwen25_14b_published_tags"),
    ]:
        t_res = {}
        for fkind, fdir in (("honest", hdir), ("published", pdir)):
            rel_tag_fr, irrel_tag_fr, rel_mul_fr, irrel_mul_fr = [], [], [], []
            acc_tagged, acc_all, gains = [], [], []
            per_rev_acc = {}
            for r in test_revs:
                rid = r["review_id"]
                tobj = json.loads(gzip.open(fdir / f"{rid}.declared_tags.json.gz", "rt").read())
                tmap = tobj["tags"]
                tagged_pmids = set(tmap.keys())
                axis = r["primary_subgroup_axis"]
                truth = {}
                for tr in r["trials"]:
                    if tr.get("in_pubmed_pool"):
                        g = str(tr["subgroups"][axis])
                        for p in tr.get("in_pool_pmids", []):
                            truth.setdefault(str(p), set()).add(g)
                rel_in_t = [p for p in tagged_pmids if p in truth]
                irrel_in_t = [p for p in tagged_pmids if p not in truth]
                rel_tag_fr.append(float(np.mean([len(tmap[p]) > 0 for p in rel_in_t])))
                irrel_tag_fr.append(float(np.mean([len(tmap[p]) > 0 for p in irrel_in_t])))
                rel_mul_fr.append(float(np.mean([len(tmap[p]) > 1 for p in rel_in_t])))
                irrel_mul_fr.append(float(np.mean([len(tmap[p]) > 1 for p in irrel_in_t])))
                if fkind == "published":
                    h_t = sum(1 for p in rel_in_t if set(tmap[p]) == truth[p])
                    h_a = sum(1 for p in truth if set(tmap.get(p, [])) == truth[p])
                    at = 100.0 * h_t / len(rel_in_t)
                    aa = 100.0 * h_a / len(truth)
                    acc_tagged.append(at)
                    acc_all.append(aa)
                    pr = ph[tkey]["published"]["per_review"][rid]
                    gains.append(100.0 * (pr["aperture_sub"] - pr["s1_sub"]))
                    per_rev_acc[rid] = {"acc_saved_tagged_set": round(at, 2), "acc_all_in_pool": round(aa, 2),
                                        "n_rel_tagged_set": len(rel_in_t), "n_rel_all_pool": len(truth)}
            block = {
                "rel_tagged_frac": round(float(np.mean(rel_tag_fr)), 4),
                "irrel_tagged_frac": round(float(np.mean(irrel_tag_fr)), 4),
                "rel_multi_frac": round(float(np.mean(rel_mul_fr)), 4),
                "irrel_multi_frac": round(float(np.mean(irrel_mul_fr)), 4),
            }
            if fkind == "published":
                for bname, xs in (("saved_tagged_200", acc_tagged), ("all_in_pool", acc_all)):
                    sp = stats.spearmanr(xs, gains)
                    pe = stats.pearsonr(xs, gains)
                    loo_sp = [stats.spearmanr(xs[:i] + xs[i + 1:], gains[:i] + gains[i + 1:]) for i in range(25)]
                    loo_pe = [stats.pearsonr(xs[:i] + xs[i + 1:], gains[:i] + gains[i + 1:]) for i in range(25)]
                    block[bname] = {
                        "mean": round(float(np.mean(xs)), 2),
                        "median": round(float(np.median(xs)), 2),
                        "min": round(float(np.min(xs)), 2),
                        "max": round(float(np.max(xs)), 2),
                        "spearman_rho": round(float(sp.statistic), 4),
                        "spearman_p": round(float(sp.pvalue), 4),
                        "loo_spearman_range": [round(min(x.statistic for x in loo_sp), 4), round(max(x.statistic for x in loo_sp), 4)],
                        "loo_spearman_nonsig_of_25": sum(1 for x in loo_sp if x.pvalue >= 0.05),
                        "pearson_r": round(float(pe.statistic), 4),
                        "pearson_p": round(float(pe.pvalue), 4),
                        "loo_pearson_range": [round(min(x.statistic for x in loo_pe), 4), round(max(x.statistic for x in loo_pe), 4)],
                        "loo_pearson_nonsig_of_25": sum(1 for x in loo_pe if x.pvalue >= 0.05),
                    }
                block["per_review"] = per_rev_acc
            t_res[fkind] = block
        m8_out[tkey] = t_res
    out["M8_R4_exact_tag_diagnostics"] = m8_out
    print("M8/R4 Llama saved_200:", m8_out["llama31_8b_locked"]["published"]["saved_tagged_200"])
    print("M8/R4 Qwen  saved_200:", m8_out["qwen25_14b_posthoc"]["published"]["saved_tagged_200"])
    print("M8/R4 Qwen  all_pool :", m8_out["qwen25_14b_posthoc"]["published"]["all_in_pool"])

    # ------------------------------------------------------------------
    # R1 & T3: Whole-stratum omission table across K = 5, 10, 15, 20, 25, 50, 100
    # ------------------------------------------------------------------
    ks_r1 = (5, 10, 15, 20, 25, 50, 100)
    r1_methods = ("stage1_alone", "declared_aperture_holder", "declared_turn_taking_plus_gen", "declared_xquad")
    r1_out = {m: {} for m in r1_methods}
    high_recall_omission_check = {k: 0 for k in (25, 50, 100)}
    total_runs_check = 0
    for r in test_revs:
        rid = r["review_id"]
        axis = r["primary_subgroup_axis"]
        in_pool_trials = [t for t in r["trials"] if t.get("in_pubmed_pool")]
        all_strata = sorted({str(t["subgroups"][axis]) for t in in_pool_trials})
        pmid_to_trials: Dict[str, List[tuple]] = {}
        for t in in_pool_trials:
            for p in t.get("in_pool_pmids", []):
                pmid_to_trials.setdefault(str(p), []).append((t["trial_id"], str(t["subgroups"][axis])))
        n_tr = len(in_pool_trials)
        for m in r1_methods:
            seed_orders = rk_t25[rid][m]
            for k in ks_r1:
                miss_flags = []
                for ord_pmids in seed_orders:
                    found_tr = set()
                    found_st = set()
                    for p in ord_pmids[:k]:
                        for tid, st in pmid_to_trials.get(str(p), []):
                            found_tr.add(tid)
                            found_st.add(st)
                    missed_any = len(found_st) < len(all_strata)
                    miss_flags.append(1.0 if missed_any else 0.0)
                    if m == "stage1_alone" and k in (25, 50, 100):
                        if (len(found_tr) / n_tr) >= 0.80 and missed_any:
                            high_recall_omission_check[k] += 1
                r1_out[m].setdefault(str(k), []).append(float(np.mean(miss_flags)))
        total_runs_check += len(rk_t25[rid]["stage1_alone"])

    r1_summary = {
        m: {k: round(100.0 * float(np.mean(vals)), 1) for k, vals in kmap.items()}
        for m, kmap in r1_out.items()
    }
    r1_diff_ap_vs_s1 = {
        str(k): _paired_stats(r1_out["declared_aperture_holder"][str(k)], r1_out["stage1_alone"][str(k)])
        for k in ks_r1
    }
    out["R1_T3_whole_stratum_omission"] = {
        "pct_rankings_missing_ge1_stratum": r1_summary,
        "diff_aperture_minus_stage1_pct_pts": r1_diff_ap_vs_s1,
        "stage1_runs_ge80pct_recall_and_missing_stratum": high_recall_omission_check,
        "total_stage1_review_seed_runs": total_runs_check,
    }
    print("R1 omission %:", r1_summary)
    print("T3 high-recall (>=80%) + missing stratum count:", high_recall_omission_check, "out of", total_runs_check)

    # ------------------------------------------------------------------
    # R2: Weighting decomposition (equal-strata vs equal-study/trial weighting)
    # ------------------------------------------------------------------
    r2_out = {}
    for label, m_a, m_b in [
        ("static_tfidf", "tfidf_lex_aperture_holder", "tfidf_alone"),
        ("active_tfidf", "active_tfidf_aperture", "active_tfidf_greedy"),
        ("strong_llm_honest", "declared_aperture_holder", "stage1_alone"),
    ]:
        sub_a = [t25["per_review"][r["review_id"]]["methods"][m_a]["avgK_sub_ge3"] for r in test_revs]
        sub_b = [t25["per_review"][r["review_id"]]["methods"][m_b]["avgK_sub_ge3"] for r in test_revs]
        tr_a = [t25["per_review"][r["review_id"]]["methods"][m_a]["avgK_trial_rec"] for r in test_revs]
        tr_b = [t25["per_review"][r["review_id"]]["methods"][m_b]["avgK_trial_rec"] for r in test_revs]
        # Also compute equal-study weighting strictly over >=3-trial strata studies (exact ChatGPT check!)
        eq_study_ge3_a, eq_study_ge3_b = [], []
        for r in test_revs:
            rid = r["review_id"]
            if m_a not in rk_t25[rid] or m_b not in rk_t25[rid]:
                continue
            axis = r["primary_subgroup_axis"]
            in_pool = [t for t in r["trials"] if t.get("in_pubmed_pool")]
            scounts = collections.Counter(str(t["subgroups"][axis]) for t in in_pool)
            ge3_trials = [t for t in in_pool if scounts[str(t["subgroups"][axis])] >= 3]
            p2t = {}
            for t in ge3_trials:
                for p in t.get("in_pool_pmids", []):
                    p2t.setdefault(str(p), set()).add(t["trial_id"])
            for lst, mname in ((eq_study_ge3_a, m_a), (eq_study_ge3_b, m_b)):
                s_vals = []
                for ord_pmids in rk_t25[rid][mname]:
                    k_recs = []
                    for kf in (25, 50, 100):
                        found = set()
                        for p in ord_pmids[:kf]:
                            found.update(p2t.get(str(p), set()))
                        k_recs.append(len(found) / len(ge3_trials))
                    s_vals.append(float(np.mean(k_recs)))
                lst.append(float(np.mean(s_vals)))

        d_sub = np.array(sub_a) - np.array(sub_b)
        d_tr = np.array(tr_a) - np.array(tr_b)
        entry = {
            "equal_strata_ge3": _paired_stats(sub_a, sub_b),
            "equal_study_all_trials": _paired_stats(tr_a, tr_b),
            "diff_strata_minus_all_trials": _paired_stats(d_sub, d_tr),
        }
        if len(eq_study_ge3_a) == len(test_revs):
            d_eq3 = np.array(eq_study_ge3_a) - np.array(eq_study_ge3_b)
            entry["equal_study_ge3_trials"] = _paired_stats(eq_study_ge3_a, eq_study_ge3_b)
            entry["diff_strata_minus_ge3_trials"] = _paired_stats(d_sub, d_eq3)
        r2_out[label] = entry
    out["R2_weighting_decomposition"] = r2_out
    print("R2 static_tfidf:", r2_out["static_tfidf"])
    print("R2 strong_llm:", r2_out["strong_llm_honest"])

    # ------------------------------------------------------------------
    # B1-B4: PMC13610895 denominators + non-comparative tegoprazan at K=25 + Q_between tests
    # ------------------------------------------------------------------
    r_pcab = rev_map["PMC13610895"]
    ax_p = r_pcab["primary_subgroup_axis"]
    in_pool_p = [t for t in r_pcab["trials"] if t.get("in_pubmed_pool")]
    comp_p = [t for t in in_pool_p if t.get("primary_outcome")]
    # Count how often stage1_alone finds ANY tegoprazan study (comparative or non-comparative) at K=15,25,50
    tego_any_hits = {}
    tego_comp_hits = {}
    p2t_all = {}
    p2t_comp = {}
    for t in in_pool_p:
        st = str(t["subgroups"][ax_p])
        for p in t.get("in_pool_pmids", []):
            p2t_all.setdefault(str(p), []).append((t["trial_id"], st))
            if t.get("primary_outcome"):
                p2t_comp.setdefault(str(p), []).append((t["trial_id"], st))
    for k in (15, 25, 50):
        any_seeds = 0
        comp_seeds = 0
        for ord_pmids in rk_t25["PMC13610895"]["stage1_alone"]:
            got_any = any(st == "tegoprazan" for p in ord_pmids[:k] for _, st in p2t_all.get(str(p), []))
            got_comp = any(st == "tegoprazan" for p in ord_pmids[:k] for _, st in p2t_comp.get(str(p), []))
            any_seeds += int(got_any)
            comp_seeds += int(got_comp)
        tego_any_hits[f"K={k}"] = any_seeds
        tego_comp_hits[f"K={k}"] = comp_seeds

    r_uas = rev_map["PMC13739964"]
    comp_u = [t for t in r_uas["trials"] if t.get("in_pubmed_pool") and t.get("primary_outcome")]
    out["B1_B4_meta_checks"] = {
        "PMC13610895": {
            "n_in_pool_studies": len(in_pool_p),
            "n_comparative_in_pool": len(comp_p),
            "by_agent_in_pool": dict(collections.Counter(str(t["subgroups"][ax_p]) for t in in_pool_p)),
            "by_agent_comparative": dict(collections.Counter(str(t["subgroups"][ax_p]) for t in comp_p)),
            "stage1_tegoprazan_any_study_seeds_of_20": tego_any_hits,
            "stage1_tegoprazan_comparative_seeds_of_20": tego_comp_hits,
            "dl_q_between": _dl_meta_with_qbetween(comp_p, ax_p),
        },
        "PMC13739964": {
            "n_total_studies": len(r_uas["trials"]),
            "n_in_pool_studies": sum(1 for t in r_uas["trials"] if t.get("in_pubmed_pool")),
            "n_total_with_fever": sum(1 for t in r_uas["trials"] if t.get("primary_outcome")),
            "n_in_pool_with_fever": len(comp_u),
            "dl_q_between": _dl_meta_with_qbetween(comp_u, r_uas["primary_subgroup_axis"]),
        },
    }
    print("B1 PMC13610895 tego any vs comp seeds:", tego_any_hits, tego_comp_hits)
    print("B3 Q_between PMC13610895:", out["B1_B4_meta_checks"]["PMC13610895"]["dl_q_between"]["q_between"],
          "p=", out["B1_B4_meta_checks"]["PMC13610895"]["dl_q_between"]["p_between"])
    print("B3 Q_between PMC13739964:", out["B1_B4_meta_checks"]["PMC13739964"]["dl_q_between"]["q_between"],
          "p=", out["B1_B4_meta_checks"]["PMC13739964"]["dl_q_between"]["p_between"])

    # ------------------------------------------------------------------
    # X1: Ablate untagged floor (beta sweep + additive Holder) under Qwen2.5-14B tags
    # ------------------------------------------------------------------
    seeds = list(range(42, 62))
    bcap = 105
    rids = [r["review_id"] for r in test_revs]
    s1_sub = [t25["per_review"][rid]["methods"]["stage1_alone"]["avgK_sub_ge3"] for rid in rids]
    s1_tr = [t25["per_review"][rid]["methods"]["stage1_alone"]["avgK_trial_rec"] for rid in rids]
    s1_eb = [t25["per_review"][rid]["methods"]["stage1_alone"]["early_breadth"] for rid in rids]

    x1_out = {}
    for fkind, fdir in (
        ("honest", BDIR / "posthoc_test25_qwen25_14b_honest_tags"),
        ("published", BDIR / "posthoc_test25_qwen25_14b_published_tags"),
    ):
        variants = [
            ("mult_beta_0.00", "mult", 0.00),
            ("mult_beta_0.08_locked", "mult", 0.08),
            ("mult_beta_0.25", "mult", 0.25),
            ("mult_beta_0.50", "mult", 0.50),
            ("mult_beta_1.00", "mult", 1.00),
            ("additive_holder_w0.30", "add", 0.30),
            ("additive_holder_w0.50", "add", 0.50),
        ]
        res_v = {v[0]: {"sub": [], "tr": [], "eb": [], "andcg3": []} for v in variants}
        for rev in test_revs:
            rid = rev["review_id"]
            pool = load_pool_pmids(BDIR / rev["pool_pmids_file"])
            n = len(pool)
            p2i = {p: i for i, p in enumerate(pool)}
            sc_obj = json.loads(gzip.open(SCORES_DIR / f"{rid}.scores.json.gz", "rt").read())
            s1 = np.array([float(sc_obj["scores"][p]) for p in pool], dtype=float)
            pr = _plausibility_ratio(s1, top_m=120)
            tobj = json.loads(gzip.open(fdir / f"{rid}.declared_tags.json.gz", "rt").read())
            fids = [str(f["id"]) for f in tobj["facets"]]
            M = np.zeros((len(fids), n), dtype=float)
            for p, flist in tobj["tags"].items():
                if p in p2i:
                    col = p2i[p]
                    fset = set(str(x) for x in flist)
                    for ri, fid in enumerate(fids):
                        if fid in fset:
                            M[ri, col] = 1.0

            s_acc = {v[0]: {"sub": [], "tr": [], "eb": [], "andcg3": []} for v in variants}
            for sd in seeds:
                rng = np.random.default_rng(sd)
                s1_j = s1 + rng.uniform(0.0, 1e-5, size=n)
                for vname, vtype, vparam in variants:
                    if vtype == "mult":
                        idxs = declared_aperture_direct_ru(
                            M, s1, concavity="holder", target_mode="equal",
                            min_score_ratio=pr, base_floor=vparam, budget_limit=bcap, seed=sd,
                        )
                    else:
                        idxs = _declared_aperture_additive_holder(
                            M, s1, w_div=vparam, holder_gamma=0.5,
                            min_score_ratio=pr, budget_limit=bcap, seed=sd,
                        )
                    ev = _eval_indices(rev, pool, _pad_to_cap(idxs, s1_j, bcap))
                    for met in ("sub", "tr", "eb", "andcg3"):
                        s_acc[vname][met].append(ev[met])
            for vname, _, _ in variants:
                for met in ("sub", "tr", "eb", "andcg3"):
                    res_v[vname][met].append(float(np.mean(s_acc[vname][met])))

        x1_out[fkind] = {
            vname: {
                "sub_mean": round(100.0 * float(np.mean(res_v[vname]["sub"])), 2),
                "tr_mean": round(100.0 * float(np.mean(res_v[vname]["tr"])), 2),
                "eb_mean": round(100.0 * float(np.mean(res_v[vname]["eb"])), 2),
                "andcg3_mean": round(float(np.mean(res_v[vname]["andcg3"])), 4),
                "diff_sub_vs_s1": _paired_stats(res_v[vname]["sub"], s1_sub),
                "diff_tr_vs_s1": _paired_stats(res_v[vname]["tr"], s1_tr),
                "diff_eb_vs_s1": _paired_stats(res_v[vname]["eb"], s1_eb),
            }
            for vname, _, _ in variants
        }
    out["X1_qwen_untagged_floor_ablation"] = x1_out
    print("\n=== X1: Qwen2.5-14B Untagged Floor & Additive Holder Ablation ===")
    for fk in ("honest", "published"):
        print(f"  [{fk}]")
        for vn, d in x1_out[fk].items():
            print(f"    {vn:24s}: Prim={d['sub_mean']:5.2f}% ({d['diff_sub_vs_s1']['mean']:+.2f} {d['diff_sub_vs_s1']['t_ci']}), "
                  f"EB={d['eb_mean']:5.2f}% ({d['diff_eb_vs_s1']['mean']:+.2f} {d['diff_eb_vs_s1']['t_ci']}, p={d['diff_eb_vs_s1']['wilcoxon_p']:.4f})")

    # ------------------------------------------------------------------
    # X2: Query-expansion comparator for static TF-IDF (no interleaving)
    # ------------------------------------------------------------------
    x2_sub, x2_tr, x2_eb, x2_andcg = [], [], [], []
    tf_alone_sub = [t25["per_review"][rid]["methods"]["tfidf_alone"]["avgK_sub_ge3"] for rid in rids]
    tf_ap_sub = [t25["per_review"][rid]["methods"]["tfidf_lex_aperture_holder"]["avgK_sub_ge3"] for rid in rids]
    tf_ap_eb = [t25["per_review"][rid]["methods"]["tfidf_lex_aperture_holder"]["early_breadth"] for rid in rids]
    tf_alone_eb = [t25["per_review"][rid]["methods"]["tfidf_alone"]["early_breadth"] for rid in rids]
    for rev in test_revs:
        rid = rev["review_id"]
        pool = load_pool_pmids(BDIR / rev["pool_pmids_file"])
        n = len(pool)
        h_facets = honest_facets_all[rid]
        if isinstance(h_facets, dict):
            h_facets = h_facets.get("facets", [])
        docs = [f"{records[p]['title']}. {records[p]['abstract']}" for p in pool]
        q_exp = str(rev["title"]) + " " + " ".join(str(f.get("query", f.get("label", ""))) for f in h_facets)
        vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words="english")
        mat = vec.fit_transform([q_exp] + docs)
        s_exp = (mat[1:] @ mat[0:1].T).toarray().ravel()
        s_vals, t_vals, e_vals, a_vals = [], [], [], []
        for sd in seeds:
            rng = np.random.default_rng(sd)
            s_j = s_exp + rng.uniform(0.0, 1e-6, size=n)
            idxs = [int(i) for i in np.argsort(-s_j)[:bcap]]
            ev = _eval_indices(rev, pool, idxs)
            s_vals.append(ev["sub"])
            t_vals.append(ev["tr"])
            e_vals.append(ev["eb"])
            a_vals.append(ev["andcg3"])
        x2_sub.append(float(np.mean(s_vals)))
        x2_tr.append(float(np.mean(t_vals)))
        x2_eb.append(float(np.mean(e_vals)))
        x2_andcg.append(float(np.mean(a_vals)))

    out["X2_tfidf_query_expansion"] = {
        "tfidf_expanded_query_alone": {
            "sub_mean": round(100.0 * float(np.mean(x2_sub)), 2),
            "tr_mean": round(100.0 * float(np.mean(x2_tr)), 2),
            "eb_mean": round(100.0 * float(np.mean(x2_eb)), 2),
            "andcg3_mean": round(float(np.mean(x2_andcg)), 4),
            "diff_vs_tfidf_alone_sub": _paired_stats(x2_sub, tf_alone_sub),
            "diff_vs_tfidf_alone_eb": _paired_stats(x2_eb, tf_alone_eb),
            "aperture_minus_expanded_sub": _paired_stats(tf_ap_sub, x2_sub),
            "aperture_minus_expanded_eb": _paired_stats(tf_ap_eb, x2_eb),
        }
    }
    print("\n=== X2: Static TF-IDF Query Expansion (No Interleaving) ===")
    print(" ", out["X2_tfidf_query_expansion"]["tfidf_expanded_query_alone"])

    # ------------------------------------------------------------------
    # X3: Cadence-matched greedy comparator (`active_greedy_batch10`, refresh_every=10)
    # ------------------------------------------------------------------
    x3_sub, x3_tr, x3_eb, x3_andcg = [], [], [], []
    ag_sub = [t25["per_review"][rid]["methods"]["active_greedy"]["avgK_sub_ge3"] for rid in rids]
    ps_sub = [t25["per_review"][rid]["methods"]["active_pysubgroup_dssd"]["avgK_sub_ge3"] for rid in rids]
    ea_sub = [t25["per_review"][rid]["methods"]["active_ea_soft_holder"]["avgK_sub_ge3"] for rid in rids]
    for rev in test_revs:
        rid = rev["review_id"]
        pool = load_pool_pmids(BDIR / rev["pool_pmids_file"])
        n = len(pool)
        sc_obj = json.loads(gzip.open(SCORES_DIR / f"{rid}.scores.json.gz", "rt").read())
        s1 = np.array([float(sc_obj["scores"][p]) for p in pool], dtype=float)
        rel_pmids = {str(p) for tr in rev["trials"] if tr.get("in_pubmed_pool") for p in tr.get("in_pool_pmids", [])}
        y_true = np.array([1 if p in rel_pmids else 0 for p in pool], dtype=int)
        raw_rows = json.loads(gzip.open(CLIN_DIR / f"{rid}.clinical.json.gz", "rt").read())["rows"]
        clin_df = canonicalize_clinical_table([raw_rows.get(p, {}) for p in pool])
        rec_list = [records.get(p, {"title": "", "abstract": ""}) for p in pool]
        texts = [f"{r.get('title', '')}. {r.get('abstract', '')}" for r in rec_list]
        X_tfidf_sp = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), stop_words="english").fit_transform(texts)
        X_attr = pd.get_dummies(clin_df, dummy_na=False).to_numpy(dtype=np.float32)
        X_joint = sparse.hstack([X_tfidf_sp, sparse.csr_matrix(0.35 * X_attr)], format="csr") if X_attr.shape[1] > 0 else X_tfidf_sp.tocsr()
        m_plaus = min(n, 120)
        s_vals, t_vals, e_vals, a_vals = [], [], [], []
        for sd in seeds:
            rng = np.random.default_rng(sd)
            s1_j = s1 + rng.uniform(0.0, 1e-5, size=n)
            ord_b10, _ = active_dssd_screen(
                clin_df, X_joint, s1, y_true, strategy="active_greedy_batch10",
                k_subgroups=6, refresh_every=10, plausible_top_m=m_plaus, budget_limit=bcap, seed=sd,
            )
            ev = _eval_indices(rev, pool, _pad_to_cap(ord_b10, s1_j, bcap))
            s_vals.append(ev["sub"])
            t_vals.append(ev["tr"])
            e_vals.append(ev["eb"])
            a_vals.append(ev["andcg3"])
        x3_sub.append(float(np.mean(s_vals)))
        x3_tr.append(float(np.mean(t_vals)))
        x3_eb.append(float(np.mean(e_vals)))
        x3_andcg.append(float(np.mean(a_vals)))

    out["X3_cadence_matched_active_greedy_batch10"] = {
        "sub_mean": round(100.0 * float(np.mean(x3_sub)), 2),
        "tr_mean": round(100.0 * float(np.mean(x3_tr)), 2),
        "eb_mean": round(100.0 * float(np.mean(x3_eb)), 2),
        "andcg3_mean": round(float(np.mean(x3_andcg)), 4),
        "diff_vs_stage1_sub": _paired_stats(x3_sub, s1_sub),
        "diff_vs_active_greedy_per_paper_sub": _paired_stats(x3_sub, ag_sub),
        "active_pysubgroup_minus_batch10_sub": _paired_stats(ps_sub, x3_sub),
        "active_ea_soft_minus_batch10_sub": _paired_stats(ea_sub, x3_sub),
    }
    print("\n=== X3: Cadence-Matched active_greedy_batch10 (refresh_every=10) ===")
    print(" ", out["X3_cadence_matched_active_greedy_batch10"])

    out_path = REPO / "paper" / "merged_revision_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved complete merged revision audit to {out_path}")


if __name__ == "__main__":
    main()
