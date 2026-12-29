"""Compute Item-9 worked meta-analytic illustration (PMC13610895 & PMC13739964)
and UK DRI neurodegeneration/dementia case-study table (PMC13233350, PMC13215817, PMC13281054).

Strictly read-only against committed frozen rankings (`test25_locked_rankings.json.gz`,
`dev_locked_rankings.json.gz`) and `manifest.json`. Saves `paper/item9_neuro_summary.json`.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parent.parent
BDIR = REPO / "benchmarks" / "ccby_v1"


def dl_meta(effects: List[float], ses: List[float]) -> Optional[dict]:
    if not effects:
        return None
    y = np.asarray(effects, dtype=float)
    v = np.asarray(ses, dtype=float) ** 2
    w_fe = 1.0 / v
    if len(y) == 1:
        se = float(math.sqrt(v[0]))
        return {
            "k": 1,
            "log_rr": round(float(y[0]), 4),
            "se": round(se, 4),
            "rr": round(float(math.exp(y[0])), 2),
            "ci": [round(float(math.exp(y[0] - 1.96 * se)), 2), round(float(math.exp(y[0] + 1.96 * se)), 2)],
            "tau2": 0.0,
            "i2": 0.0,
        }
    th_fe = float(np.sum(w_fe * y) / np.sum(w_fe))
    q_stat = float(np.sum(w_fe * (y - th_fe) ** 2))
    df = len(y) - 1
    c_val = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (q_stat - df) / c_val) if c_val > 0 else 0.0
    i2 = max(0.0, (q_stat - df) / q_stat * 100.0) if q_stat > 0 else 0.0
    w_re = 1.0 / (v + tau2)
    th_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(math.sqrt(1.0 / np.sum(w_re)))
    return {
        "k": len(y),
        "log_rr": round(th_re, 4),
        "se": round(se_re, 4),
        "rr": round(float(math.exp(th_re)), 2),
        "ci": [round(float(math.exp(th_re - 1.96 * se_re)), 2), round(float(math.exp(th_re + 1.96 * se_re)), 2)],
        "tau2": round(tau2, 4),
        "i2": round(i2, 1),
    }


def main() -> None:
    manifest = json.loads((BDIR / "manifest.json").read_text())
    rev_map = {r["review_id"]: r for r in manifest["reviews"]}
    t25 = json.loads((BDIR / "test25_locked_protocol_results.json").read_text())
    rk_t25 = json.loads(gzip.open(BDIR / "test25_locked_rankings.json.gz", "rt").read())["rankings"]
    rk_dev = json.loads(gzip.open(BDIR / "dev_locked_rankings.json.gz", "rt").read())["rankings"]

    # 1. Worked Meta-Analytic Illustrations (Item 9)
    meta_out: Dict[str, dict] = {}
    for rid, rk_blob in (("PMC13610895", rk_t25), ("PMC13739964", rk_dev)):
        r = rev_map[rid]
        ax = r["primary_subgroup_axis"]
        trials = [t for t in r["trials"] if t.get("in_pubmed_pool") and t.get("primary_outcome")]
        strata = sorted({str(t["subgroups"][ax]) for t in trials})
        full_pooled = dl_meta([t["primary_outcome"]["effect"] for t in trials], [t["primary_outcome"]["se"] for t in trials])
        full_strata = {}
        for s in strata:
            ts = [t for t in trials if str(t["subgroups"][ax]) == s]
            full_strata[s] = dl_meta([t["primary_outcome"]["effect"] for t in ts], [t["primary_outcome"]["se"] for t in ts])

        cutoffs = {}
        for kcut in (15, 25, 50):
            m_res = {}
            for m in ("stage1_alone", "declared_aperture_holder", "declared_turn_taking_plus_gen", "declared_xquad", "declared_aperture_published_llm_tagged"):
                if m not in rk_blob[rid]:
                    continue
                pooled_rrs, pooled_logrrs = [], []
                s_k = {s: [] for s in strata}
                s_miss = {s: 0 for s in strata}
                s_rr = {s: [] for s in strata}
                for ord_pmids in rk_blob[rid][m]:
                    top = set(ord_pmids[:kcut])
                    found = [t for t in trials if any(str(p) in top for p in t["in_pool_pmids"])]
                    dm = dl_meta([t["primary_outcome"]["effect"] for t in found], [t["primary_outcome"]["se"] for t in found])
                    if dm:
                        pooled_rrs.append(dm["rr"])
                        pooled_logrrs.append(dm["log_rr"])
                    for s in strata:
                        fs = [t for t in found if str(t["subgroups"][ax]) == s]
                        s_k[s].append(len(fs))
                        if not fs:
                            s_miss[s] += 1
                        else:
                            dms = dl_meta([t["primary_outcome"]["effect"] for t in fs], [t["primary_outcome"]["se"] for t in fs])
                            s_rr[s].append(dms["rr"])
                m_res[m] = {
                    "pooled_rr_mean": round(float(np.mean(pooled_rrs)), 2) if pooled_rrs else None,
                    "pooled_rr_geom": round(float(math.exp(np.mean(pooled_logrrs))), 2) if pooled_logrrs else None,
                    "strata": {
                        s: {
                            "k_mean": round(float(np.mean(s_k[s])), 1),
                            "zero_hit_seeds": s_miss[s],
                            "rr_mean_when_found": round(float(np.mean(s_rr[s])), 2) if s_rr[s] else None,
                        }
                        for s in strata
                    },
                }
            cutoffs[f"K={kcut}"] = m_res

        meta_out[rid] = {
            "title": r["title"],
            "eval_split": r["eval_split"],
            "axis": ax,
            "n_trials_with_outcome": len(trials),
            "n_trials_in_pool": r["pool_stats"]["trials_in_pool"],
            "full_pooled_dl": full_pooled,
            "full_strata_dl": full_strata,
            "cutoffs": cutoffs,
        }

    # 2. UK DRI Neurodegeneration / Dementia Case Studies (all 3 in Test-11 untouched)
    neuro_out: Dict[str, dict] = {}
    for rid in ("PMC13233350", "PMC13215817", "PMC13281054"):
        r = rev_map[rid]
        rv = t25["per_review"][rid]
        ax = r["primary_subgroup_axis"]
        neuro_out[rid] = {
            "title": r["title"],
            "eval_split": r["eval_split"],
            "pool_size": r["pool_stats"]["pool_size"],
            "trials_in_pool": r["pool_stats"]["trials_in_pool"],
            "axis": ax,
            "strata_counts": r["subgroup_axes"][ax]["in_pool_trial_counts"],
            "facet_match": rv["facet_match"],
            "headroom_70_pct": round(rv["rebal_headroom_70"] * 100.0, 1),
            "llama8b_pub_acc_pct": round(rv["llm_published_tag_exact_acc_on_rel"] * 100.0, 1),
            "methods": {
                m: {
                    "sub": round(rv["methods"][m]["avgK_sub_ge3"] * 100.0, 1),
                    "tr": round(rv["methods"][m]["avgK_trial_rec"] * 100.0, 1),
                    "eb": round(rv["methods"][m]["early_breadth"] * 100.0, 1),
                }
                for m in (
                    "stage1_alone",
                    "declared_aperture_holder",
                    "declared_turn_taking_plus_gen",
                    "declared_xquad",
                    "declared_aperture_id_shuffled",
                    "declared_aperture_published_llm_tagged",
                    "tfidf_alone",
                    "tfidf_lex_aperture_holder",
                    "active_tfidf_greedy",
                    "active_tfidf_aperture",
                    "active_greedy",
                    "active_ea_soft_holder",
                )
            },
        }

    out = {"item9_meta_analysis": meta_out, "ukdri_neurodegeneration_test11": neuro_out}
    out_path = REPO / "paper" / "item9_neuro_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
