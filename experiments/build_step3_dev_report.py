"""Build reproducible Step 3 Dev-6 Stage-1 ranker comparison & export PMID-only score maps.

Strictly restricted to `eval_split == "dev_6_probed"` (never loads or evaluates any of the
25 held-out Test reviews). Consolidates:
  - TF-IDF greedy baseline (`baseline_diagnostic_summary.json`)
  - Single-pass 550-char `flash_lite` (`dev_flash_lite_scores/`)
  - Local open-weights cross-encoders (`MedCPT-Cross-Encoder` PICOS & title-only, `BGE-reranker-v2-m3`),
    both standalone and as exact tie-breakers
  - Bare-API `gemini-3.5-flash-lite` (shuffled full-abstract, zero missing records: 1-pass across
    all 6 Dev reviews, paired 2-pass across 5 reviews, paired 3-pass across 3 small reviews)
  - Bare-API `gemini-3.5-flash` Pass 1 on `PMC13739964` (286/286 records; hit 20 RPD Free Tier cap)

Exports PMID-only multi-pass score maps (including individual passes so every table is
independently recomputable) and writes `benchmarks/ccby_v1/dev_step3_ranker_comparison.json`.
"""

from __future__ import annotations

import datetime
import gzip
import json
import pathlib
import sys
from typing import Dict, List

import numpy as np

from evidence_aperture.benchmark import load_benchmark_manifest, load_pool_pmids

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_llm_ranker import (  # noqa: E402
    FROZEN_MEM_PROMPT,
    FROZEN_SCREEN_PROMPT,
    evaluate_score_map,
    prompt_sha256,
    score_memorization_against_truth,
)
from run_neural_reranker import blend_tiebreak  # noqa: E402


def _tie_stats(score_map: Dict[str, float], pool_pmids: List[str]) -> dict:
    vals = sorted((float(score_map.get(p, 0.0)) for p in pool_pmids), reverse=True)
    max_v = vals[0] if vals else 0.0
    n_at_max = sum(1 for v in vals if abs(v - max_v) < 1e-9)
    n_unique_top100 = len({round(v, 4) for v in vals[:100]})
    return {
        "max_score": round(max_v, 4),
        "n_tied_at_max": n_at_max,
        "unique_scores_in_top100": n_unique_top100,
    }


def _avg_passes(passes: List[Dict[str, int]], pool_pmids: List[str]) -> Dict[str, float]:
    return {p: round(float(np.mean([ps[p] for ps in passes])), 4) for p in pool_pmids}


def _macro_block(evals: Dict[str, dict], rids: List[str]) -> dict:
    return {
        "n_reviews": len(rids),
        "review_ids": rids,
        "avgK_sub_ge3": round(float(np.mean([evals[r]["primary_mean_sub_ge3_K25_50_100"] for r in rids])), 4),
        "avgK_trial_rec": round(float(np.mean([evals[r]["primary_mean_trial_rec_K25_50_100"] for r in rids])), 4),
        "K25_sub_ge3": round(float(np.mean([evals[r]["budgets"]["K=25"]["sub_ge3"] for r in rids])), 4),
        "K50_sub_ge3": round(float(np.mean([evals[r]["budgets"]["K=50"]["sub_ge3"] for r in rids])), 4),
        "K100_sub_ge3": round(float(np.mean([evals[r]["budgets"]["K=100"]["sub_ge3"] for r in rids])), 4),
        "K25_worst_ge3": round(float(np.mean([evals[r]["budgets"]["K=25"]["worst_ge3_val"] for r in rids])), 4),
        "K50_worst_ge3": round(float(np.mean([evals[r]["budgets"]["K=50"]["worst_ge3_val"] for r in rids])), 4),
    }


def _compact_rev(ev: dict, tie_stats: dict | None = None) -> dict:
    out = {
        "avgK_sub_ge3": ev["primary_mean_sub_ge3_K25_50_100"],
        "avgK_trial_rec": ev["primary_mean_trial_rec_K25_50_100"],
        "top_group_ge90_all": ev.get("top_group_ge90_all"),
        "top_group_ge90_pos": ev.get("top_group_ge90_pos"),
        "K25": {
            "sub_ge3": ev["budgets"]["K=25"]["sub_ge3"],
            "trial_rec": ev["budgets"]["K=25"]["trial_rec"],
            "worst_ge3_group": ev["budgets"]["K=25"].get("worst_ge3_group"),
            "worst_ge3_val": ev["budgets"]["K=25"]["worst_ge3_val"],
            "sub_means": ev["budgets"]["K=25"].get("sub_means"),
        },
        "K50": {
            "sub_ge3": ev["budgets"]["K=50"]["sub_ge3"],
            "trial_rec": ev["budgets"]["K=50"]["trial_rec"],
            "worst_ge3_group": ev["budgets"]["K=50"].get("worst_ge3_group"),
            "worst_ge3_val": ev["budgets"]["K=50"]["worst_ge3_val"],
            "sub_means": ev["budgets"]["K=50"].get("sub_means"),
        },
        "K100": {
            "sub_ge3": ev["budgets"]["K=100"]["sub_ge3"],
            "trial_rec": ev["budgets"]["K=100"]["trial_rec"],
            "worst_ge3_group": ev["budgets"]["K=100"].get("worst_ge3_group"),
            "worst_ge3_val": ev["budgets"]["K=100"]["worst_ge3_val"],
            "sub_means": ev["budgets"]["K=100"].get("sub_means"),
        },
    }
    if tie_stats is not None:
        out["tie_stats"] = tie_stats
    return out


def main() -> None:
    bdir = pathlib.Path("benchmarks/ccby_v1")
    manifest = load_benchmark_manifest(bdir / "manifest.json")
    dev_reviews = [r for r in manifest["reviews"] if r.get("eval_split") == "dev_6_probed"]
    dev_ids = [r["review_id"] for r in dev_reviews]
    pools = {r["review_id"]: load_pool_pmids(bdir / r["pool_pmids_file"]) for r in dev_reviews}

    # 1. Export clean PMID-only multi-pass score maps from Step-3 gemini-3.5-flash-lite checkpoints
    ck_fl = pathlib.Path("data/step3_checkpoints/gemini35_flash_lite_3pass")
    mp_dir = bdir / "dev_gemini35_flash_lite_multipass_scores"
    mp_dir.mkdir(parents=True, exist_ok=True)

    g35_passes: Dict[str, List[Dict[str, int]]] = {}
    g35_mem: Dict[str, dict] = {}
    for rev in dev_reviews:
        rid = rev["review_id"]
        pool = pools[rid]
        passes: List[Dict[str, int]] = []
        for idx in range(3):
            pfile = ck_fl / f"{rid}_pass{idx}.json"
            if pfile.exists():
                ps = json.loads(pfile.read_text(encoding="utf-8"))
                if all(p in ps for p in pool):
                    passes.append({p: int(ps[p]) for p in pool})
        assert len(passes) >= 1, f"Missing pass0 for {rid}"
        g35_passes[rid] = passes
        mem_file = ck_fl / f"{rid}_mem.json"
        mem_raw = json.loads(mem_file.read_text(encoding="utf-8")) if mem_file.exists() else {}
        mem_truth = score_memorization_against_truth(mem_raw.get("recalled_trials", []), rev)
        g35_mem[rid] = {
            "familiar_with_review": bool(mem_raw.get("familiar_with_review", False)),
            **mem_truth,
        }
        avg_all = _avg_passes(passes, pool)
        with gzip.open(mp_dir / f"{rid}.scores.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(
                {
                    "review_id": rid,
                    "provider": "gemini",
                    "model": "gemini-3.5-flash-lite",
                    "run_date": datetime.date.today().isoformat(),
                    "n_passes_completed": len(passes),
                    "batch_size": 50,
                    "batch_order": "shuffled_per_pass",
                    "max_abstract_chars": 0,
                    "screen_prompt_sha256": prompt_sha256(FROZEN_SCREEN_PROMPT),
                    "mem_prompt_sha256": prompt_sha256(FROZEN_MEM_PROMPT),
                    "memorization_truth": g35_mem[rid],
                    "scores": avg_all,
                    "passes": passes,
                },
                fh,
            )

    # 2. Load all Dev-6 score maps
    def _load_gz(subdir: str, rid: str) -> Dict[str, float]:
        with gzip.open(bdir / subdir / f"{rid}.scores.json.gz", "rt", encoding="utf-8") as fh:
            return json.load(fh)["scores"]

    base_diag = json.loads((bdir / "baseline_diagnostic_summary.json").read_text(encoding="utf-8"))
    base_by_id = {r["review_id"]: r for r in base_diag["per_review"] if r["review_id"] in set(dev_ids)}

    eval_tables: Dict[str, Dict[str, dict]] = {
        "tfidf_greedy_max": {},
        "medcpt_ce_picos": {},
        "medcpt_ce_title": {},
        "bge_reranker_v2_m3": {},
        "flash_lite_1pass_550c": {},
        "flash_lite_550c_plus_medcpt_tb": {},
        "flash_lite_550c_plus_bge_tb": {},
        "g35_flash_lite_1pass_full": {},
        "g35_flash_lite_2pass_full": {},
        "g35_flash_lite_3pass_full": {},
        "g35_flash_lite_best_avail": {},
        "g35_flash_lite_best_plus_medcpt_tb": {},
        "g35_flash_1pass_full": {},
    }
    tie_tables: Dict[str, Dict[str, dict]] = {k: {} for k in eval_tables}

    for rev in dev_reviews:
        rid = rev["review_id"]
        pool = pools[rid]

        # TF-IDF greedy
        row = base_by_id[rid]
        g_avg = row["budgets"]["K_avg_25_50_100"]["methods"]["greedy_max"]
        eval_tables["tfidf_greedy_max"][rid] = {
            "primary_mean_sub_ge3_K25_50_100": g_avg["sub_ge3"],
            "primary_mean_trial_rec_K25_50_100": g_avg["trial_rec"],
            "budgets": {
                k: {
                    "sub_ge3": row["budgets"][k]["methods"]["greedy_max"]["sub_ge3"],
                    "trial_rec": row["budgets"][k]["methods"]["greedy_max"]["trial_rec"],
                    "worst_ge3_val": row["budgets"][k]["methods"]["greedy_max"]["worst_ge3_val"],
                    "worst_ge3_group": row["budgets"][k]["methods"]["greedy_max"].get("worst_ge3_group"),
                }
                for k in ("K=25", "K=50", "K=100")
            },
        }

        fl_old = _load_gz("dev_flash_lite_scores", rid)
        mc_picos = _load_gz("dev_medcpt_ce_scores", rid)
        mc_title = _load_gz("dev_medcpt_ce_title_scores", rid)
        bge = _load_gz("dev_bge_reranker_v2_m3_scores", rid)

        for key, sc, allow_miss in [
            ("medcpt_ce_picos", mc_picos, False),
            ("medcpt_ce_title", mc_title, False),
            ("bge_reranker_v2_m3", bge, False),
            ("flash_lite_1pass_550c", fl_old, True),
            ("flash_lite_550c_plus_medcpt_tb", blend_tiebreak(fl_old, mc_picos, pool, mode="exact_tie"), True),
            ("flash_lite_550c_plus_bge_tb", blend_tiebreak(fl_old, bge, pool, mode="exact_tie"), True),
        ]:
            eval_tables[key][rid] = evaluate_score_map(rev, pool, sc, allow_missing=allow_miss)
            tie_tables[key][rid] = _tie_stats(sc, pool)

        passes = g35_passes[rid]
        p1 = {p: float(passes[0][p]) for p in pool}
        eval_tables["g35_flash_lite_1pass_full"][rid] = evaluate_score_map(rev, pool, p1)
        tie_tables["g35_flash_lite_1pass_full"][rid] = _tie_stats(p1, pool)

        if len(passes) >= 2:
            p2 = _avg_passes(passes[:2], pool)
            eval_tables["g35_flash_lite_2pass_full"][rid] = evaluate_score_map(rev, pool, p2)
            tie_tables["g35_flash_lite_2pass_full"][rid] = _tie_stats(p2, pool)
        if len(passes) >= 3:
            p3 = _avg_passes(passes[:3], pool)
            eval_tables["g35_flash_lite_3pass_full"][rid] = evaluate_score_map(rev, pool, p3)
            tie_tables["g35_flash_lite_3pass_full"][rid] = _tie_stats(p3, pool)

        pbest = _avg_passes(passes, pool)
        eval_tables["g35_flash_lite_best_avail"][rid] = evaluate_score_map(rev, pool, pbest)
        tie_tables["g35_flash_lite_best_avail"][rid] = _tie_stats(pbest, pool)

        pbest_mc = blend_tiebreak(pbest, mc_picos, pool, mode="exact_tie")
        eval_tables["g35_flash_lite_best_plus_medcpt_tb"][rid] = evaluate_score_map(rev, pool, pbest_mc)
        tie_tables["g35_flash_lite_best_plus_medcpt_tb"][rid] = _tie_stats(pbest_mc, pool)

        f_path = bdir / "dev_gemini35_flash_full_scores" / f"{rid}.scores.json.gz"
        if f_path.exists():
            gf = _load_gz("dev_gemini35_flash_full_scores", rid)
            eval_tables["g35_flash_1pass_full"][rid] = evaluate_score_map(rev, pool, gf)
            tie_tables["g35_flash_1pass_full"][rid] = _tie_stats(gf, pool)

    paired5 = [r for r in dev_ids if r in eval_tables["g35_flash_lite_2pass_full"]]
    paired3 = [r for r in dev_ids if r in eval_tables["g35_flash_lite_3pass_full"]]

    report = {
        "description": (
            "Step 3 Dev-6 Stage-1 ranker & shuffled multi-pass scoring diagnostic on benchmarks/ccby_v1/ "
            "(strictly restricted to eval_split='dev_6_probed'; 0 of 25 Test reviews touched)."
        ),
        "run_date": datetime.date.today().isoformat(),
        "dev_reviews": dev_ids,
        "g35_flash_lite_passes_completed": {rid: len(g35_passes[rid]) for rid in dev_ids},
        "g35_flash_lite_memorization_dev6": g35_mem,
        "quota_notes": {
            "gemini_3_5_flash": "AI Studio Free Tier daily cap = 20 RPD (mapped to gemini-3.6-flash); completed full Pass 1 of PMC13739964 (286/286 records, 0 missing).",
            "gemini_3_5_flash_lite": "AI Studio Free Tier daily cap = 500 RPD; completed 3 passes on PMC13739964, PMC13567361, PMC13765097; 2 passes on PMC13853989, CD015443; 1 pass on CD015364 (+ 2,499/3,560 of Pass 2 checkpointed locally).",
        },
        "macro_dev6": {
            k: _macro_block(eval_tables[k], dev_ids)
            for k in [
                "tfidf_greedy_max",
                "medcpt_ce_title",
                "bge_reranker_v2_m3",
                "medcpt_ce_picos",
                "g35_flash_lite_1pass_full",
                "flash_lite_1pass_550c",
                "flash_lite_550c_plus_bge_tb",
                "g35_flash_lite_best_avail",
                "g35_flash_lite_best_plus_medcpt_tb",
                "flash_lite_550c_plus_medcpt_tb",
            ]
        },
        "paired_multipass_5reviews": {
            "review_ids": paired5,
            "g35_flash_lite_1pass_full": _macro_block(eval_tables["g35_flash_lite_1pass_full"], paired5),
            "g35_flash_lite_2pass_full": _macro_block(eval_tables["g35_flash_lite_2pass_full"], paired5),
            "flash_lite_1pass_550c": _macro_block(eval_tables["flash_lite_1pass_550c"], paired5),
            "flash_lite_550c_plus_medcpt_tb": _macro_block(eval_tables["flash_lite_550c_plus_medcpt_tb"], paired5),
        },
        "paired_multipass_3small_reviews": {
            "review_ids": paired3,
            "g35_flash_lite_1pass_full": _macro_block(eval_tables["g35_flash_lite_1pass_full"], paired3),
            "g35_flash_lite_2pass_full": _macro_block(eval_tables["g35_flash_lite_2pass_full"], paired3),
            "g35_flash_lite_3pass_full": _macro_block(eval_tables["g35_flash_lite_3pass_full"], paired3),
            "flash_lite_1pass_550c": _macro_block(eval_tables["flash_lite_1pass_550c"], paired3),
        },
        "per_review": {
            m: {
                rid: _compact_rev(eval_tables[m][rid], tie_tables[m].get(rid))
                for rid in dev_ids
                if rid in eval_tables[m]
            }
            for m in eval_tables
        },
    }

    out_path = bdir / "dev_step3_ranker_comparison.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== DEV-6 MACRO COMPARISON (ALL 6 DEV REVIEWS) ===")
    print(f"{'Method':<36} | {'AvgK Sub':>8} | {'AvgK Tri':>8} | {'K=25 Sub':>8} | {'K=50 Sub':>8} | {'K=100 Sub':>9} | {'K=25 Wst':>8}")
    print("-" * 102)
    for k, row in report["macro_dev6"].items():
        print(
            f"{k:<36} | {row['avgK_sub_ge3']:>7.1%} | {row['avgK_trial_rec']:>7.1%} | "
            f"{row['K25_sub_ge3']:>7.1%} | {row['K50_sub_ge3']:>7.1%} | {row['K100_sub_ge3']:>8.1%} | {row['K25_worst_ge3']:>7.1%}"
        )

    print("\n=== PAIRED 1-PASS -> 2-PASS (5 DEV REVIEWS WITH >=2 PASSES) ===")
    for k in ["g35_flash_lite_1pass_full", "g35_flash_lite_2pass_full", "flash_lite_1pass_550c", "flash_lite_550c_plus_medcpt_tb"]:
        row = report["paired_multipass_5reviews"][k]
        print(
            f"  {k:<34} | AvgK Sub={row['avgK_sub_ge3']:.1%} | K25={row['K25_sub_ge3']:.1%} | "
            f"K50={row['K50_sub_ge3']:.1%} | K100={row['K100_sub_ge3']:.1%} | K25_worst={row['K25_worst_ge3']:.1%}"
        )

    print("\n=== PAIRED 1-PASS -> 2-PASS -> 3-PASS (3 SMALL POST-CUTOFF DEV REVIEWS) ===")
    for k in ["g35_flash_lite_1pass_full", "g35_flash_lite_2pass_full", "g35_flash_lite_3pass_full", "flash_lite_1pass_550c"]:
        row = report["paired_multipass_3small_reviews"][k]
        print(
            f"  {k:<34} | AvgK Sub={row['avgK_sub_ge3']:.1%} | K25={row['K25_sub_ge3']:.1%} | "
            f"K50={row['K50_sub_ge3']:.1%} | K100={row['K100_sub_ge3']:.1%} | K25_worst={row['K25_worst_ge3']:.1%}"
        )

    print("\n=== TIE REDUCTION (n_tied_at_max / unique_scores_in_top100) ===")
    for rid in dev_ids:
        t1 = tie_tables["g35_flash_lite_1pass_full"][rid]
        tb = tie_tables["g35_flash_lite_best_avail"][rid]
        np_c = len(g35_passes[rid])
        print(
            f"  {rid:<22} ({np_c}p): 1pass max_ties={t1['n_tied_at_max']:>3d}, uniq100={t1['unique_scores_in_top100']:>2d} -> "
            f"{np_c}pass max_ties={tb['n_tied_at_max']:>3d}, uniq100={tb['unique_scores_in_top100']:>2d}"
        )

    print("\n=== FRONTIER MODEL CHECK ON PMC13739964 (N=286, post-cutoff, 0/29 memorized) ===")
    for k in [
        "tfidf_greedy_max",
        "medcpt_ce_picos",
        "bge_reranker_v2_m3",
        "g35_flash_lite_1pass_full",
        "g35_flash_lite_2pass_full",
        "g35_flash_lite_3pass_full",
        "flash_lite_1pass_550c",
        "g35_flash_1pass_full",
    ]:
        ev = eval_tables[k]["PMC13739964"]
        print(
            f"  {k:<30} | AvgK Sub={ev['primary_mean_sub_ge3_K25_50_100']:.1%} | "
            f"K25={ev['budgets']['K=25']['sub_ge3']:.1%} (worst={ev['budgets']['K=25']['worst_ge3_val']:.1%}) | "
            f"K50={ev['budgets']['K=50']['sub_ge3']:.1%} | K100={ev['budgets']['K=100']['sub_ge3']:.1%}"
        )

    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
