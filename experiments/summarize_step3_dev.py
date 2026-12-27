"""Step 3 Dev-6 head-to-head Stage-1 ranker comparison generator.

Strictly restricted to `eval_split == "dev_6_probed"` (never loads or evaluates any of the
25 held-out Test reviews). Reads PMID-only score maps and summary JSONs under
`benchmarks/ccby_v1/` and prints a clean comparison across:
  - TF-IDF baselines (`greedy_max`, `protocol_tfidf`)
  - Single-pass `flash_lite` (2026-12-25 probe, PMID order, 550-char abstracts)
  - Local neural cross-encoders (`MedCPT-Cross-Encoder`, `BGE-reranker-v2-m3`), both
    standalone and as tie-breakers on top of single-pass `flash_lite`
  - Shuffled multi-pass full-abstract `gemini-3.5-flash-lite` (`pass1_only` vs `3-pass avg`)
  - Stronger frontier model `gemini-3.5-flash` (2-stage top-group rerank & full-pool)
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import sys
from typing import Dict, List

import numpy as np

from evidence_aperture.benchmark import load_benchmark_manifest, load_pool_pmids

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_llm_ranker import evaluate_score_map  # noqa: E402


def _tie_stats(score_map: Dict[str, float], pool_pmids: List[str]) -> dict:
    vals = [float(score_map.get(p, 0.0)) for p in pool_pmids]
    max_v = max(vals) if vals else 0.0
    n_at_max = sum(1 for v in vals if abs(v - max_v) < 1e-9)
    n_unique_top100 = len({round(v, 4) for v in sorted(vals, reverse=True)[:100]})
    return {
        "max_score": round(max_v, 4),
        "n_tied_at_max": n_at_max,
        "unique_scores_in_top100": n_unique_top100,
    }


def _load_score_dir(bdir: pathlib.Path, dirname: str, dev_reviews: List[dict]) -> Dict[str, dict]:
    sdir = bdir / dirname
    if not sdir.exists():
        return {}
    out: Dict[str, dict] = {}
    for rev in dev_reviews:
        rid = rev["review_id"]
        path = sdir / f"{rid}.scores.json.gz"
        if not path.exists():
            continue
        pool_pmids = load_pool_pmids(bdir / rev["pool_pmids_file"])
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
        scores = data["scores"]
        allow_missing = dirname == "dev_flash_lite_scores"
        ev = evaluate_score_map(rev, pool_pmids, scores, allow_missing=allow_missing)
        ev["tie_stats"] = _tie_stats(scores, pool_pmids)
        out[rid] = ev
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Step 3 Dev-6 Stage-1 ranker comparisons.")
    parser.add_argument("--benchmark-dir", type=pathlib.Path, default=pathlib.Path("benchmarks/ccby_v1"))
    parser.add_argument("--output-json", type=pathlib.Path, default=None)
    args = parser.parse_args()

    bdir = args.benchmark_dir
    manifest = load_benchmark_manifest(bdir / "manifest.json")
    dev_reviews = [r for r in manifest["reviews"] if r.get("eval_split") == "dev_6_probed"]
    dev_ids = [r["review_id"] for r in dev_reviews]

    # Load TF-IDF greedy_max baseline on Dev-6
    base_diag = json.loads((bdir / "baseline_diagnostic_summary.json").read_text(encoding="utf-8"))
    base_by_id = {r["review_id"]: r for r in base_diag["per_review"] if r["review_id"] in set(dev_ids)}

    methods: Dict[str, Dict[str, dict]] = {}
    # TF-IDF greedy_max (10-seed average, note: seeded with 1 relevant paper excluded from score)
    tfidf_rows: Dict[str, dict] = {}
    for rid in dev_ids:
        row = base_by_id[rid]
        g_avg = row["budgets"]["K_avg_25_50_100"]["methods"]["greedy_max"]
        tfidf_rows[rid] = {
            "primary_mean_sub_ge3_K25_50_100": g_avg["sub_ge3"],
            "primary_mean_trial_rec_K25_50_100": g_avg["trial_rec"],
            "budgets": {
                k: {
                    "sub_ge3": row["budgets"][k]["methods"]["greedy_max"]["sub_ge3"],
                    "trial_rec": row["budgets"][k]["methods"]["greedy_max"]["trial_rec"],
                    "worst_ge3_val": row["budgets"][k]["methods"]["greedy_max"]["worst_ge3_val"],
                    "worst_ge3_group": row["budgets"][k]["methods"]["greedy_max"].get("worst_ge3_group"),
                }
                for k in ("K=25", "K=50", "K=100", "5%", "10%")
                if k in row["budgets"]
            },
        }
    methods["tfidf_greedy_max"] = tfidf_rows

    score_dirs = [
        ("flash_lite_1pass_550c", "dev_flash_lite_scores"),
        ("medcpt_ce_picos", "dev_medcpt_ce_scores"),
        ("medcpt_ce_title", "dev_medcpt_ce_title_scores"),
        ("bge_v2_m3_standalone", "dev_bge_reranker_v2_m3_scores"),
        ("gemini35_flash_lite_multipass", "dev_gemini35_flash_lite_multipass_scores"),
        ("gemini35_flash_full", "dev_gemini35_flash_full_scores"),
    ]
    for label, dname in score_dirs:
        loaded = _load_score_dir(bdir, dname, dev_reviews)
        if loaded:
            methods[label] = loaded

    # Also pull pass1_only and neural tiebreak summaries when present
    extra_summaries = [
        ("medcpt_ce_exact_tb", "dev_medcpt_ce_summary.json", "flash_lite_exact_tiebreak"),
        ("medcpt_ce_top90_rr", "dev_medcpt_ce_summary.json", "flash_lite_top90_rerank"),
        ("bge_v2_m3_exact_tb", "dev_bge_reranker_v2_m3_summary.json", "flash_lite_exact_tiebreak"),
        ("bge_v2_m3_top90_rr", "dev_bge_reranker_v2_m3_summary.json", "flash_lite_top90_rerank"),
    ]
    for label, fname, field in extra_summaries:
        fpath = bdir / fname
        if not fpath.exists():
            continue
        blob = json.loads(fpath.read_text(encoding="utf-8"))
        pr = blob.get("per_review", {})
        sub = {rid: pr[rid][field] for rid in dev_ids if rid in pr and field in pr[rid]}
        if sub:
            methods[label] = sub

    print("=== STEP 3 DEV-6 STAGE-1 RANKER SUMMARY (NEVER TOUCHES TEST-25) ===\n")
    hdr = f"{'Method':<32} | {'N':>2} | {'AvgK Sub':>8} | {'AvgK Tri':>8} | {'K=25 Sub':>8} | {'K=50 Sub':>8} | {'K=100 Sub':>9} | {'K=25 Worst':>10}"
    print(hdr)
    print("-" * len(hdr))
    summary_rows: Dict[str, dict] = {}
    for mname, mdict in methods.items():
        rids = [r for r in dev_ids if r in mdict]
        avg_sub = float(np.mean([mdict[r]["primary_mean_sub_ge3_K25_50_100"] for r in rids]))
        avg_tri = float(np.mean([mdict[r]["primary_mean_trial_rec_K25_50_100"] for r in rids]))
        k25_sub = float(np.mean([mdict[r]["budgets"]["K=25"]["sub_ge3"] for r in rids]))
        k50_sub = float(np.mean([mdict[r]["budgets"]["K=50"]["sub_ge3"] for r in rids]))
        k100_sub = float(np.mean([mdict[r]["budgets"]["K=100"]["sub_ge3"] for r in rids]))
        k25_worst = float(np.mean([mdict[r]["budgets"]["K=25"]["worst_ge3_val"] for r in rids]))
        print(
            f"{mname:<32} | {len(rids):>2} | {avg_sub:>7.1%} | {avg_tri:>7.1%} | "
            f"{k25_sub:>7.1%} | {k50_sub:>7.1%} | {k100_sub:>8.1%} | {k25_worst:>9.1%}"
        )
        summary_rows[mname] = {
            "n_reviews": len(rids),
            "review_ids": rids,
            "macro_primary_mean_sub_ge3_K25_50_100": round(avg_sub, 4),
            "macro_primary_mean_trial_rec_K25_50_100": round(avg_tri, 4),
            "macro_K25_sub_ge3": round(k25_sub, 4),
            "macro_K50_sub_ge3": round(k50_sub, 4),
            "macro_K100_sub_ge3": round(k100_sub, 4),
            "macro_K25_worst_ge3": round(k25_worst, 4),
            "per_review": {
                r: {
                    "avgK_sub": mdict[r]["primary_mean_sub_ge3_K25_50_100"],
                    "avgK_trial": mdict[r]["primary_mean_trial_rec_K25_50_100"],
                    "K25_sub": mdict[r]["budgets"]["K=25"]["sub_ge3"],
                    "K50_sub": mdict[r]["budgets"]["K=50"]["sub_ge3"],
                    "K100_sub": mdict[r]["budgets"]["K=100"]["sub_ge3"],
                    "K25_worst": mdict[r]["budgets"]["K=25"]["worst_ge3_val"],
                    "K25_worst_group": mdict[r]["budgets"]["K=25"].get("worst_ge3_group"),
                    "K50_worst": mdict[r]["budgets"]["K=50"]["worst_ge3_val"],
                    "K50_worst_group": mdict[r]["budgets"]["K=50"].get("worst_ge3_group"),
                    "tie_stats": mdict[r].get("tie_stats"),
                    "top_group_ge90_all": mdict[r].get("top_group_ge90_all"),
                    "top_group_ge90_pos": mdict[r].get("top_group_ge90_pos"),
                }
                for r in rids
            },
        }

    print("\n--- Per-Review AvgK Sub (>=3 trials) ---")
    for rid in dev_ids:
        parts = [f"{rid:<22}:"]
        for mname, mdict in methods.items():
            if rid in mdict:
                parts.append(f"{mname}={mdict[rid]['primary_mean_sub_ge3_K25_50_100']:.1%}")
        print("  " + " | ".join(parts))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary_rows, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote unified Step-3 summary -> {args.output_json}")


if __name__ == "__main__":
    main()
