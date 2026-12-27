"""Recompute `benchmarks/ccby_v1/llm_diagnostic_summary.json` directly from committed PMID-only score maps.

Ensures 100% provenance parity between committed per-record scores (zero abstract text),
`experiments/run_llm_ranker.evaluate_score_map`, and `benchmarks/ccby_v1/llm_diagnostic_summary.json`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from evidence_aperture.benchmark import load_benchmark_manifest, load_pool_pmids
from run_llm_ranker import (
    FROZEN_MEM_PROMPT,
    FROZEN_SCREEN_PROMPT,
    evaluate_score_map,
    prompt_sha256,
    score_memorization_against_truth,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-score committed Dev PMID score maps against repaired manifest.")
    parser.add_argument("--benchmark-dir", type=pathlib.Path, default=pathlib.Path("benchmarks/ccby_v1"))
    parser.add_argument(
        "--scores-dir",
        type=pathlib.Path,
        default=pathlib.Path("benchmarks/ccby_v1/dev_flash_lite_scores"),
    )
    parser.add_argument(
        "--mem-audit-file",
        type=pathlib.Path,
        default=pathlib.Path("benchmarks/ccby_v1/dev_flash_lite_scores/memorization_20_reviews_raw.json"),
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("benchmarks/ccby_v1/llm_diagnostic_summary.json"),
    )
    args = parser.parse_args()

    manifest = load_benchmark_manifest(args.benchmark_dir / "manifest.json")
    rev_by_id = {r["review_id"]: r for r in manifest["reviews"]}

    # Score memorization probe against ground-truth included trials
    mem_raw = json.loads(args.mem_audit_file.read_text(encoding="utf-8"))
    mem_scored = {}
    for model_name, per_rev in mem_raw.items():
        mem_scored[model_name] = {}
        for rid, entry in per_rev.items():
            rev = rev_by_id[rid]
            truth_eval = score_memorization_against_truth(entry.get("recalled_trials", []), rev)
            mem_scored[model_name][rid] = {
                "temporal_split": rev["temporal_split"],
                "eval_split": rev.get("eval_split", ""),
                "pub_date": rev["pub_date"],
                "self_reported_familiar": bool(entry.get("familiar_with_review", False)),
                "recalled_trials": entry.get("recalled_trials", []),
                "truth_match": truth_eval,
                "confidence_note": entry.get("confidence_note", ""),
            }

    # Re-evaluate every committed Dev PMID-only score map via run_llm_ranker.evaluate_score_map
    dev_results = {}
    total_pool = 0
    total_scored = 0
    total_missing = 0
    for score_file in sorted(args.scores_dir.glob("*.scores.json.gz")):
        with gzip.open(score_file, "rt", encoding="utf-8") as fh:
            blob = json.load(fh)
        rid = blob["review_id"]
        rev = rev_by_id[rid]
        pool_pmids = load_pool_pmids(args.benchmark_dir / rev["pool_pmids_file"])
        raw_scores = {str(k): float(v) for k, v in blob["scores"].items() if v is not None}
        res = evaluate_score_map(
            rev,
            pool_pmids,
            raw_scores,
            rates=(0.02, 0.05, 0.10),
            fixed_ks=(25, 50, 100),
            n_tie_breaks=20,
            allow_missing=True,
        )
        res["temporal_split"] = rev["temporal_split"]
        res["eval_split"] = rev.get("eval_split", "")
        res["score_file"] = str(score_file.relative_to(args.benchmark_dir))
        res["provenance"] = blob.get("provenance", {})
        dev_results[rid] = res
        total_pool += res["pool_size"]
        total_scored += res["records_scored"]
        total_missing += res["records_missing"]
        b5 = res["budgets"]["5%"]
        b25 = res["budgets"]["K=25"]
        b50 = res["budgets"]["K=50"]
        b100 = res["budgets"]["K=100"]
        print(
            f"{rid:22s} | N={res['pool_size']:4d} (scored={res['records_scored']:4d}, miss={res['records_missing']:2d}) "
            f"| M90={res['top_group_ge90_all']:3d} ({res['top_group_ge90_pos']:3d}/{res['in_pool_distinct_papers']:3d} pos) "
            f"| avgK(sub_ge3)={res['primary_mean_sub_ge3_K25_50_100']:5.1%} "
            f"| 5%={b5['sub_ge3']:5.1%} | K25={b25['sub_ge3']:5.1%} ({b25['worst_ge3_group']}:{b25['worst_ge3_val']:.0%}) "
            f"| K50={b50['sub_ge3']:5.1%} | K100={b100['sub_ge3']:5.1%}"
        )

    out_payload = {
        "description": (
            f"Dev-split (6-review) single-pass flash_lite probe rescored against repaired ccby_v1.1 manifest "
            f"({total_scored}/{total_pool} pool records scored; {total_missing} unscored records transparently "
            f"logged from pre-repair single-pass probe) + 20-review title-only memorization probe scored against "
            f"actual included trials. Zero abstract text."
        ),
        "provenance_note": (
            "These 6 Dev score maps were collected on 2026-12-25 via a single-pass agent workflow session "
            "(flash_lite, 30 records/batch in PMID order, 550-char abstracts, integer 0-100 rubric) and saved "
            "as PMID-only score maps under dev_flash_lite_scores/. Future Dev/Test runs use standalone "
            "experiments/run_llm_ranker.py with shuffled multi-pass averaging and zero-missing enforcement."
        ),
        "screening_model": "flash_lite (agent-workflow single-pass probe, 2026-12-25)",
        "memorization_models": sorted(mem_scored.keys()),
        "current_script_screen_prompt_sha256": prompt_sha256(FROZEN_SCREEN_PROMPT),
        "current_script_mem_prompt_sha256": prompt_sha256(FROZEN_MEM_PROMPT),
        "n_tie_breaks": 20,
        "totals_dev_6": {
            "n_reviews": len(dev_results),
            "pool_records_total": total_pool,
            "records_scored": total_scored,
            "records_missing": total_missing,
        },
        "memorization_20_reviews": mem_scored,
        "dev_6_single_pass_flash_lite": dev_results,
    }
    args.output.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.output} ({total_scored}/{total_pool} scored, {total_missing} missing)")


if __name__ == "__main__":
    main()
