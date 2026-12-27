"""Step 3 Dev-only multi-pass LLM ranker driver & top-group reranker.

Strictly restricted to `eval_split == "dev_6_probed"` (never touches any of the 25 held-out
Test reviews). Evaluates:
  1. Single shuffled pass (`pass_1_only`) vs. 3-pass shuffled average (`avg_3_passes`)
     using full abstracts and strict zero-missing enforcement.
  2. Optional 2-stage cascade (`--rerank-from-dir`): takes the top `--top-k-rerank`
     candidates (or all records with score >= `--top-thresh`) from a base ranker and
     re-scores them in small batches (`batch_size=10`) with a stronger model.

Commits only PMID-only score maps (`.scores.json.gz`, zero abstract text) and summary JSON.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import json
import pathlib
import sys
import time
from typing import Dict, List

import numpy as np

from evidence_aperture.benchmark import load_benchmark_manifest, load_pool_pmids

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_llm_ranker import (  # noqa: E402
    FROZEN_MEM_PROMPT,
    FROZEN_SCREEN_PROMPT,
    RateLimiter,
    call_llm_json,
    evaluate_score_map,
    prompt_sha256,
    score_memorization_against_truth,
    score_pool_one_pass,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step-3 Dev-6 multi-pass LLM ranker or top-group reranker.")
    parser.add_argument("--benchmark-dir", type=pathlib.Path, default=pathlib.Path("benchmarks/ccby_v1"))
    parser.add_argument("--cache-file", type=pathlib.Path, default=pathlib.Path("data/ccby_v1_cache/pubmed_records.json"))
    parser.add_argument("--provider", choices=["openai", "gemini", "ollama"], default="gemini")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-slug", required=True)
    parser.add_argument("--n-passes", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--rpm", type=float, default=0.0, help="Requests-per-minute throttle (e.g. 13 for free-tier Gemini).")
    parser.add_argument("--smallest-first", action="store_true", help="Process smallest Dev pools first.")
    parser.add_argument("--thinking-budget", type=int, default=None)
    parser.add_argument("--max-abstract-chars", type=int, default=0)
    parser.add_argument("--skip-mem-probe", action="store_true")
    parser.add_argument("--rerank-from-dir", type=pathlib.Path, default=None, help="If set, rerank only top candidates from this base scores dir.")
    parser.add_argument("--top-k-rerank", type=int, default=250, help="Number of top candidates to rerank in 2-stage mode.")
    parser.add_argument("--review-ids", nargs="*", default=None)
    parser.add_argument("--output-json", type=pathlib.Path, required=True)
    args = parser.parse_args()

    manifest = load_benchmark_manifest(args.benchmark_dir / "manifest.json")
    cache = json.loads(args.cache_file.read_text(encoding="utf-8"))
    dev_reviews = [
        r
        for r in manifest["reviews"]
        if r.get("eval_split") == "dev_6_probed"
        and (not args.review_ids or r["review_id"] in args.review_ids)
    ]
    assert dev_reviews, "No dev_6_probed reviews matched."
    if args.smallest_first:
        dev_reviews.sort(key=lambda r: len(load_pool_pmids(args.benchmark_dir / r["pool_pmids_file"])))

    rate_limiter = RateLimiter(args.rpm) if args.rpm > 0 else None
    ckpt_dir = pathlib.Path("data/step3_checkpoints") / args.model_slug
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    scores_dir = args.benchmark_dir / f"dev_{args.model_slug}_scores"
    scores_dir.mkdir(parents=True, exist_ok=True)

    per_review: Dict[str, dict] = {}
    t0_all = time.time()

    def _write_summary() -> dict:
        def _macro(key: str, field: str) -> float:
            vals = [per_review[r][key][field] for r in per_review]
            return round(float(np.mean(vals)), 4) if vals else 0.0

        summary = {
            "provider": args.provider,
            "model": args.model,
            "model_slug": args.model_slug,
            "run_date": datetime.date.today().isoformat(),
            "n_passes": args.n_passes,
            "batch_size": args.batch_size,
            "rpm_cap": args.rpm,
            "thinking_budget": args.thinking_budget,
            "max_abstract_chars": args.max_abstract_chars,
            "screen_prompt_sha256": prompt_sha256(FROZEN_SCREEN_PROMPT),
            "rerank_from": str(args.rerank_from_dir) if args.rerank_from_dir else None,
            "total_elapsed_sec": round(time.time() - t0_all, 1),
            "n_reviews": len(per_review),
            "macro_pass1_only": {
                "primary_mean_sub_ge3_K25_50_100": _macro("pass1_only", "primary_mean_sub_ge3_K25_50_100"),
                "primary_mean_trial_rec_K25_50_100": _macro("pass1_only", "primary_mean_trial_rec_K25_50_100"),
            },
            "macro_avg_n_passes": {
                "primary_mean_sub_ge3_K25_50_100": _macro("avg_n_passes", "primary_mean_sub_ge3_K25_50_100"),
                "primary_mean_trial_rec_K25_50_100": _macro("avg_n_passes", "primary_mean_trial_rec_K25_50_100"),
            },
            "per_review": per_review,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    for rev in dev_reviews:
        rid = rev["review_id"]
        pool_pmids = load_pool_pmids(args.benchmark_dir / rev["pool_pmids_file"])
        t0 = time.time()
        print(f"\n=== [{args.model_slug}] {rid} (N={len(pool_pmids)}) ===", flush=True)

        mem_truth = None
        if not args.skip_mem_probe and args.rerank_from_dir is None:
            mem_ckpt = ckpt_dir / f"{rid}_mem.json"
            if mem_ckpt.exists():
                mem_raw = json.loads(mem_ckpt.read_text(encoding="utf-8"))
            else:
                mem_raw = call_llm_json(
                    FROZEN_MEM_PROMPT.format(**rev),
                    provider=args.provider,
                    model=args.model,
                    thinking_budget=args.thinking_budget,
                    rate_limiter=rate_limiter,
                )
                mem_ckpt.write_text(json.dumps(mem_raw, indent=2), encoding="utf-8")
            mem_truth = score_memorization_against_truth(mem_raw.get("recalled_trials", []), rev)
            print(
                f"  Mem probe: familiar={mem_raw.get('familiar_with_review')} | "
                f"matched={mem_truth['n_matched_truth']}/{mem_truth['n_total_truth_trials']}",
                flush=True,
            )

        if args.rerank_from_dir is not None:
            # 2-stage cascade: load base scores, select top-K (plus any ties at the boundary)
            with gzip.open(args.rerank_from_dir / f"{rid}.scores.json.gz", "rt", encoding="utf-8") as fh:
                base_scores = json.load(fh)["scores"]
            ordered = sorted(pool_pmids, key=lambda p: (-float(base_scores.get(p, 0.0)), p))
            k_cut = min(len(ordered), args.top_k_rerank)
            cutoff_val = float(base_scores.get(ordered[k_cut - 1], 0.0))
            cand_pmids = [p for p in ordered if float(base_scores.get(p, 0.0)) >= cutoff_val]
            # Cap extreme ties at 400 so costs stay bounded
            if len(cand_pmids) > 400:
                cand_pmids = ordered[:400]
            print(f"  2-stage rerank: scoring top {len(cand_pmids)}/{len(pool_pmids)} candidates (cutoff={cutoff_val})", flush=True)
            target_pmids = cand_pmids
        else:
            base_scores = None
            target_pmids = pool_pmids

        all_passes: List[Dict[str, int]] = []
        for p_idx in range(args.n_passes):
            ckpt = ckpt_dir / f"{rid}_pass{p_idx}.json"
            if ckpt.exists():
                ps = json.loads(ckpt.read_text(encoding="utf-8"))
                if all(p in ps for p in target_pmids):
                    print(f"  Loaded cached pass {p_idx + 1}/{args.n_passes} ({len(ps)} records)", flush=True)
                    all_passes.append(ps)
                    continue
            print(
                f"  Running pass {p_idx + 1}/{args.n_passes} (N={len(target_pmids)}, batch={args.batch_size}, workers={args.workers})...",
                flush=True,
            )
            partial_ckpt = ckpt_dir / f"{rid}_pass{p_idx}_partial.jsonl"
            ps = score_pool_one_pass(
                rev,
                target_pmids,
                cache,
                provider=args.provider,
                model=args.model,
                base_url="",
                batch_size=args.batch_size,
                max_abstract_chars=args.max_abstract_chars,
                shuffle_seed=2000 + p_idx,
                workers=args.workers,
                thinking_budget=args.thinking_budget,
                rate_limiter=rate_limiter,
                partial_ckpt=partial_ckpt,
            )
            ckpt.write_text(json.dumps(ps), encoding="utf-8")
            all_passes.append(ps)

        if base_scores is not None:
            # Combine: reranked candidates sit strictly above non-reranked records
            cand_set = set(target_pmids)
            avg_scores = {}
            for p in pool_pmids:
                if p in cand_set:
                    rr = float(np.mean([ps[p] for ps in all_passes]))
                    # Blend tie-breaker softly with base score (0.01) so strict rerank score dominates
                    avg_scores[p] = round(1000.0 + rr + 0.001 * float(base_scores.get(p, 0.0)), 4)
                else:
                    avg_scores[p] = round(float(base_scores.get(p, 0.0)), 4)
            pass1_scores = {}
            for p in pool_pmids:
                if p in cand_set:
                    pass1_scores[p] = round(1000.0 + float(all_passes[0][p]) + 0.001 * float(base_scores.get(p, 0.0)), 4)
                else:
                    pass1_scores[p] = round(float(base_scores.get(p, 0.0)), 4)
        else:
            avg_scores = {p: round(float(np.mean([ps[p] for ps in all_passes])), 3) for p in pool_pmids}
            pass1_scores = {p: float(all_passes[0][p]) for p in pool_pmids}

        # Save PMID-only score map (zero abstract text)
        with gzip.open(scores_dir / f"{rid}.scores.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(
                {
                    "review_id": rid,
                    "provider": args.provider,
                    "model": args.model,
                    "run_date": datetime.date.today().isoformat(),
                    "n_passes": args.n_passes,
                    "batch_size": args.batch_size,
                    "thinking_budget": args.thinking_budget,
                    "max_abstract_chars": args.max_abstract_chars,
                    "screen_prompt_sha256": prompt_sha256(FROZEN_SCREEN_PROMPT),
                    "rerank_from": str(args.rerank_from_dir) if args.rerank_from_dir else None,
                    "n_reranked": len(target_pmids),
                    "scores": avg_scores,
                },
                fh,
            )

        ev_avg = evaluate_score_map(rev, pool_pmids, avg_scores)
        ev_p1 = evaluate_score_map(rev, pool_pmids, pass1_scores)
        elapsed = round(time.time() - t0, 1)
        per_review[rid] = {
            "review_id": rid,
            "temporal_split": rev["temporal_split"],
            "elapsed_sec": elapsed,
            "n_scored_by_model": len(target_pmids),
            "memorization_truth": mem_truth,
            "pass1_only": ev_p1,
            "avg_n_passes": ev_avg,
        }
        print(
            f"  DONE {rid} ({elapsed}s) | pass1 avgK_sub={ev_p1['primary_mean_sub_ge3_K25_50_100']:.1%} -> "
            f"{args.n_passes}pass avgK_sub={ev_avg['primary_mean_sub_ge3_K25_50_100']:.1%} "
            f"(K25={ev_avg['budgets']['K=25']['sub_ge3']:.1%}, K50={ev_avg['budgets']['K=50']['sub_ge3']:.1%}, K100={ev_avg['budgets']['K=100']['sub_ge3']:.1%})",
            flush=True,
        )
        _write_summary()

    summary = _write_summary()
    print(f"\nSaved Dev-6 LLM summary -> {args.output_json}")
    print("MACRO PASS-1 ONLY:", summary["macro_pass1_only"])
    print(f"MACRO {args.n_passes}-PASS AVG:", summary["macro_avg_n_passes"])


if __name__ == "__main__":
    main()
