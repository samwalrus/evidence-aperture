"""Reproducible local neural cross-encoder Stage-1 ranker on CC-BY v1 Dev split.

Evaluates open-weights neural cross-encoders (e.g., `ncbi/MedCPT-Cross-Encoder`,
`BAAI/bge-reranker-v2-m3`) strictly on `dev_6_probed` by default (preventing any
accidental peeking on the 25 held-out Test reviews).

Outputs:
1. Full-pool zero-shot neural ranking evaluated via `evaluate_score_map`.
2. Within-top-group tie-breaking of existing single-pass `flash_lite` scores (using the
   neural cross-encoder purely to break ties inside identical integer scores or within
   `score >= 90` / `score >= 85`).
3. PMID-only score maps (`.scores.json.gz`, zero abstract text) for full reproducibility.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import json
import os
import pathlib
import sys
import time
from typing import Dict, List

import numpy as np

os.environ.setdefault(
    "HF_HOME", str(pathlib.Path(__file__).resolve().parents[1] / "data" / "hf_cache")
)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from evidence_aperture.benchmark import load_benchmark_manifest, load_pool_pmids

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_llm_ranker import evaluate_score_map  # noqa: E402


def build_protocol_query(rev: dict, mode: str = "picos") -> str:
    """Build deterministic protocol query string for cross-encoder scoring."""
    proto = rev["protocol"]
    if mode == "title_only":
        return rev["title"].strip()
    return (
        f"{rev['title']}. "
        f"Population: {proto.get('population', '')}. "
        f"Intervention: {proto.get('intervention', '')}. "
        f"Comparator: {proto.get('comparator', '')}. "
        f"Outcome: {proto.get('outcome', '')}. "
        f"Study design: {proto.get('study_design', '')}."
    )


def load_cross_encoder(model_name: str, device: str = "auto", use_fp16: bool = False):
    """Load tokenizer and cross-encoder model once onto the selected device."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if device == "auto":
        if torch.backends.mps.is_available():
            dev = torch.device("mps")
        elif torch.cuda.is_available():
            dev = torch.device("cuda")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if (use_fp16 and dev.type in {"mps", "cuda"}) else None
    model = AutoModelForSequenceClassification.from_pretrained(model_name, torch_dtype=dtype)
    model.to(dev)
    model.eval()
    return tokenizer, model, dev


def score_pool_cross_encoder(
    model_name: str,
    query: str,
    pool_pmids: List[str],
    cache: Dict[str, dict],
    *,
    batch_size: int = 32,
    max_length: int = 512,
    device: str = "auto",
    loaded_bundle=None,
) -> Dict[str, float]:
    """Score every PMID in `pool_pmids` using a HuggingFace sequence-classification cross-encoder."""
    import torch

    if loaded_bundle is None:
        tokenizer, model, dev = load_cross_encoder(model_name, device=device)
    else:
        tokenizer, model, dev = loaded_bundle

    docs: List[str] = []
    for p in pool_pmids:
        rec = cache.get(str(p), {})
        t = (rec.get("title") or "").replace("\n", " ").strip()
        a = (rec.get("abstract") or "").replace("\n", " ").strip()
        docs.append(f"{t}. {a}".strip() if a else t)

    scores: List[float] = []
    with torch.no_grad():
        for i in range(0, len(docs), batch_size):
            batch_docs = docs[i : i + batch_size]
            enc = tokenizer(
                [query] * len(batch_docs),
                batch_docs,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(dev) for k, v in enc.items()}
            logits = model(**enc).logits
            if logits.ndim == 2 and logits.shape[-1] == 1:
                vals = logits.squeeze(-1).detach().float().cpu().tolist()
            elif logits.ndim == 2 and logits.shape[-1] >= 2:
                vals = logits[:, -1].detach().float().cpu().tolist()
            else:
                vals = logits.detach().float().cpu().tolist()
            if isinstance(vals, float):
                vals = [vals]
            scores.extend(float(v) for v in vals)
            if (i // batch_size + 1) % 25 == 0 or i + batch_size >= len(docs):
                print(f"    scored {min(i + batch_size, len(docs))}/{len(docs)} on {dev}", flush=True)

    return {str(p): round(s, 6) for p, s in zip(pool_pmids, scores)}


def blend_tiebreak(
    base_scores: Dict[str, float],
    rerank_scores: Dict[str, float],
    pool_pmids: List[str],
    *,
    mode: str = "exact_tie",
    top_threshold: float = 90.0,
) -> Dict[str, float]:
    """Use `rerank_scores` to break ties in `base_scores` without altering strictly ordered pairs.

    - `exact_tie`: preserves every strict inequality in `base_scores`, breaking exact ties via
      min-max normalized `rerank_scores` scaled to [0, 0.5).
    - `top_group`: reranks strictly inside `base_scores >= top_threshold` using `rerank_scores`,
      while keeping everything below `top_threshold` strictly below the top group.
    """
    r_vals = np.array([float(rerank_scores[p]) for p in pool_pmids], dtype=float)
    r_min, r_max = float(r_vals.min()), float(r_vals.max())
    span = (r_max - r_min) if r_max > r_min else 1.0
    r_norm = {p: (float(rerank_scores[p]) - r_min) / span for p in pool_pmids}

    out: Dict[str, float] = {}
    if mode == "exact_tie":
        for p in pool_pmids:
            out[p] = round(float(base_scores.get(p, 0.0)) + 0.45 * r_norm[p], 6)
    elif mode == "top_group":
        for p in pool_pmids:
            b = float(base_scores.get(p, 0.0))
            if b >= top_threshold:
                out[p] = round(1000.0 + 100.0 * r_norm[p], 6)
            else:
                out[p] = round(b + 0.45 * r_norm[p], 6)
    else:
        raise ValueError(f"Unknown tiebreak mode: {mode}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local neural cross-encoder Stage-1 check on Dev split.")
    parser.add_argument("--benchmark-dir", type=pathlib.Path, default=pathlib.Path("benchmarks/ccby_v1"))
    parser.add_argument("--cache-file", type=pathlib.Path, default=pathlib.Path("data/ccby_v1_cache/pubmed_records.json"))
    parser.add_argument("--model", required=True, help="HuggingFace model ID (e.g. ncbi/MedCPT-Cross-Encoder or BAAI/bge-reranker-v2-m3).")
    parser.add_argument("--model-slug", required=True, help="Short filesystem-safe name (e.g. medcpt_ce or bge_reranker_v2_m3).")
    parser.add_argument("--query-mode", choices=["picos", "title_only"], default="picos")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fp16", action="store_true", help="Use float16 weights on MPS/CUDA.")
    parser.add_argument("--resume", action="store_true", help="Reuse existing .scores.json.gz files if present.")
    parser.add_argument("--smallest-first", action="store_true")
    parser.add_argument("--review-ids", nargs="*", default=None)
    parser.add_argument("--allow-test-split", action="store_true")
    parser.add_argument("--scores-dir", type=pathlib.Path, default=None)
    parser.add_argument("--output-json", type=pathlib.Path, required=True)
    args = parser.parse_args()

    manifest = load_benchmark_manifest(args.benchmark_dir / "manifest.json")
    cache = json.loads(args.cache_file.read_text(encoding="utf-8"))
    scores_dir = args.scores_dir or (args.benchmark_dir / f"dev_{args.model_slug}_scores")
    scores_dir.mkdir(parents=True, exist_ok=True)
    flash_dir = args.benchmark_dir / "dev_flash_lite_scores"

    reviews = [
        r
        for r in manifest["reviews"]
        if (args.allow_test_split or r.get("eval_split") == "dev_6_probed")
        and (not args.review_ids or r["review_id"] in args.review_ids)
    ]
    if not reviews:
        sys.exit("No matching reviews selected.")
    if args.smallest_first:
        reviews.sort(key=lambda r: len(load_pool_pmids(args.benchmark_dir / r["pool_pmids_file"])))

    loaded_bundle = None
    per_review: Dict[str, dict] = {}
    t0_all = time.time()

    def _write_summary() -> dict:
        def _macro(key: str, field: str) -> float:
            vals = [per_review[r][key][field] for r in per_review if key in per_review[r]]
            return round(float(np.mean(vals)), 4) if vals else 0.0

        summary = {
            "model": args.model,
            "model_slug": args.model_slug,
            "query_mode": args.query_mode,
            "max_length": args.max_length,
            "run_date": datetime.date.today().isoformat(),
            "total_elapsed_sec": round(time.time() - t0_all, 1),
            "n_reviews": len(per_review),
            "macro_standalone": {
                "primary_mean_sub_ge3_K25_50_100": _macro("standalone", "primary_mean_sub_ge3_K25_50_100"),
                "primary_mean_trial_rec_K25_50_100": _macro("standalone", "primary_mean_trial_rec_K25_50_100"),
            },
            "macro_flash_lite_exact_tiebreak": {
                "primary_mean_sub_ge3_K25_50_100": _macro("flash_lite_exact_tiebreak", "primary_mean_sub_ge3_K25_50_100"),
                "primary_mean_trial_rec_K25_50_100": _macro("flash_lite_exact_tiebreak", "primary_mean_trial_rec_K25_50_100"),
            },
            "macro_flash_lite_top90_rerank": {
                "primary_mean_sub_ge3_K25_50_100": _macro("flash_lite_top90_rerank", "primary_mean_sub_ge3_K25_50_100"),
                "primary_mean_trial_rec_K25_50_100": _macro("flash_lite_top90_rerank", "primary_mean_trial_rec_K25_50_100"),
            },
            "per_review": per_review,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    for rev in reviews:
        rid = rev["review_id"]
        pool_pmids = load_pool_pmids(args.benchmark_dir / rev["pool_pmids_file"])
        query = build_protocol_query(rev, mode=args.query_mode)
        sc_path = scores_dir / f"{rid}.scores.json.gz"
        t0 = time.time()
        if args.resume and sc_path.exists():
            with gzip.open(sc_path, "rt", encoding="utf-8") as fh:
                score_map = json.load(fh)["scores"]
            if all(p in score_map for p in pool_pmids):
                print(f"\n=== [{args.model_slug}] Loaded cached {rid} (N={len(pool_pmids)}) ===", flush=True)
                elapsed = 0.0
            else:
                score_map = None
        else:
            score_map = None

        if score_map is None:
            if loaded_bundle is None:
                loaded_bundle = load_cross_encoder(args.model, device=args.device, use_fp16=args.fp16)
            print(f"\n=== [{args.model_slug}] Scoring {rid} (N={len(pool_pmids)}) ===", flush=True)
            score_map = score_pool_cross_encoder(
                args.model,
                query,
                pool_pmids,
                cache,
                batch_size=args.batch_size,
                max_length=args.max_length,
                device=args.device,
                loaded_bundle=loaded_bundle,
            )
            elapsed = round(time.time() - t0, 1)

            # Save PMID-only score map
            with gzip.open(sc_path, "wt", encoding="utf-8") as fh:
                json.dump(
                    {
                        "review_id": rid,
                        "model": args.model,
                        "query_mode": args.query_mode,
                        "max_length": args.max_length,
                        "run_date": datetime.date.today().isoformat(),
                        "scores": score_map,
                    },
                    fh,
                )

        ev = evaluate_score_map(rev, pool_pmids, score_map)
        entry: dict = {
            "review_id": rid,
            "temporal_split": rev["temporal_split"],
            "elapsed_sec": elapsed,
            "standalone": ev,
        }

        # Also evaluate within-top-group tie-breaking of existing flash_lite single-pass scores
        fl_path = flash_dir / f"{rid}.scores.json.gz"
        if fl_path.exists():
            with gzip.open(fl_path, "rt", encoding="utf-8") as fh:
                fl_scores = json.load(fh)["scores"]
            exact_tb = blend_tiebreak(fl_scores, score_map, pool_pmids, mode="exact_tie")
            top90_tb = blend_tiebreak(fl_scores, score_map, pool_pmids, mode="top_group", top_threshold=90.0)
            entry["flash_lite_exact_tiebreak"] = evaluate_score_map(rev, pool_pmids, exact_tb)
            entry["flash_lite_top90_rerank"] = evaluate_score_map(rev, pool_pmids, top90_tb)

        per_review[rid] = entry
        print(
            f"  DONE {rid} ({elapsed}s) | standalone avgK_sub={ev['primary_mean_sub_ge3_K25_50_100']:.1%} "
            f"(K25={ev['budgets']['K=25']['sub_ge3']:.1%}, K50={ev['budgets']['K=50']['sub_ge3']:.1%}, K100={ev['budgets']['K=100']['sub_ge3']:.1%})",
            flush=True,
        )
        if "flash_lite_top90_rerank" in entry:
            tb_e = entry["flash_lite_exact_tiebreak"]
            tb_90 = entry["flash_lite_top90_rerank"]
            print(
                f"       flash_lite exact-tiebreak avgK_sub={tb_e['primary_mean_sub_ge3_K25_50_100']:.1%} | "
                f"top90-rerank avgK_sub={tb_90['primary_mean_sub_ge3_K25_50_100']:.1%}",
                flush=True,
            )
        _write_summary()

    summary = _write_summary()
    print(f"\nSaved neural reranker summary -> {args.output_json}")
    print("MACRO STANDALONE:", summary["macro_standalone"])
    print("MACRO FLASH_LITE EXACT TIEBREAK:", summary["macro_flash_lite_exact_tiebreak"])
    print("MACRO FLASH_LITE TOP90 RERANK:", summary["macro_flash_lite_top90_rerank"])


if __name__ == "__main__":
    main()
