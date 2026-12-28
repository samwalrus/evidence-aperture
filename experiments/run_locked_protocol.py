"""Unified Locked Protocol Runner for Evidence Aperture (`ccby_v1` Dev-6 & Test-25).

Executes the complete pre-registered protocol end-to-end with ZERO post-lock code edits
and strict physical separation between label-free ranking and single-shot label joining:

  1. `score`    — Frozen Stage-1 LLM multi-pass screening (Title + PICOS prompt, shuffled
                  batches of 50, ONE PASS AT A TIME across all reviews in the split so any
                  upstream model drift hits every review equally). NEVER reads trial labels.
  2. `tag`      — Local MLX `Llama-3.1-8B-Instruct-4bit` tagging of Stage-1 top-200 records
                  against (a) blind `honest_declared_facets.json`, (b) published strata names
                  (upper-bound arm), and (c) cleaned 9-column clinical propositionalization
                  for the exploratory blind DSSD arm (`--with-blind-dssd`). NEVER reads labels.
  3. `rank`     — Builds ALL 20-seed deterministic static zero-feedback rankings (PMID lists
                  ONLY) without reading ground-truth trial labels, writes compressed rankings
                  `<split>_locked_rankings.json.gz`, and writes `<split>_lock_manifest.json`
                  recording SHA-256 hashes of prompts, manifest, facets, pools, scores, tags,
                  rankings, model IDs, git commit, and package versions.
  4. `evaluate` — Single-shot final label-joining step. Verifies all SHA-256 hashes from the
                  lock manifest before joining `manifest.json` ground-truth trial labels ONCE,
                  evaluates all frozen rankings plus label-dependent arms (`correct_tags_bound`,
                  secondary interactive `active_tfidf_*`, `click_yield_*`, and exploratory
                  `active_ea_soft_holder`), and emits the locked 3-outcome verdict, Turn-Taking
                  clause, Early Breadth hypothesis tests, and moderator subset breakdowns.

Hard safety guard: `--split test_25` is REFUSED unless `--unlock-test` is passed explicitly.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import importlib.metadata
import json
import pathlib
import platform
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t as student_t
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from evidence_aperture.benchmark import (
    evaluate_benchmark_order,
    evaluate_early_breadth,
    evaluate_protocol_decision,
    evaluate_trial_utility_curves,
    load_benchmark_manifest,
    load_pool_pmids,
)
from evidence_aperture.dssd import (
    Condition,
    SoftSubgroup,
    active_dssd_screen,
    active_evidence_aperture_screen,
    build_any_tag_mask,
    build_correct_tags_mask,
    declared_aperture_direct_ru,
    declared_turn_taking,
    declared_xquad,
    default_clinical_lens,
    discover_soft_aperture_subgroups,
    interleave_subgroups,
    pysubgroup_dssd,
    rank_direct_expected_ru,
    shuffle_facet_identity_within_bands,
)
from evidence_aperture.propositionalize import (
    CLINICAL_PROPOSITION_PROMPT,
    MedCPTBiEncoder,
    SoftWordificationTable,
    TfidfSvdEncoder,
    canonicalize_clinical_table,
    soft_transformer_wordify,
)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_llm_ranker import (  # noqa: E402
    FROZEN_MEM_PROMPT,
    FROZEN_SCREEN_PROMPT,
    RateLimiter,
    call_llm_json,
    prompt_sha256,
    score_memorization_against_truth,
    score_pool_one_pass,
)
from run_local_llm_propositionalize import (  # noqa: E402
    BATCH_DECLARED_TAG_PROMPT,
    BATCH_PROPOSITION_PROMPT,
    run_propositionalize,
    run_tag_declared,
)


# ---------------------------------------------------------------------------
# Path & Split Helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git_head_sha(repo_root: pathlib.Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _package_versions() -> Dict[str, str]:
    pkgs = ["numpy", "scipy", "scikit-learn", "pandas", "pysubgroup", "torch", "transformers", "mlx-lm"]
    out: Dict[str, str] = {"python": platform.python_version()}
    for pkg in pkgs:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "not_installed"
    return out


def _select_split_reviews(manifest: dict, split: str, unlock_test: bool) -> List[dict]:
    if split == "dev_6_probed":
        revs = [r for r in manifest["reviews"] if r.get("eval_split") == "dev_6_probed"]
        assert len(revs) == 6, f"Expected 6 dev_6_probed reviews, found {len(revs)}"
        return revs
    if split == "test_25":
        if not unlock_test:
            raise PermissionError(
                "BLOCKED: Refusing to touch ccby_v1 Test-25 split without explicit --unlock-test flag."
            )
        revs = [
            r
            for r in manifest["reviews"]
            if r.get("eval_split") in {"test_14_unseen_by_llm", "test_2026_untouched"}
        ]
        assert len(revs) == 25, f"Expected 25 test reviews, found {len(revs)}"
        return revs
    raise ValueError(f"Unsupported split '{split}'. Expected 'dev_6_probed' or 'test_25'.")


def _validate_records_cache(
    bdir: pathlib.Path,
    reviews: Sequence[dict],
    cache: Dict[str, dict],
    cache_path: Optional[pathlib.Path] = None,
) -> None:
    """Refuse to start if any pool PMID across selected reviews is missing from local PubMed cache."""
    missing_by_rev: Dict[str, List[str]] = {}
    total_missing = 0
    for rev in reviews:
        rid = rev["review_id"]
        pool = load_pool_pmids(bdir / rev["pool_pmids_file"])
        miss = [p for p in pool if p not in cache or not isinstance(cache[p], dict) or "title" not in cache[p]]
        if miss:
            missing_by_rev[rid] = miss[:5]
            total_missing += len(miss)
    if total_missing > 0:
        raise RuntimeError(
            f"BLOCKED: {total_missing} pool PMID(s) missing from local PubMed cache ({cache_path}): "
            f"{missing_by_rev}. Re-run `python experiments/fetch_ccby_pilot_abstracts.py "
            f"--benchmark-dir {bdir} --cache-file {cache_path}` before scoring or ranking."
        )


def _strip_labels_for_blind_stage(rev: dict) -> dict:
    """Return a copy of a review dict with all ground-truth trials removed."""
    return {k: v for k, v in rev.items() if k != "trials"}


def _default_paths(bdir: pathlib.Path, split: str) -> Dict[str, pathlib.Path]:
    if split == "dev_6_probed":
        return {
            "scores_dir": bdir / "dev_gemini35_flash_lite_multipass_scores",
            "ckpt_dir": pathlib.Path("data/step3_checkpoints/gemini35_flash_lite_3pass"),
            "honest_tags_dir": bdir / "dev_llama31_8b_honest_tags",
            "published_tags_dir": bdir / "dev_llama31_8b_ceiling_tags",
            "published_facets_json": bdir / "dev6_ceiling_facets.json",
            "clinical_tables_dir": bdir / "dev_llama31_8b_clinical_tables",
            "rankings_gz": bdir / "dev_locked_rankings.json.gz",
            "lock_manifest": bdir / "dev_lock_manifest.json",
            "output_json": bdir / "dev_locked_protocol_rehearsal.json",
        }
    return {
        "scores_dir": bdir / "test25_gemini35_flash_lite_3pass_scores",
        "ckpt_dir": pathlib.Path("data/test25_checkpoints/gemini35_flash_lite_3pass"),
        "honest_tags_dir": bdir / "test25_llama31_8b_honest_tags",
        "published_tags_dir": bdir / "test25_llama31_8b_published_tags",
        "published_facets_json": pathlib.Path("data/test25_checkpoints/test25_published_strata_facets.json"),
        "clinical_tables_dir": bdir / "test25_llama31_8b_clinical_tables",
        "rankings_gz": bdir / "test25_locked_rankings.json.gz",
        "lock_manifest": bdir / "test25_lock_manifest.json",
        "output_json": bdir / "test25_locked_protocol_results.json",
    }


def _ensure_published_facets_spec(reviews: List[dict], out_path: pathlib.Path) -> pathlib.Path:
    """Build deterministic published-strata facet spec from axis keys (no trial labels)."""
    if out_path.exists():
        spec = json.loads(out_path.read_text(encoding="utf-8"))
        if all(r["review_id"] in spec.get("reviews", {}) for r in reviews):
            return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    revs_out: Dict[str, dict] = {}
    for rev in reviews:
        rid = rev["review_id"]
        axis = rev["primary_subgroup_axis"]
        in_counts = rev["subgroup_axes"][axis]["in_pool_trial_counts"]
        facets = []
        for g in sorted(in_counts.keys()):
            clean_g = g.replace("_", " ")
            facets.append(
                {
                    "id": g,
                    "label": clean_g,
                    "description": f"Studies belonging to the {axis.replace('_', ' ')} stratum: {clean_g}.",
                    "query": clean_g,
                }
            )
        revs_out[rid] = {"axis": axis, "facets": facets}
    out_path.write_text(
        json.dumps({"scope": "published_strata_names_upper_bound", "reviews": revs_out}, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path


def _rebalancing_headroom_at_70(rev: dict) -> float:
    """Theoretical best-case stratum-recall gain over uniform 0.70 recall across >=3-trial strata."""
    axis = rev["primary_subgroup_axis"]
    counts = sorted(
        int(c) for c in rev["subgroup_axes"][axis]["in_pool_trial_counts"].values() if int(c) >= 3
    )
    if len(counts) < 2:
        return 0.0
    tot = sum(counts)
    budget = int(round(0.70 * tot))
    rem = budget
    recs = []
    for c in counts:
        take = min(c, rem)
        recs.append(take / float(c))
        rem -= take
    return max(0.0, float(np.mean(recs)) - 0.70)


# ---------------------------------------------------------------------------
# Stage 1: `score` — Pass-by-Pass Frozen Stage-1 LLM Scoring (Zero Labels)
# ---------------------------------------------------------------------------


def cmd_score(args: argparse.Namespace) -> None:
    bdir = args.benchmark_dir
    manifest = load_benchmark_manifest(bdir / "manifest.json")
    reviews = [_strip_labels_for_blind_stage(r) for r in _select_split_reviews(manifest, args.split, args.unlock_test)]
    if args.review_ids:
        keep = set(args.review_ids)
        reviews = [r for r in reviews if r["review_id"] in keep]
        assert reviews, "No reviews matched --review-ids."

    paths = _default_paths(bdir, args.split)
    scores_dir = args.scores_dir or paths["scores_dir"]
    ckpt_dir = args.ckpt_dir or paths["ckpt_dir"]
    scores_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cache = json.loads(args.records_cache.read_text(encoding="utf-8"))
    _validate_records_cache(bdir, reviews, cache, args.records_cache)
    rate_limiter = RateLimiter(args.rpm) if args.rpm > 0 else None
    pass_indices = list(args.pass_indices) if args.pass_indices is not None else list(range(args.n_passes))

    # Optional 1-request memorization probe per review (cached; zero ground-truth joining here!)
    if not args.skip_mem_probe:
        for rev in reviews:
            rid = rev["review_id"]
            mem_ckpt = ckpt_dir / f"{rid}_mem.json"
            if not mem_ckpt.exists():
                print(f"[mem-probe] {rid} ...", flush=True)
                mem_raw = call_llm_json(
                    FROZEN_MEM_PROMPT.format(**rev),
                    provider=args.provider,
                    model=args.model,
                    rate_limiter=rate_limiter,
                )
                mem_ckpt.write_text(json.dumps(mem_raw, indent=2) + "\n", encoding="utf-8")

    # CRITICAL PROTOCOL INVARIANT: Iterate PASS-FIRST so EVERY review completes Pass p
    # before ANY review begins Pass p+1 (upstream model drift affects all reviews equally).
    for p_idx in pass_indices:
        print(f"\n================ PASS {p_idx + 1} / {args.n_passes} ({args.split}) ================", flush=True)
        for rev in reviews:
            rid = rev["review_id"]
            pool_pmids = load_pool_pmids(bdir / rev["pool_pmids_file"])
            ckpt = ckpt_dir / f"{rid}_pass{p_idx}.json"
            if ckpt.exists():
                ps = json.loads(ckpt.read_text(encoding="utf-8"))
                if all(p in ps for p in pool_pmids):
                    print(f"  [pass {p_idx + 1}] {rid}: cached ({len(ps)}/{len(pool_pmids)})", flush=True)
                    _write_score_map_from_checkpoints(rid, pool_pmids, ckpt_dir, scores_dir, args)
                    continue
            t0 = time.time()
            print(
                f"  [pass {p_idx + 1}] {rid}: scoring N={len(pool_pmids)} (batch={args.batch_size}, workers={args.workers}, rpm={args.rpm})...",
                flush=True,
            )
            partial_ckpt = ckpt_dir / f"{rid}_pass{p_idx}_partial.jsonl"
            blocked_log = ckpt_dir / f"{rid}_pass{p_idx}_blocked.jsonl"
            ps = score_pool_one_pass(
                rev,
                pool_pmids,
                cache,
                provider=args.provider,
                model=args.model,
                base_url="",
                batch_size=args.batch_size,
                max_abstract_chars=args.max_abstract_chars,
                shuffle_seed=2000 + p_idx,
                workers=args.workers,
                rate_limiter=rate_limiter,
                partial_ckpt=partial_ckpt,
                blocked_log=blocked_log,
            )
            ckpt.write_text(json.dumps(ps), encoding="utf-8")
            n_done = _write_score_map_from_checkpoints(rid, pool_pmids, ckpt_dir, scores_dir, args)
            print(
                f"  [pass {p_idx + 1}] DONE {rid} ({time.time() - t0:.1f}s) -> {n_done} total completed passes saved.",
                flush=True,
            )


def _write_score_map_from_checkpoints(
    rid: str,
    pool_pmids: Sequence[str],
    ckpt_dir: pathlib.Path,
    scores_dir: pathlib.Path,
    args: argparse.Namespace,
) -> int:
    completed_passes: List[Dict[str, int]] = []
    blocked_entries: List[dict] = []
    for p_idx in range(args.n_passes):
        ck = ckpt_dir / f"{rid}_pass{p_idx}.json"
        if ck.exists():
            ps = json.loads(ck.read_text(encoding="utf-8"))
            if all(p in ps for p in pool_pmids):
                completed_passes.append({p: int(ps[p]) for p in pool_pmids})
        bl = ckpt_dir / f"{rid}_pass{p_idx}_blocked.jsonl"
        if bl.exists():
            for raw_line in bl.read_text(encoding="utf-8").splitlines():
                if raw_line.strip():
                    blocked_entries.append(json.loads(raw_line))
    if not completed_passes:
        return 0
    avg_scores = {
        p: round(float(np.mean([ps[p] for ps in completed_passes])), 3) for p in pool_pmids
    }
    mem_raw = None
    mem_ckpt = ckpt_dir / f"{rid}_mem.json"
    if mem_ckpt.exists():
        mem_raw = json.loads(mem_ckpt.read_text(encoding="utf-8"))
    payload = {
        "review_id": rid,
        "provider": args.provider,
        "model": args.model,
        "run_date": datetime.date.today().isoformat(),
        "n_passes_completed": len(completed_passes),
        "batch_size": args.batch_size,
        "batch_order": "shuffled_per_pass",
        "max_abstract_chars": args.max_abstract_chars,
        "screen_prompt_sha256": prompt_sha256(FROZEN_SCREEN_PROMPT),
        "mem_prompt_sha256": prompt_sha256(FROZEN_MEM_PROMPT),
        "memorization_raw": mem_raw,
        "content_blocked_fallbacks": blocked_entries,
        "passes": completed_passes,
        "scores": avg_scores,
    }
    with gzip.open(scores_dir / f"{rid}.scores.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return len(completed_passes)


# ---------------------------------------------------------------------------
# Stage 2: `tag` — Local MLX Declared-Facet Tagging + Blind Clinical Tables
# ---------------------------------------------------------------------------


def cmd_tag(args: argparse.Namespace) -> None:
    bdir = args.benchmark_dir
    manifest = load_benchmark_manifest(bdir / "manifest.json")
    reviews = _select_split_reviews(manifest, args.split, args.unlock_test)
    paths = _default_paths(bdir, args.split)

    scores_dir = args.scores_dir or paths["scores_dir"]
    honest_tags_dir = args.honest_tags_dir or paths["honest_tags_dir"]
    published_tags_dir = args.published_tags_dir or paths["published_tags_dir"]
    clinical_tables_dir = args.clinical_tables_dir or paths["clinical_tables_dir"]

    # Verify uniform pass counts across all reviews BEFORE tagging top-200
    pass_counts = {}
    for rev in reviews:
        rid = rev["review_id"]
        sf = scores_dir / f"{rid}.scores.json.gz"
        if not sf.exists():
            raise FileNotFoundError(f"Missing score map {sf}; run `score` first.")
        with gzip.open(sf, "rt", encoding="utf-8") as fh:
            obj = json.load(fh)
        n_p = int(obj.get("n_passes_completed", obj.get("n_passes", 0)))
        pass_counts[rid] = n_p
        if n_p < args.min_passes:
            raise RuntimeError(
                f"{rid} has only {n_p} passes (< --min-passes {args.min_passes}). Complete scoring first."
            )
    if len(set(pass_counts.values())) > 1:
        raise RuntimeError(f"Non-uniform pass counts across {args.split}: {pass_counts}")
    print(f"[tag] Verified uniform {next(iter(pass_counts.values()))}-pass scores for {len(reviews)} reviews.", flush=True)

    pub_facets_path = _ensure_published_facets_spec(reviews, paths["published_facets_json"])
    shared_cache = json.loads(args.records_cache.read_text(encoding="utf-8"))
    _validate_records_cache(bdir, reviews, shared_cache, args.records_cache)

    # Strip ground-truth trials from manifest passed into taggers
    blind_manifest = dict(manifest, reviews=[_strip_labels_for_blind_stage(r) for r in manifest["reviews"]])

    from mlx_lm import load

    print(f"[tag] Loading local MLX model once: {args.mlx_model} ...", flush=True)
    t0 = time.time()
    model, tok = load(args.mlx_model)
    print(f"[tag] Loaded in {time.time() - t0:.1f}s", flush=True)

    # 2a. Blind honest declared facets (top-200)
    run_tag_declared(
        SimpleNamespace(
            benchmark_dir=bdir,
            scores_dir=scores_dir,
            facets_json=bdir / "honest_declared_facets.json",
            model=args.mlx_model,
            batch_size=args.batch_size,
            records_per_prompt=args.records_per_prompt,
            top_m_prop=args.top_m,
            review_ids=args.review_ids,
            split=args.split,
            allow_test_split=args.unlock_test,
            out_dir=honest_tags_dir,
        ),
        model,
        tok,
        blind_manifest,
        shared_cache,
    )

    # 2b. Published strata names (upper-bound arm, top-200)
    run_tag_declared(
        SimpleNamespace(
            benchmark_dir=bdir,
            scores_dir=scores_dir,
            facets_json=pub_facets_path,
            model=args.mlx_model,
            batch_size=args.batch_size,
            records_per_prompt=args.records_per_prompt,
            top_m_prop=args.top_m,
            review_ids=args.review_ids,
            split=args.split,
            allow_test_split=args.unlock_test,
            out_dir=published_tags_dir,
        ),
        model,
        tok,
        blind_manifest,
        shared_cache,
    )

    # 2c. Exploratory blind 9-column clinical propositionalization (top-200 + 60 bg)
    if args.with_blind_dssd:
        run_propositionalize(
            SimpleNamespace(
                benchmark_dir=bdir,
                scores_dir=scores_dir,
                model=args.mlx_model,
                batch_size=args.batch_size,
                records_per_prompt=args.records_per_prompt,
                top_m_prop=args.top_m,
                bg_sample=60,
                review_ids=args.review_ids,
                split=args.split,
                allow_test_split=args.unlock_test,
                out_dir=clinical_tables_dir,
            ),
            model,
            tok,
            blind_manifest,
            shared_cache,
        )


# ---------------------------------------------------------------------------
# Stage 3: `rank` — Zero-Label Static Ranking Builder + Lock Manifest
# ---------------------------------------------------------------------------


def _load_tag_matrix(tags_file: pathlib.Path, pool_pmids: Sequence[str]) -> Tuple[np.ndarray, List[dict], np.ndarray]:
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


def _pad_to_cap(ord_part: List[int], scores_j: np.ndarray, cap: int) -> List[int]:
    n = scores_j.size
    eff = min(n, cap)
    if len(ord_part) >= eff:
        return ord_part[:eff]
    seen_set = set(ord_part)
    tail = [int(i) for i in np.argsort(-scores_j) if int(i) not in seen_set]
    return (ord_part + tail)[:eff]


def _per_facet_sim_turn_taking(
    sims: np.ndarray,
    base_scores: np.ndarray,
    *,
    alpha_base: float = 0.65,
    budget_limit: int = 105,
    seed: int = 42,
) -> List[int]:
    n = base_scores.size
    limit = min(n, int(budget_limit))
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
    queues.append([int(i) for i in np.argsort(-(p_s1 + jitter))])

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


def _plausibility_ratio(s1: np.ndarray, top_m: int = 120) -> float:
    n = s1.size
    s_min, s_max = float(s1.min()), float(s1.max())
    top_cut = float(np.sort(s1)[::-1][min(n - 1, top_m - 1)])
    p_cut = (top_cut - s_min) / (s_max - s_min) if s_max > s_min else 0.0
    return max(0.70, p_cut) if s_max > 1.5 else max(0.50, p_cut)


def _compute_tfidf_views(rev: dict, pool: Sequence[str], records: Dict[str, dict], honest_facets: List[dict]):
    n = len(pool)
    docs = [f"{records[p]['title']}. {records[p]['abstract']}" for p in pool]
    q_txt = str(rev["title"])
    facet_queries = [f"{rev['title']} {f.get('query', f.get('label', ''))}" for f in honest_facets]
    facet_short_queries = [str(f.get("query", f.get("label", ""))) for f in honest_facets]
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words="english")
    mat = vec.fit_transform([q_txt] + facet_queries + facet_short_queries + docs)
    n_f = len(honest_facets)
    doc_mat = mat[1 + 2 * n_f :]
    s_tfidf = (doc_mat @ mat[0:1].T).toarray().ravel()
    tfidf_facet_sims = (mat[1 : 1 + n_f] @ doc_mat.T).toarray()
    tfidf_short_sims = (mat[1 + n_f : 1 + 2 * n_f] @ doc_mat.T).toarray()
    M_lex = np.zeros((n_f, n), dtype=float)
    for fi in range(n_f):
        pos_idx = np.where(tfidf_short_sims[fi] >= 0.05)[0]
        if pos_idx.size > 0:
            M_lex[fi, pos_idx] = 1.0
    return doc_mat, s_tfidf, tfidf_facet_sims, M_lex, facet_queries


def cmd_rank(args: argparse.Namespace) -> None:
    bdir = args.benchmark_dir
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    manifest = load_benchmark_manifest(bdir / "manifest.json")
    # Strictly strip all ground-truth trials BEFORE building any ranking!
    reviews = [_strip_labels_for_blind_stage(r) for r in _select_split_reviews(manifest, args.split, args.unlock_test)]
    paths = _default_paths(bdir, args.split)

    scores_dir = args.scores_dir or paths["scores_dir"]
    honest_tags_dir = args.honest_tags_dir or paths["honest_tags_dir"]
    published_tags_dir = args.published_tags_dir or paths["published_tags_dir"]
    clinical_tables_dir = args.clinical_tables_dir or paths["clinical_tables_dir"]
    rankings_gz = args.rankings_gz or paths["rankings_gz"]
    lock_manifest_path = args.lock_manifest or paths["lock_manifest"]

    records = json.loads(args.records_cache.read_text(encoding="utf-8"))
    _validate_records_cache(bdir, reviews, records, args.records_cache)
    medcpt = MedCPTBiEncoder(
        hf_cache_dir=args.hf_cache_dir, embed_cache_dir=args.embed_cache_dir, local_files_only=True
    )

    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    bcap = int(args.budget_cap)
    rankings_by_review: Dict[str, Dict[str, List[List[str]]]] = {}
    review_meta: Dict[str, dict] = {}
    pool_hashes: Dict[str, str] = {}
    score_hashes: Dict[str, str] = {}
    honest_tag_hashes: Dict[str, str] = {}
    pub_tag_hashes: Dict[str, str] = {}
    clinical_hashes: Dict[str, str] = {}

    t0_all = time.time()
    for rev in reviews:
        rid = rev["review_id"]
        assert "trials" not in rev, "Label leakage guard violated in `rank`!"
        pool_path = bdir / rev["pool_pmids_file"]
        pool = load_pool_pmids(pool_path)
        n = len(pool)
        pool_hashes[rid] = _sha256_file(pool_path)

        sf = scores_dir / f"{rid}.scores.json.gz"
        score_hashes[rid] = _sha256_file(sf)
        with gzip.open(sf, "rt", encoding="utf-8") as fh:
            sc_blob = json.load(fh)
        sc_map = sc_blob["scores"]
        s1 = np.array([float(sc_map[p]) for p in pool], dtype=float)
        plaus_ratio = _plausibility_ratio(s1, top_m=120)

        hf = honest_tags_dir / f"{rid}.declared_tags.json.gz"
        honest_tag_hashes[rid] = _sha256_file(hf)
        M_honest, honest_facets, tagged_mask = _load_tag_matrix(hf, pool)
        M_any_tag = build_any_tag_mask(M_honest)
        tagged_idx = np.where(tagged_mask)[0]

        pf = published_tags_dir / f"{rid}.declared_tags.json.gz"
        pub_tag_hashes[rid] = _sha256_file(pf)
        M_pub, pub_facets, _ = _load_tag_matrix(pf, pool)

        _, s_tfidf, tfidf_facet_sims, M_honest_lex, facet_queries = _compute_tfidf_views(
            rev, pool, records, honest_facets
        )

        rec_list = [records.get(p, {"title": "", "abstract": ""}) for p in pool]
        doc_emb = medcpt.encode_documents(rec_list, cache_key=rid)
        q_emb = medcpt.encode_witems(facet_queries)
        medcpt_sims = q_emb @ doc_emb.T

        # Exploratory blind DSSD zero-feedback discovery (strictly from Stage-1 scores + clinical table)
        sgs_ea_0fb = None
        sgs_ps_0fb = None
        if args.with_blind_dssd:
            cf = clinical_tables_dir / f"{rid}.clinical.json.gz"
            clinical_hashes[rid] = _sha256_file(cf)
            with gzip.open(cf, "rt", encoding="utf-8") as fh:
                raw_rows = json.load(fh)["rows"]
            clin_df = canonicalize_clinical_table([raw_rows.get(p, {}) for p in pool])
            rng_init = np.random.default_rng(args.seed_start)
            s1_init = s1 + rng_init.uniform(0.0, 1e-6, size=n)
            m_plaus = min(n, 120)
            plaus_idx = np.argsort(-s1_init)[:m_plaus]
            soft_table = soft_transformer_wordify(
                rec_list, df_hard=clin_df, plausible_indices=plaus_idx, encoder=TfidfSvdEncoder()
            )
            s_min, s_max = float(s1.min()), float(s1.max())
            y_hat = (s1 - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)
            n_ab = int(np.sum(y_hat >= plaus_ratio))
            eff_plaus_m = max(30, min(m_plaus, n_ab))
            sgs_ea_0fb = discover_soft_aperture_subgroups(
                soft_table, y_hat, lens=default_clinical_lens(), k=6, plausible_top_m=eff_plaus_m
            )
            sgs_ps_0fb = pysubgroup_dssd(
                clin_df, y_hat, k=6, selection="cover", max_depth=2, min_support=3, size_exponent=0.5, alpha=0.5
            )

        rev_orders: Dict[str, List[List[str]]] = {}

        def _store(name: str, idxs: List[int], s_tie: np.ndarray) -> None:
            padded = _pad_to_cap(idxs, s_tie, bcap)
            rev_orders.setdefault(name, []).append([pool[i] for i in padded])

        for sd in seeds:
            rng = np.random.default_rng(sd)
            s1_j = s1 + rng.uniform(0.0, 1e-5, size=n)
            tf_j = s_tfidf + rng.uniform(0.0, 1e-6, size=n)

            # Strong Stage-1 confirmatory & secondary zero-feedback methods
            _store("stage1_alone", list(np.argsort(-s1_j)[:bcap]), s1_j)
            _store(
                "declared_aperture_holder",
                declared_aperture_direct_ru(
                    M_honest, s1, concavity="holder", target_mode="equal",
                    min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd,
                ),
                s1_j,
            )
            _store(
                "declared_aperture_andcg",
                declared_aperture_direct_ru(
                    M_honest, s1, concavity="alpha_ndcg", target_mode="equal",
                    min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd,
                ),
                s1_j,
            )
            _store(
                "declared_turn_taking_plus_gen",
                declared_turn_taking(
                    M_honest, s1, include_general_turn=True,
                    min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd,
                ),
                s1_j,
            )
            _store(
                "declared_turn_taking_facets_only",
                declared_turn_taking(
                    M_honest, s1, include_general_turn=False,
                    min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd,
                ),
                s1_j,
            )
            _store(
                "declared_xquad",
                declared_xquad(
                    M_honest, s1, lam=0.5, coverage_decay=0.5, budget_limit=bcap, seed=sd,
                ),
                s1_j,
            )
            _store(
                "declared_per_facet_medcpt_rr",
                _per_facet_sim_turn_taking(medcpt_sims, s1, alpha_base=0.65, budget_limit=bcap, seed=sd),
                s1_j,
            )

            # Round-6 Mandatory Negative Controls
            M_id_shuf = shuffle_facet_identity_within_bands(M_honest, s1, band_width=5.0, seed=sd)
            _store(
                "declared_aperture_id_shuffled",
                declared_aperture_direct_ru(
                    M_id_shuf, s1, concavity="holder", target_mode="equal",
                    min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd,
                ),
                s1_j,
            )
            _store(
                "declared_aperture_any_tag",
                declared_aperture_direct_ru(
                    M_any_tag, s1, concavity="holder", target_mode="equal",
                    min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd,
                ),
                s1_j,
            )
            M_full_shuf = M_honest.copy()
            perm_t = rng.permutation(tagged_idx)
            M_full_shuf[:, tagged_idx] = M_honest[:, perm_t]
            _store(
                "declared_aperture_full_shuffled",
                declared_aperture_direct_ru(
                    M_full_shuf, s1, concavity="holder", target_mode="equal",
                    min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd,
                ),
                s1_j,
            )

            # Published-Names LLM-Tagged Reference Arms (relabeled old "ceiling")
            _store(
                "declared_aperture_published_llm_tagged",
                declared_aperture_direct_ru(
                    M_pub, s1, concavity="holder", target_mode="equal",
                    min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd,
                ),
                s1_j,
            )
            _store(
                "declared_turn_taking_published_llm_tagged",
                declared_turn_taking(
                    M_pub, s1, include_general_turn=True,
                    min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd,
                ),
                s1_j,
            )
            _store(
                "declared_xquad_published_llm_tagged",
                declared_xquad(
                    M_pub, s1, lam=0.5, coverage_decay=0.5, budget_limit=bcap, seed=sd,
                ),
                s1_j,
            )

            # Clean Static Weak TF-IDF 2x2 Cells (zero LLM leakage)
            _store("tfidf_alone", list(np.argsort(-tf_j)[:bcap]), tf_j)
            _store(
                "tfidf_lex_turn_taking_plus_gen",
                declared_turn_taking(
                    M_honest_lex, s_tfidf, include_general_turn=True,
                    min_score_ratio=0.0, budget_limit=bcap, seed=sd,
                ),
                tf_j,
            )
            _store(
                "tfidf_lex_aperture_holder",
                declared_aperture_direct_ru(
                    M_honest_lex, s_tfidf, concavity="holder", target_mode="equal",
                    min_score_ratio=0.0, budget_limit=bcap, seed=sd,
                ),
                tf_j,
            )
            _store(
                "tfidf_per_facet_rr",
                _per_facet_sim_turn_taking(tfidf_facet_sims, s_tfidf, alpha_base=0.50, budget_limit=bcap, seed=sd),
                tf_j,
            )

            # Exploratory blind DSSD zero-feedback cells
            if args.with_blind_dssd and sgs_ea_0fb is not None and sgs_ps_0fb is not None:
                _store(
                    "ea_soft_holder_0fb",
                    rank_direct_expected_ru(
                        sgs_ea_0fb, s1_j, concavity="holder", target_mode="tempered",
                        min_score_ratio=plaus_ratio, budget_limit=bcap,
                    ),
                    s1_j,
                )
                _store(
                    "pysubgroup_dssd_rr_0fb",
                    interleave_subgroups(
                        sgs_ps_0fb, s1_j, mode="round_robin", min_score_ratio=plaus_ratio, budget_limit=bcap,
                    ),
                    s1_j,
                )

        rankings_by_review[rid] = rev_orders
        review_meta[rid] = {
            "n_pool": n,
            "stage1_model": sc_blob.get("model"),
            "n_passes_completed": int(sc_blob.get("n_passes_completed", sc_blob.get("n_passes", 0))),
            "n_honest_facets": len(honest_facets),
            "honest_facet_counts": {honest_facets[i]["id"]: int(M_honest[i].sum()) for i in range(len(honest_facets))},
            "n_published_facets": len(pub_facets),
        }
        print(f"  [rank] built {len(rev_orders)} zero-label static methods x {args.n_seeds} seeds for {rid}", flush=True)

    rankings_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(rankings_gz, "wt", encoding="utf-8") as fh:
        json.dump(
            {
                "split": args.split,
                "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "n_seeds": args.n_seeds,
                "seed_start": args.seed_start,
                "budget_cap": bcap,
                "label_free_verified": True,
                "review_meta": review_meta,
                "rankings": rankings_by_review,
            },
            fh,
        )

    lock_manifest = {
        "split": args.split,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_head_sha": _git_head_sha(repo_root),
        "packages": _package_versions(),
        "n_reviews": len(reviews),
        "review_ids": [r["review_id"] for r in reviews],
        "n_seeds": args.n_seeds,
        "seed_start": args.seed_start,
        "budget_cap": bcap,
        "with_blind_dssd": bool(args.with_blind_dssd),
        "models": {
            "stage1_llm": next(iter(review_meta.values()))["stage1_model"],
            "facet_tagger_and_propositionalizer": args.mlx_model,
            "dense_retriever": "ncbi/MedCPT-Query-Encoder + ncbi/MedCPT-Article-Encoder",
        },
        "prompt_sha256": {
            "FROZEN_SCREEN_PROMPT": _sha256_text(FROZEN_SCREEN_PROMPT),
            "FROZEN_MEM_PROMPT": _sha256_text(FROZEN_MEM_PROMPT),
            "BATCH_DECLARED_TAG_PROMPT": _sha256_text(BATCH_DECLARED_TAG_PROMPT),
            "CLINICAL_PROPOSITION_PROMPT": _sha256_text(CLINICAL_PROPOSITION_PROMPT),
            "BATCH_PROPOSITION_PROMPT": _sha256_text(BATCH_PROPOSITION_PROMPT),
        },
        "artifact_sha256": {
            "manifest.json": _sha256_file(bdir / "manifest.json"),
            "honest_declared_facets.json": _sha256_file(bdir / "honest_declared_facets.json"),
            "honest_facets_provenance.json": _sha256_file(bdir / "honest_facets_provenance.json"),
            "facet_match_coding.json": _sha256_file(bdir / "facet_match_coding.json"),
            "rankings_gz": _sha256_file(rankings_gz),
            "pools": pool_hashes,
            "scores": score_hashes,
            "honest_tags": honest_tag_hashes,
            "published_tags": pub_tag_hashes,
            "clinical_tables": clinical_hashes,
        },
        "review_meta": review_meta,
    }
    lock_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    lock_manifest_path.write_text(json.dumps(lock_manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[rank] DONE in {time.time() - t0_all:.1f}s\n"
        f"  Frozen rankings -> {rankings_gz} (sha256={lock_manifest['artifact_sha256']['rankings_gz'][:16]})\n"
        f"  Lock manifest   -> {lock_manifest_path}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage 4: `evaluate` — Single-Shot Final Label Joining & Decision Verdict
# ---------------------------------------------------------------------------


def _eval_order_full(
    rev: dict,
    pool_pmids: Sequence[str],
    order_indices: Sequence[int],
    *,
    seed_pmids: Sequence[str] = (),
) -> dict:
    axis = rev["primary_subgroup_axis"]
    in_counts = rev["subgroup_axes"][axis]["in_pool_trial_counts"]
    ge3 = sorted(g for g, c in in_counts.items() if c >= 3)
    budgets = {}
    for kf in (25, 50, 100):
        ev = evaluate_benchmark_order(
            rev, pool_pmids, order_indices, seed_pmids=list(seed_pmids),
            rate=(kf + 0.001) / len(pool_pmids), axis=axis, min_trials_primary=3,
        )
        sub_recs = ev["trial_sub_recs"]
        qual_vals = [(g, sub_recs[g]) for g in ge3 if g in sub_recs]
        worst_v = min(v for _, v in qual_vals) if qual_vals else float("nan")
        budgets[f"K={kf}"] = {
            "trial_rec": float(ev["trial_rec"]),
            "sub_ge3": float(ev["trial_mean_sub_ge3"]),
            "worst_ge3_val": float(worst_v),
            "small_missed": float(ev["small_groups_missed"]),
        }
    curves = evaluate_trial_utility_curves(
        rev, pool_pmids, order_indices, seed_pmids=list(seed_pmids), axis=axis, k_max=100, gamma=0.5, alpha_ndcg=0.5
    )
    eb = evaluate_early_breadth(
        rev, pool_pmids, order_indices, seed_pmids=list(seed_pmids), axis=axis, ks=(5, 10, 15, 20)
    )
    return {
        "avgK_sub_ge3": float(np.mean([budgets[k]["sub_ge3"] for k in ("K=25", "K=50", "K=100")])),
        "avgK_trial_rec": float(np.mean([budgets[k]["trial_rec"] for k in ("K=25", "K=50", "K=100")])),
        "early_breadth": float(eb["early_breadth_mean"]),
        "early_breadth_by_k": {f"K={k}": float(v) for k, v in eb["by_k"].items()},
        "rAUC_100": float(curves["rAUC_trial"]),
        "rU_aNDCG_100": float(curves["rU_aNDCG_trial"]),
        "rU_aNDCG_ge3_100": float(curves["rU_aNDCG_ge3_trial"]),
        "rU_temp_100": float(curves["rU_temp_trial"]),
        "budgets": budgets,
    }


def _agg_evals(evals: List[dict]) -> dict:
    out: Dict[str, Any] = {
        "n_seeds": len(evals),
        "avgK_sub_ge3": round(float(np.mean([e["avgK_sub_ge3"] for e in evals])), 4),
        "avgK_trial_rec": round(float(np.mean([e["avgK_trial_rec"] for e in evals])), 4),
        "early_breadth": round(float(np.mean([e["early_breadth"] for e in evals])), 4),
        "early_breadth_by_k": {
            bk: round(float(np.mean([e["early_breadth_by_k"][bk] for e in evals])), 4)
            for bk in ("K=5", "K=10", "K=15", "K=20")
        },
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


def _paired_ci(diffs: Sequence[float]) -> List[float]:
    arr = np.asarray(diffs, dtype=float)
    m = float(arr.mean()) if arr.size else float("nan")
    if arr.size < 2:
        return [round(m, 4), round(m, 4), round(m, 4)]
    se = float(arr.std(ddof=1)) / np.sqrt(arr.size)
    tc = float(student_t.ppf(0.975, df=arr.size - 1))
    return [round(m, 4), round(m - tc * se, 4), round(m + tc * se, 4)]


def _click_yield_aperture(
    facet_masks: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    min_score_ratio: float,
    budget_limit: int,
    seed: int,
) -> List[int]:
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
        sgs, sc_j, concavity="holder", target_mode="equal", labels=labels,
        min_score_ratio=min_score_ratio, base_floor=0.08, budget_limit=budget_limit,
    )


def _active_tfidf_fair_start(
    X_doc,
    labels: np.ndarray,
    M_lex: np.ndarray,
    seed_indices: List[int],
    *,
    use_aperture: bool,
    budget_limit: int,
    seed: int,
) -> List[int]:
    """Secondary interactive active TF-IDF initialized from fair random starts (1 rel + 5 irrel).

    Returns strictly the POST-SEED screening order (length `budget_limit`); seed papers are
    used to train the active classifier from step 1 and excluded from recall denominators.
    """
    n = len(labels)
    rng = np.random.default_rng(seed)
    seen = np.zeros(n, dtype=bool)
    labeled: List[int] = list(seed_indices)
    for idx in labeled:
        seen[idx] = True
    post_order: List[int] = []

    sgs: List[SoftSubgroup] = []
    if use_aperture:
        for f in range(M_lex.shape[0]):
            mf = np.clip(M_lex[f], 0.0, 1.0)
            if float(mf.sum()) >= 1.0:
                sgs.append(SoftSubgroup((Condition("lex", str(f)),), mf, 1.0, float(mf.sum()), float(mf.sum()), 0.5))

    limit = min(n - len(labeled), int(budget_limit))
    while len(post_order) < limit:
        clf = LogisticRegression(solver="liblinear", max_iter=200, class_weight="balanced")
        clf.fit(X_doc[labeled], labels[labeled])
        p_cur = clf.predict_proba(X_doc)[:, 1] + rng.uniform(0.0, 1e-6, size=n)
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
                sgs, p_cur, concavity="holder", target_mode="equal",
                labels=labels, seed_indices=labeled, budget_limit=len(labeled) + 1,
                min_score_ratio=msr, base_floor=0.08,
            )
            pick = int(nxt[-1])
        seen[pick] = True
        labeled.append(pick)
        post_order.append(pick)
    return post_order


def _verify_lock_hashes(bdir: pathlib.Path, lock: dict, paths: Dict[str, pathlib.Path], args: argparse.Namespace) -> None:
    art = lock["artifact_sha256"]
    scores_dir = args.scores_dir or paths["scores_dir"]
    honest_tags_dir = args.honest_tags_dir or paths["honest_tags_dir"]
    published_tags_dir = args.published_tags_dir or paths["published_tags_dir"]
    clinical_tables_dir = args.clinical_tables_dir or paths["clinical_tables_dir"]
    rankings_gz = args.rankings_gz or paths["rankings_gz"]

    checks = [
        ("manifest.json", bdir / "manifest.json", art["manifest.json"]),
        ("honest_declared_facets.json", bdir / "honest_declared_facets.json", art["honest_declared_facets.json"]),
        ("facet_match_coding.json", bdir / "facet_match_coding.json", art["facet_match_coding.json"]),
        ("rankings_gz", rankings_gz, art["rankings_gz"]),
    ]
    for rid, exp_h in art["scores"].items():
        checks.append((f"scores/{rid}", scores_dir / f"{rid}.scores.json.gz", exp_h))
    for rid, exp_h in art["honest_tags"].items():
        checks.append((f"honest_tags/{rid}", honest_tags_dir / f"{rid}.declared_tags.json.gz", exp_h))
    for rid, exp_h in art["published_tags"].items():
        checks.append((f"published_tags/{rid}", published_tags_dir / f"{rid}.declared_tags.json.gz", exp_h))
    for rid, exp_h in art.get("clinical_tables", {}).items():
        checks.append((f"clinical_tables/{rid}", clinical_tables_dir / f"{rid}.clinical.json.gz", exp_h))

    for label, fpath, expected in checks:
        actual = _sha256_file(fpath)
        if actual != expected:
            raise RuntimeError(
                f"LOCK INTEGRITY FAILURE on {label} ({fpath}): expected {expected[:16]}, got {actual[:16]}!"
            )
    print(f"[evaluate] Verified {len(checks)} cryptographic SHA-256 lock hashes OK.", flush=True)


def _summarize_subset(per_review: Dict[str, dict], rids: List[str], method_names: List[str]) -> dict:
    if not rids:
        return {"n_reviews": 0, "methods": {}, "decision": None}
    macro: Dict[str, dict] = {}
    for m in method_names:
        ref_m = (
            "active_tfidf_greedy"
            if m.startswith("active_tfidf_")
            else ("tfidf_alone" if m.startswith("tfidf_") else "stage1_alone")
        )
        avg_s = float(np.mean([per_review[r]["methods"][m]["avgK_sub_ge3"] for r in rids]))
        avg_t = float(np.mean([per_review[r]["methods"][m]["avgK_trial_rec"] for r in rids]))
        eb = float(np.mean([per_review[r]["methods"][m]["early_breadth"] for r in rids]))
        a_ge3 = float(np.mean([per_review[r]["methods"][m]["rU_aNDCG_ge3_100"] for r in rids]))
        a_all = float(np.mean([per_review[r]["methods"][m]["rU_aNDCG_100"] for r in rids]))
        ru_t = float(np.mean([per_review[r]["methods"][m]["rU_temp_100"] for r in rids]))
        k25_w = float(np.mean([per_review[r]["methods"][m]["budgets"]["K=25"]["worst_ge3_val"] for r in rids]))
        sm25 = float(np.sum([per_review[r]["methods"][m]["budgets"]["K=25"]["small_missed"] for r in rids]))
        d_sub = _paired_ci([per_review[r]["methods"][m]["avgK_sub_ge3"] - per_review[r]["methods"][ref_m]["avgK_sub_ge3"] for r in rids])
        d_tri = _paired_ci([per_review[r]["methods"][m]["avgK_trial_rec"] - per_review[r]["methods"][ref_m]["avgK_trial_rec"] for r in rids])
        d_eb = _paired_ci([per_review[r]["methods"][m]["early_breadth"] - per_review[r]["methods"][ref_m]["early_breadth"] for r in rids])
        macro[m] = {
            "ref_comparator": ref_m,
            "avgK_sub_ge3": round(avg_s, 4),
            "diff_sub_vs_ref": d_sub,
            "avgK_trial_rec": round(avg_t, 4),
            "diff_trial_vs_ref": d_tri,
            "early_breadth": round(eb, 4),
            "diff_eb_vs_ref": d_eb,
            "rU_aNDCG_ge3_100": round(a_ge3, 4),
            "rU_aNDCG_100": round(a_all, 4),
            "rU_temp_100": round(ru_t, 4),
            "K25_worst_ge3": round(k25_w, 4),
            "small_missed_K25_sum": round(sm25, 2),
        }

    # Formal 3-outcome protocol decision & Early Breadth identity-shuffled test
    ap = "declared_aperture_holder"
    s1 = "stage1_alone"
    tt_g = "declared_turn_taking_plus_gen"
    tt_f = "declared_turn_taking_facets_only"
    id_sh = "declared_aperture_id_shuffled"

    decision = evaluate_protocol_decision(
        primary_diffs=[per_review[r]["methods"][ap]["avgK_sub_ge3"] - per_review[r]["methods"][s1]["avgK_sub_ge3"] for r in rids],
        trial_recall_diffs=[per_review[r]["methods"][ap]["avgK_trial_rec"] - per_review[r]["methods"][s1]["avgK_trial_rec"] for r in rids],
        vs_tt_gen_primary=[per_review[r]["methods"][ap]["avgK_sub_ge3"] - per_review[r]["methods"][tt_g]["avgK_sub_ge3"] for r in rids],
        vs_tt_facets_primary=[per_review[r]["methods"][ap]["avgK_sub_ge3"] - per_review[r]["methods"][tt_f]["avgK_sub_ge3"] for r in rids],
        vs_tt_gen_eb=[per_review[r]["methods"][ap]["early_breadth"] - per_review[r]["methods"][tt_g]["early_breadth"] for r in rids],
        vs_tt_facets_eb=[per_review[r]["methods"][ap]["early_breadth"] - per_review[r]["methods"][tt_f]["early_breadth"] for r in rids],
    )
    decision["early_breadth_vs_stage1_ci"] = _paired_ci(
        [per_review[r]["methods"][ap]["early_breadth"] - per_review[r]["methods"][s1]["early_breadth"] for r in rids]
    )
    decision["early_breadth_vs_id_shuffled_ci"] = _paired_ci(
        [per_review[r]["methods"][ap]["early_breadth"] - per_review[r]["methods"][id_sh]["early_breadth"] for r in rids]
    )
    decision["early_breadth_vs_tt_gen_ci"] = _paired_ci(
        [per_review[r]["methods"][ap]["early_breadth"] - per_review[r]["methods"][tt_g]["early_breadth"] for r in rids]
    )
    decision["early_breadth_vs_tt_facets_ci"] = _paired_ci(
        [per_review[r]["methods"][ap]["early_breadth"] - per_review[r]["methods"][tt_f]["early_breadth"] for r in rids]
    )
    decision["primary_vs_id_shuffled_ci"] = _paired_ci(
        [per_review[r]["methods"][ap]["avgK_sub_ge3"] - per_review[r]["methods"][id_sh]["avgK_sub_ge3"] for r in rids]
    )
    decision["early_breadth_up_count"] = int(
        sum(
            1
            for r in rids
            if per_review[r]["methods"][ap]["early_breadth"] > per_review[r]["methods"][s1]["early_breadth"] + 1e-9
        )
    )
    return {"n_reviews": len(rids), "review_ids": rids, "decision": decision, "methods": macro}


def cmd_evaluate(args: argparse.Namespace) -> None:
    bdir = args.benchmark_dir
    manifest = load_benchmark_manifest(bdir / "manifest.json")
    reviews = _select_split_reviews(manifest, args.split, args.unlock_test)
    paths = _default_paths(bdir, args.split)

    scores_dir = args.scores_dir or paths["scores_dir"]
    honest_tags_dir = args.honest_tags_dir or paths["honest_tags_dir"]
    published_tags_dir = args.published_tags_dir or paths["published_tags_dir"]
    clinical_tables_dir = args.clinical_tables_dir or paths["clinical_tables_dir"]
    rankings_gz = args.rankings_gz or paths["rankings_gz"]
    lock_manifest_path = args.lock_manifest or paths["lock_manifest"]
    output_json = args.output_json or paths["output_json"]

    lock = json.loads(lock_manifest_path.read_text(encoding="utf-8"))
    _verify_lock_hashes(bdir, lock, paths, args)

    with gzip.open(rankings_gz, "rt", encoding="utf-8") as fh:
        rank_blob = json.load(fh)
    frozen_rankings = rank_blob["rankings"]
    n_seeds = int(rank_blob["n_seeds"])
    seed_start = int(rank_blob["seed_start"])
    bcap = int(rank_blob["budget_cap"])
    seeds = list(range(seed_start, seed_start + n_seeds))

    records = json.loads(args.records_cache.read_text(encoding="utf-8"))
    fmc = json.loads((bdir / "facet_match_coding.json").read_text(encoding="utf-8"))["reviews"]

    per_review: Dict[str, dict] = {}
    t0_all = time.time()

    for rev in reviews:
        rid = rev["review_id"]
        pool = load_pool_pmids(bdir / rev["pool_pmids_file"])
        n = len(pool)
        pmid_to_idx = {p: i for i, p in enumerate(pool)}

        with gzip.open(scores_dir / f"{rid}.scores.json.gz", "rt", encoding="utf-8") as fh:
            sc_blob = json.load(fh)
        sc_map = sc_blob["scores"]
        s1 = np.array([float(sc_map[p]) for p in pool], dtype=float)
        plaus_ratio = _plausibility_ratio(s1, top_m=120)

        # Memorization audit joined here (never before!)
        mem_raw = sc_blob.get("memorization_raw")
        mem_truth = None
        if isinstance(mem_raw, dict):
            mt = score_memorization_against_truth(mem_raw.get("recalled_trials", []), rev)
            mem_truth = dict(familiar_with_review=bool(mem_raw.get("familiar_with_review", False)), **mt)
        elif isinstance(sc_blob.get("memorization_truth"), dict):
            mem_truth = sc_blob["memorization_truth"]

        pos_set = {str(p) for tr in rev["trials"] if tr["in_pubmed_pool"] for p in tr["in_pool_pmids"]}
        y_true = np.array([1 if p in pos_set else 0 for p in pool], dtype=int)
        pos_idx = np.where(y_true == 1)[0]
        neg_idx = np.where(y_true == 0)[0]

        M_honest, honest_facets, _ = _load_tag_matrix(honest_tags_dir / f"{rid}.declared_tags.json.gz", pool)
        M_pub, pub_facets, _ = _load_tag_matrix(published_tags_dir / f"{rid}.declared_tags.json.gz", pool)
        pub_fids = [str(f["id"]) for f in pub_facets]
        M_correct = build_correct_tags_mask(rev, pool, M_pub, pub_fids)

        # Measure LLM published-tag accuracy on relevant papers (diagnostic)
        rel_tag_exact = []
        for idx in pos_idx:
            if M_correct[:, idx].sum() > 0:
                rel_tag_exact.append(float(np.array_equal(M_pub[:, idx] > 0.5, M_correct[:, idx] > 0.5)))
        llm_pub_rel_acc = float(np.mean(rel_tag_exact)) if rel_tag_exact else float("nan")

        doc_mat, _, _, M_honest_lex, _ = _compute_tfidf_views(rev, pool, records, honest_facets)

        seed_evals: Dict[str, List[dict]] = {}

        # 1. Evaluate EVERY frozen zero-label static ranking from rankings_gz
        for mname, seed_pmid_lists in frozen_rankings[rid].items():
            evals_m = []
            for pmid_list in seed_pmid_lists:
                ord_idx = [pmid_to_idx[p] for p in pmid_list]
                evals_m.append(_eval_order_full(rev, pool, ord_idx))
            seed_evals[mname] = evals_m

        # 2. Label-dependent upper bound (`correct_tags_bound`) + interactive secondary arms
        for sd in seeds:
            rng = np.random.default_rng(sd)
            s1_j = s1 + rng.uniform(0.0, 1e-5, size=n)

            ord_cb = _pad_to_cap(
                declared_aperture_direct_ru(
                    M_correct, s1, concavity="holder", target_mode="equal",
                    min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd,
                ),
                s1_j,
                bcap,
            )
            seed_evals.setdefault("declared_aperture_correct_tags_bound", []).append(_eval_order_full(rev, pool, ord_cb))

            ord_cb_tt = _pad_to_cap(
                declared_turn_taking(
                    M_correct, s1, include_general_turn=True,
                    min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd,
                ),
                s1_j,
                bcap,
            )
            seed_evals.setdefault("declared_turn_taking_correct_tags_bound", []).append(_eval_order_full(rev, pool, ord_cb_tt))

            # Secondary interactive strong-LLM click-yield Aperture
            ord_cy = _pad_to_cap(
                _click_yield_aperture(M_honest, s1, y_true, min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd),
                s1_j,
                bcap,
            )
            seed_evals.setdefault("click_yield_aperture_honest", []).append(_eval_order_full(rev, pool, ord_cy))

            # Secondary interactive weak TF-IDF (fair 20 random starts: 1 rel + 5 irrel, seeds excluded!)
            s_rng = np.random.default_rng(7000 + sd)
            rel_pick = int(s_rng.choice(pos_idx, size=1, replace=False)[0])
            neg_picks = [int(i) for i in s_rng.choice(neg_idx, size=min(5, neg_idx.size), replace=False)]
            start_idxs = [rel_pick] + neg_picks
            start_pmids = [pool[i] for i in start_idxs]

            ord_at_g = _active_tfidf_fair_start(
                doc_mat, y_true, M_honest_lex, start_idxs, use_aperture=False, budget_limit=bcap, seed=sd
            )
            ord_at_a = _active_tfidf_fair_start(
                doc_mat, y_true, M_honest_lex, start_idxs, use_aperture=True, budget_limit=bcap, seed=sd
            )
            seed_evals.setdefault("active_tfidf_greedy", []).append(
                _eval_order_full(rev, pool, ord_at_g, seed_pmids=start_pmids)
            )
            seed_evals.setdefault("active_tfidf_aperture", []).append(
                _eval_order_full(rev, pool, ord_at_a, seed_pmids=start_pmids)
            )

        # 3. Exploratory Blind Active DSSD Arm (zero say in Go/No-Go, per Sam's choice)
        if lock.get("with_blind_dssd", False):
            cf = clinical_tables_dir / f"{rid}.clinical.json.gz"
            with gzip.open(cf, "rt", encoding="utf-8") as fh:
                raw_rows = json.load(fh)["rows"]
            clin_df = canonicalize_clinical_table([raw_rows.get(p, {}) for p in pool])
            rec_list = [records.get(p, {"title": "", "abstract": ""}) for p in pool]
            rng_init = np.random.default_rng(seed_start)
            s1_init = s1 + rng_init.uniform(0.0, 1e-6, size=n)
            m_plaus = min(n, 120)
            plaus_idx = np.argsort(-s1_init)[:m_plaus]
            soft_table = soft_transformer_wordify(
                rec_list, df_hard=clin_df, plausible_indices=plaus_idx, encoder=TfidfSvdEncoder()
            )
            texts = [f"{r.get('title', '')}. {r.get('abstract', '')}" for r in rec_list]
            X_tfidf_sp = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), stop_words="english").fit_transform(texts)
            X_attr = pd.get_dummies(clin_df, dummy_na=False).to_numpy(dtype=np.float32)
            X_joint = sparse.hstack([X_tfidf_sp, sparse.csr_matrix(0.35 * X_attr)], format="csr") if X_attr.shape[1] > 0 else X_tfidf_sp.tocsr()

            for sd in seeds:
                rng = np.random.default_rng(sd)
                s1_j = s1 + rng.uniform(0.0, 1e-5, size=n)
                for strat in ("active_greedy", "active_pysubgroup_dssd"):
                    a_ord, _ = active_dssd_screen(
                        clin_df, X_joint, s1, y_true, strategy=strat, k_subgroups=6,
                        refresh_every=10, plausible_top_m=m_plaus, budget_limit=bcap, seed=sd,
                    )
                    seed_evals.setdefault(strat, []).append(_eval_order_full(rev, pool, _pad_to_cap(a_ord, s1_j, bcap)))
                ea_ord, _ = active_evidence_aperture_screen(
                    soft_table, X_joint, s1, y_true, lens=default_clinical_lens(),
                    concavity="holder", target_mode="tempered", ranking_mode="direct_ru",
                    k_subgroups=6, refresh_every=10, plausible_top_m=m_plaus, budget_limit=bcap, seed=sd,
                )
                seed_evals.setdefault("active_ea_soft_holder", []).append(
                    _eval_order_full(rev, pool, _pad_to_cap(ea_ord, s1_j, bcap))
                )

        axis = rev["primary_subgroup_axis"]
        ax_meta = rev["subgroup_axes"][axis]
        per_review[rid] = {
            "review_id": rid,
            "eval_split": rev["eval_split"],
            "temporal_split": rev["temporal_split"],
            "primary_axis": axis,
            "pre_specified": bool(ax_meta.get("pre_specified", False)),
            "rebal_headroom_70": round(_rebalancing_headroom_at_70(rev), 4),
            "facet_match": bool(fmc[rid]["facet_match"]),
            "facet_match_strength": str(fmc[rid]["match_strength"]),
            "llm_published_tag_exact_acc_on_rel": round(llm_pub_rel_acc, 4) if not np.isnan(llm_pub_rel_acc) else None,
            "memorization_truth": mem_truth,
            "n_pool": n,
            "n_passes_completed": lock["review_meta"][rid]["n_passes_completed"],
            "methods": {m: _agg_evals(evs) for m, evs in seed_evals.items()},
        }
        print(
            f"  [evaluate] {rid} | S1={per_review[rid]['methods']['stage1_alone']['avgK_sub_ge3']:.1%} "
            f"Ap={per_review[rid]['methods']['declared_aperture_holder']['avgK_sub_ge3']:.1%} "
            f"| EB: S1={per_review[rid]['methods']['stage1_alone']['early_breadth']:.1%} "
            f"Ap={per_review[rid]['methods']['declared_aperture_holder']['early_breadth']:.1%} "
            f"(match={per_review[rid]['facet_match']}, headroom={per_review[rid]['rebal_headroom_70']:.1%})",
            flush=True,
        )

    rids_all = [r["review_id"] for r in reviews]
    method_names = list(per_review[rids_all[0]]["methods"].keys())

    # Named Pre-Registered Subsets & Moderator Splits
    subset_defs = {
        "all": rids_all,
        "test_2026_untouched": [r for r in rids_all if per_review[r]["eval_split"] == "test_2026_untouched"],
        "pre_specified": [r for r in rids_all if per_review[r]["pre_specified"]],
        "rebal_ge_8pts": [r for r in rids_all if per_review[r]["rebal_headroom_70"] >= 0.08],
        "facet_match_true": [r for r in rids_all if per_review[r]["facet_match"]],
        "facet_match_false": [r for r in rids_all if not per_review[r]["facet_match"]],
        "mem_unfamiliar": [
            r for r in rids_all
            if not (per_review[r].get("memorization_truth") or {}).get("familiar_with_review", False)
        ],
    }
    subsets = {sname: _summarize_subset(per_review, srids, method_names) for sname, srids in subset_defs.items()}

    report = {
        "split": args.split,
        "evaluated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0_all, 1),
        "lock_manifest_path": str(lock_manifest_path),
        "lock_manifest_sha256": _sha256_file(lock_manifest_path),
        "rankings_gz_sha256": lock["artifact_sha256"]["rankings_gz"],
        "n_seeds": n_seeds,
        "subsets": subsets,
        "per_review": per_review,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Pretty console summary
    s_all = subsets["all"]
    dec = s_all["decision"]
    print(f"\n================ LOCKED PROTOCOL REPORT: {args.split} (N={len(rids_all)}, {n_seeds} seeds) ================")
    print(
        f"{'Method':<42} | {'AvgK Sub':>8} | {'dSub vs ref [95% CI]':>21} | {'AvgK Tri':>8} | {'EarlyBr':>7} | {'dEB vs ref [95% CI]':>21} | {'aNDCG>=3':>8}"
    )
    print("-" * 130)
    for m in method_names:
        row = s_all["methods"][m]
        ds = row["diff_sub_vs_ref"]
        de = row["diff_eb_vs_ref"]
        print(
            f"{m:<42} | {row['avgK_sub_ge3']:>7.1%} | {ds[0]*100:+5.1f} [{ds[1]*100:+5.1f},{ds[2]*100:+5.1f}] | "
            f"{row['avgK_trial_rec']:>7.1%} | {row['early_breadth']:>6.1%} | "
            f"{de[0]*100:+5.1f} [{de[1]*100:+5.1f},{de[2]*100:+5.1f}] | {row['rU_aNDCG_ge3_100']:>8.4f}"
        )
    print("-" * 130)
    print(f"LOCKED 3-OUTCOME VERDICT ({args.split}): {dec['outcome'].upper()}")
    print(f"  Primary (Ap - S1)      : {dec['primary_ci'][0]*100:+.2f} pts [{dec['primary_ci'][1]*100:+.2f}, {dec['primary_ci'][2]*100:+.2f}]")
    print(f"  Safeguard Trial Recall : {dec['trial_recall_ci'][0]*100:+.2f} pts [{dec['trial_recall_ci'][1]*100:+.2f}, {dec['trial_recall_ci'][2]*100:+.2f}]")
    print(f"  Early Breadth (Ap - S1): {dec['early_breadth_vs_stage1_ci'][0]*100:+.2f} pts [{dec['early_breadth_vs_stage1_ci'][1]*100:+.2f}, {dec['early_breadth_vs_stage1_ci'][2]*100:+.2f}] (up in {dec['early_breadth_up_count']}/{len(rids_all)})")
    print(f"  Early Breadth vs ID-Sh : {dec['early_breadth_vs_id_shuffled_ci'][0]*100:+.2f} pts [{dec['early_breadth_vs_id_shuffled_ci'][1]*100:+.2f}, {dec['early_breadth_vs_id_shuffled_ci'][2]*100:+.2f}]")
    print(f"  Recommend Aperture over Turn-Taking?: {dec['recommend_aperture_over_turn_taking']}")
    print(f"Saved report -> {output_json}")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Locked Protocol Runner (Dev-6 & Test-25).")
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--split", choices=["dev_6_probed", "test_25"], default="dev_6_probed")
        p.add_argument("--unlock-test", action="store_true", help="Required explicit unlock for --split test_25.")
        p.add_argument("--benchmark-dir", type=pathlib.Path, default=pathlib.Path("benchmarks/ccby_v1"))
        p.add_argument("--records-cache", type=pathlib.Path, default=pathlib.Path("data/ccby_v1_cache/pubmed_records.json"))
        p.add_argument("--scores-dir", type=pathlib.Path, default=None)

    p_score = sub.add_parser("score", help="Pass-by-pass Stage-1 LLM scoring (zero labels).")
    _add_common(p_score)
    p_score.add_argument("--ckpt-dir", type=pathlib.Path, default=None)
    p_score.add_argument("--provider", choices=["gemini", "openai", "ollama"], default="gemini")
    p_score.add_argument("--model", default="gemini-3.5-flash-lite")
    p_score.add_argument("--n-passes", type=int, default=3)
    p_score.add_argument("--pass-indices", type=int, nargs="*", default=None, help="Optional subset of 0-based pass indices (e.g. 0, or 1 2).")
    p_score.add_argument("--batch-size", type=int, default=50)
    p_score.add_argument("--workers", type=int, default=2)
    p_score.add_argument("--rpm", type=float, default=12.0)
    p_score.add_argument("--max-abstract-chars", type=int, default=0)
    p_score.add_argument("--skip-mem-probe", action="store_true")
    p_score.add_argument("--review-ids", nargs="*", default=None)

    p_tag = sub.add_parser("tag", help="Local MLX facet tagging + exploratory blind clinical propositionalization (zero labels).")
    _add_common(p_tag)
    p_tag.add_argument("--mlx-model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    p_tag.add_argument("--min-passes", type=int, default=3)
    p_tag.add_argument("--top-m", type=int, default=200)
    p_tag.add_argument("--batch-size", type=int, default=10)
    p_tag.add_argument("--records-per-prompt", type=int, default=6)
    p_tag.add_argument("--honest-tags-dir", type=pathlib.Path, default=None)
    p_tag.add_argument("--published-tags-dir", type=pathlib.Path, default=None)
    p_tag.add_argument("--clinical-tables-dir", type=pathlib.Path, default=None)
    p_tag.add_argument("--with-blind-dssd", action=argparse.BooleanOptionalAction, default=True)
    p_tag.add_argument("--review-ids", nargs="*", default=None)

    p_rank = sub.add_parser("rank", help="Build all static zero-label 20-seed rankings + cryptographic lock manifest.")
    _add_common(p_rank)
    p_rank.add_argument("--mlx-model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    p_rank.add_argument("--honest-tags-dir", type=pathlib.Path, default=None)
    p_rank.add_argument("--published-tags-dir", type=pathlib.Path, default=None)
    p_rank.add_argument("--clinical-tables-dir", type=pathlib.Path, default=None)
    p_rank.add_argument("--hf-cache-dir", type=pathlib.Path, default=pathlib.Path("data/hf_cache"))
    p_rank.add_argument("--embed-cache-dir", type=pathlib.Path, default=pathlib.Path("data/medcpt_embed_cache"))
    p_rank.add_argument("--n-seeds", type=int, default=20)
    p_rank.add_argument("--seed-start", type=int, default=42)
    p_rank.add_argument("--budget-cap", type=int, default=105)
    p_rank.add_argument("--with-blind-dssd", action=argparse.BooleanOptionalAction, default=True)
    p_rank.add_argument("--rankings-gz", type=pathlib.Path, default=None)
    p_rank.add_argument("--lock-manifest", type=pathlib.Path, default=None)

    p_eval = sub.add_parser("evaluate", help="Verify lock hashes and join labels ONCE to compute final report & verdict.")
    _add_common(p_eval)
    p_eval.add_argument("--honest-tags-dir", type=pathlib.Path, default=None)
    p_eval.add_argument("--published-tags-dir", type=pathlib.Path, default=None)
    p_eval.add_argument("--clinical-tables-dir", type=pathlib.Path, default=None)
    p_eval.add_argument("--rankings-gz", type=pathlib.Path, default=None)
    p_eval.add_argument("--lock-manifest", type=pathlib.Path, default=None)
    p_eval.add_argument("--output-json", type=pathlib.Path, default=None)

    args = parser.parse_args()
    if args.command == "score":
        cmd_score(args)
    elif args.command == "tag":
        cmd_tag(args)
    elif args.command == "rank":
        cmd_rank(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
