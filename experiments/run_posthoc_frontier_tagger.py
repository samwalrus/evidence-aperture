"""Post-Hoc Mechanistic Extension (Item 8): Non-Oracle Stronger-Tagger Audit on Test-25.

Strictly post-hoc and read-only against locked Test-25 scores/manifests (`paper/POSTHOC_TAGGER_PROTOCOL.md`).
Tags all top-200 Stage-1 records (relevant and irrelevant identically) using the exact locked
`BATCH_DECLARED_TAG_PROMPT` with:
  1. `gemini-3.5-flash` (frontier cloud tagger via Gemini REST API)
  2. `mlx-community/Qwen2.5-7B-Instruct-4bit` (distinct non-Gemini, non-Llama local MLX family)

Evaluates identical 20-seed rankings (seeds 42..61) for both `honest` and `published` facets
against `stage1_alone`, `turn_taking_plus_gen`, calibrated `xQuAD`, `id_shuffled`, and `any_tag`,
and saves results to `paper/posthoc_tagger_results.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import math
import os
import pathlib
import re
import statistics
import sys
import threading
import time
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

from evidence_aperture.benchmark import (  # noqa: E402
    evaluate_benchmark_order,
    evaluate_early_breadth,
    evaluate_trial_utility_curves,
    load_benchmark_manifest,
    load_pool_pmids,
)
from evidence_aperture.dssd import (  # noqa: E402
    build_any_tag_mask,
    declared_aperture_direct_ru,
    declared_turn_taking,
    declared_xquad,
    shuffle_facet_identity_within_bands,
)
from run_llm_ranker import ContentBlockedError, _load_dotenv_if_present, call_llm_json  # noqa: E402
from run_local_llm_propositionalize import (  # noqa: E402
    BATCH_DECLARED_TAG_PROMPT,
    run_tag_declared,
)
from run_locked_protocol import _ensure_published_facets_spec, _plausibility_ratio  # noqa: E402

BDIR = REPO / "benchmarks" / "ccby_v1"
CACHE_FILE = REPO / "data" / "ccby_v1_cache" / "pubmed_records.json"
SCORES_DIR = BDIR / "test25_gemini35_flash_lite_3pass_scores"


class _RateLimiter:
    def __init__(self, rpm: float) -> None:
        self.interval = 60.0 / max(rpm, 1.0)
        self.lock = threading.Lock()
        self.next_ok = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            if now < self.next_ok:
                time.sleep(self.next_ok - now)
                now = time.monotonic()
            self.next_ok = now + self.interval


def _tag_group_gemini(
    model: str,
    rev_title: str,
    facets_block: str,
    valid_set: set[str],
    grp: List[str],
    recs: Dict[str, dict],
    limiter: _RateLimiter,
) -> Dict[str, List[str]]:
    """Tag a batch of PMIDs via Gemini JSON API with deterministic step-down fallback."""
    if not grp:
        return {}
    lines = [
        f"PMID:{p} | TITLE:{(recs.get(p, {}).get('title') or '').strip()} | "
        f"ABSTRACT:{(recs.get(p, {}).get('abstract') or '').strip()[:1000]}"
        for p in grp
    ]
    prompt = BATCH_DECLARED_TAG_PROMPT.format(
        rev_title=rev_title,
        facets_block=facets_block,
        n_records=len(grp),
        records_block="\n".join(lines),
    )
    limiter.wait()
    try:
        obj = call_llm_json(
            prompt,
            provider="gemini",
            model=model,
            thinking_budget=0,
        )
    except ContentBlockedError:
        if len(grp) > 5:
            out: Dict[str, List[str]] = {}
            for i in range(0, len(grp), 5):
                out.update(_tag_group_gemini(model, rev_title, facets_block, valid_set, grp[i : i + 5], recs, limiter))
            return out
        if len(grp) > 1:
            out = {}
            for p in grp:
                out.update(_tag_group_gemini(model, rev_title, facets_block, valid_set, [p], recs, limiter))
            return out
        # Isolated single record blocked: title-only retry, else []
        p = grp[0]
        title_line = f"PMID:{p} | TITLE:{(recs.get(p, {}).get('title') or '').strip()} | ABSTRACT:[omitted due to API content filter]"
        p_prompt = BATCH_DECLARED_TAG_PROMPT.format(
            rev_title=rev_title, facets_block=facets_block, n_records=1, records_block=title_line
        )
        limiter.wait()
        try:
            obj = call_llm_json(p_prompt, provider="gemini", model=model, thinking_budget=0)
        except Exception:
            return {p: []}
    except Exception as exc:
        msg = str(exc)
        if any(tok in msg for tok in ("HTTP 403", "HTTP 401", "HTTP 429", "not allowed by policy", "RESOURCE_EXHAUSTED")):
            raise
        if len(grp) > 5:
            out = {}
            for i in range(0, len(grp), 5):
                out.update(_tag_group_gemini(model, rev_title, facets_block, valid_set, grp[i : i + 5], recs, limiter))
            return out
        if len(grp) > 1:
            out = {}
            for p in grp:
                out.update(_tag_group_gemini(model, rev_title, facets_block, valid_set, [p], recs, limiter))
            return out
        print(f"  [warn] Single-record Gemini tag error on {grp[0]}: {exc}", flush=True)
        return {grp[0]: []}

    grp_set = set(grp)
    found: Dict[str, List[str]] = {}
    if isinstance(obj, dict) and isinstance(obj.get("tags"), list):
        for item in obj["tags"]:
            if not isinstance(item, dict):
                continue
            pid = str(item.get("pmid", "")).strip()
            if pid in grp_set:
                fs = item.get("facets", [])
                found[pid] = [str(x) for x in fs if str(x) in valid_set] if isinstance(fs, list) else []

    missing = [p for p in grp if p not in found]
    if missing:
        if len(missing) < len(grp):
            found.update(_tag_group_gemini(model, rev_title, facets_block, valid_set, missing, recs, limiter))
        elif len(missing) > 1:
            for p in missing:
                found.update(_tag_group_gemini(model, rev_title, facets_block, valid_set, [p], recs, limiter))
        else:
            found[missing[0]] = []
    return found


def run_gemini_tagging(
    model: str,
    reviews: List[dict],
    facets_json: pathlib.Path,
    out_dir: pathlib.Path,
    records: Dict[str, dict],
    *,
    top_m: int = 200,
    rpp: int = 25,
    workers: int = 6,
    rpm: float = 100.0,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fspec = json.loads(facets_json.read_text(encoding="utf-8"))
    by_rev = fspec.get("reviews", fspec)
    fhash = hashlib.sha256(facets_json.read_bytes()).hexdigest()[:12]
    prompt_h = hashlib.sha256(BATCH_DECLARED_TAG_PROMPT.encode()).hexdigest()[:12]
    limiter = _RateLimiter(rpm)

    t_all = time.time()
    for idx, rev in enumerate(reviews, 1):
        rid = rev["review_id"]
        out_file = out_dir / f"{rid}.declared_tags.json.gz"
        pool = load_pool_pmids(BDIR / rev["pool_pmids_file"])
        with gzip.open(SCORES_DIR / f"{rid}.scores.json.gz", "rt", encoding="utf-8") as fh:
            sc_map = json.load(fh)["scores"]
        ordered = sorted(pool, key=lambda p: (-float(sc_map.get(p, 0.0)), p))
        target_pmids = ordered[:top_m]

        if out_file.exists():
            existing = json.loads(gzip.open(out_file, "rt", encoding="utf-8").read())
            if all(p in existing.get("tags", {}) for p in target_pmids):
                print(f"[{idx:2d}/{len(reviews)}] {rid}: cached ({len(target_pmids)}/{len(target_pmids)})", flush=True)
                continue

        f_list = by_rev[rid]["facets"]
        valid_ids = [str(f["id"]) for f in f_list]
        valid_set = set(valid_ids)
        facets_block = "\n".join(f"- {f['id']}: {f['description']}" for f in f_list)

        groups = [target_pmids[i : i + rpp] for i in range(0, len(target_pmids), rpp)]
        tags_map: Dict[str, List[str]] = {}
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(_tag_group_gemini, model, rev["title"], facets_block, valid_set, grp, records, limiter)
                for grp in groups
            ]
            for fut in concurrent.futures.as_completed(futs):
                tags_map.update(fut.result())

        assert len(tags_map) == len(target_pmids), f"{rid}: expected {len(target_pmids)}, got {len(tags_map)}"
        out_tags = {p: tags_map[p] for p in target_pmids}
        with gzip.open(out_file, "wt", encoding="utf-8") as fh:
            json.dump(
                {
                    "review_id": rid,
                    "provider": "gemini",
                    "model": model,
                    "facets_file": str(facets_json.name),
                    "facets_sha256": fhash,
                    "prompt_sha256": prompt_h,
                    "facets": f_list,
                    "n_tagged": len(out_tags),
                    "n_pool": len(pool),
                    "tags": out_tags,
                },
                fh,
            )
        print(
            f"[{idx:2d}/{len(reviews)}] [{model}] {rid}: {len(out_tags)}/{len(target_pmids)} tagged ({time.time()-t0:.1f}s)",
            flush=True,
        )
    print(f"Done Gemini tagging ({model} -> {out_dir.name}) in {time.time()-t_all:.1f}s", flush=True)


def run_mlx_tagging(
    mlx_model: str,
    manifest: dict,
    honest_facets_json: pathlib.Path,
    pub_facets_json: pathlib.Path,
    out_honest: pathlib.Path,
    out_pub: pathlib.Path,
    records: Dict[str, dict],
    *,
    top_m: int = 200,
    batch_size: int = 6,
    rpp: int = 6,
    offline: bool = False,
) -> None:
    os.environ["HF_HOME"] = str(REPO / "data" / "hf_cache")
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
    from mlx_lm import load as mlx_load

    print(f"\nLoading MLX model (offline={offline}): {mlx_model} ...", flush=True)
    model, tok = mlx_load(mlx_model)
    # Blind manifest (strip trials & subgroup counts just like locked protocol)
    blind_revs = []
    for r in manifest["reviews"]:
        blind_revs.append({k: v for k, v in r.items() if k not in ("trials", "subgroup_axes")})
    blind_manifest = {"reviews": blind_revs}

    for fjson, odir in ((honest_facets_json, out_honest), (pub_facets_json, out_pub)):
        run_tag_declared(
            SimpleNamespace(
                benchmark_dir=BDIR,
                scores_dir=SCORES_DIR,
                facets_json=fjson,
                model=mlx_model,
                batch_size=batch_size,
                records_per_prompt=rpp,
                top_m_prop=top_m,
                review_ids=None,
                split="test_25",
                allow_test_split=True,
                out_dir=odir,
            ),
            model,
            tok,
            blind_manifest,
            records,
        )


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


def _paired_stats(a: List[float], b: List[float], n_boot: int = 10000, seed: int = 2026) -> dict:
    d = (np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) * 100.0
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = sd / math.sqrt(n)
    tc = float(stats.t.ppf(0.975, df=n - 1))
    nz = d[np.abs(d) > 1e-12]
    wp = float(stats.wilcoxon(nz, alternative="two-sided").pvalue) if nz.size > 0 else 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = d[idx].mean(axis=1)
    return {
        "mean": round(mean, 2),
        "t_ci": [round(mean - tc * se, 2), round(mean + tc * se, 2)],
        "boot_ci": [round(float(np.percentile(bm, 2.5)), 2), round(float(np.percentile(bm, 97.5)), 2)],
        "wilcoxon_p": round(wp, 4),
    }


def evaluate_tagger_suite(
    reviews: List[dict],
    t25_locked: dict,
    tagger_dirs: Dict[str, Tuple[pathlib.Path, pathlib.Path]],
) -> dict:
    seeds = list(range(42, 62))
    bcap = 105
    rids = [r["review_id"] for r in reviews]
    s1_sub = [t25_locked["per_review"][r]["methods"]["stage1_alone"]["avgK_sub_ge3"] for r in rids]
    s1_tr = [t25_locked["per_review"][r]["methods"]["stage1_alone"]["avgK_trial_rec"] for r in rids]
    s1_eb = [t25_locked["per_review"][r]["methods"]["stage1_alone"]["early_breadth"] for r in rids]

    results: Dict[str, dict] = {}
    for tname, (hon_dir, pub_dir) in tagger_dirs.items():
        if not hon_dir.exists() or not pub_dir.exists():
            continue
        t_out: Dict[str, dict] = {}
        for fkind, fdir in (("honest", hon_dir), ("published", pub_dir)):
            arms = ("aperture_holder", "turn_taking_plus_gen", "xquad", "id_shuffled", "any_tag")
            per_rev = {a: {"sub": [], "tr": [], "eb": [], "andcg3": []} for a in arms}
            pub_exact_accs: List[float] = []
            rel_tagged_fracs, irrel_tagged_fracs = [], []
            rel_multi_fracs, irrel_multi_fracs = [], []
            per_rev_detail: Dict[str, dict] = {}

            for rev in reviews:
                rid = rev["review_id"]
                pool = load_pool_pmids(BDIR / rev["pool_pmids_file"])
                n = len(pool)
                pmid_to_idx = {p: i for i, p in enumerate(pool)}
                sc_obj = json.loads(gzip.open(SCORES_DIR / f"{rid}.scores.json.gz", "rt").read())
                s1 = np.array([float(sc_obj["scores"][p]) for p in pool], dtype=float)
                plaus_ratio = _plausibility_ratio(s1, top_m=120)

                tobj = json.loads(gzip.open(fdir / f"{rid}.declared_tags.json.gz", "rt").read())
                fids = [str(f["id"]) for f in tobj["facets"]]
                M = np.zeros((len(fids), n), dtype=float)
                for p, flist in tobj["tags"].items():
                    if p in pmid_to_idx:
                        col = pmid_to_idx[p]
                        fset = set(str(x) for x in flist)
                        for ri, fid in enumerate(fids):
                            if fid in fset:
                                M[ri, col] = 1.0
                M_any = build_any_tag_mask(M)

                # Tag density & exact accuracy on relevant papers inside top-200
                top200 = list(np.argsort(-s1)[: min(n, 200)])
                axis = rev["primary_subgroup_axis"]
                rel_truth: Dict[int, set[str]] = {}
                for tr in rev["trials"]:
                    if tr.get("in_pubmed_pool"):
                        g = str(tr["subgroups"][axis])
                        for p in tr.get("in_pool_pmids", []):
                            if str(p) in pmid_to_idx:
                                rel_truth.setdefault(pmid_to_idx[str(p)], set()).add(g)
                t200_rel = [c for c in top200 if c in rel_truth]
                t200_irrel = [c for c in top200 if c not in rel_truth]
                if t200_rel and t200_irrel:
                    cr = M[:, t200_rel].sum(axis=0)
                    ci = M[:, t200_irrel].sum(axis=0)
                    rel_tagged_fracs.append(float(np.mean(cr > 0)))
                    irrel_tagged_fracs.append(float(np.mean(ci > 0)))
                    rel_multi_fracs.append(float(np.mean(cr > 1)))
                    irrel_multi_fracs.append(float(np.mean(ci > 1)))
                rev_acc = None
                if fkind == "published" and t200_rel:
                    hits = 0
                    for c in t200_rel:
                        pred_set = {fids[r_i] for r_i in range(len(fids)) if M[r_i, c] >= 0.5}
                        if pred_set == rel_truth[c]:
                            hits += 1
                    rev_acc = hits / len(t200_rel)
                    pub_exact_accs.append(rev_acc)

                s_acc = {a: {"sub": [], "tr": [], "eb": [], "andcg3": []} for a in arms}
                for sd in seeds:
                    rng = np.random.default_rng(sd)
                    s1_j = s1 + rng.uniform(0.0, 1e-5, size=n)
                    M_idsh = shuffle_facet_identity_within_bands(M, s1, band_width=5.0, seed=sd)
                    ords = {
                        "aperture_holder": declared_aperture_direct_ru(M, s1, concavity="holder", target_mode="equal", min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd),
                        "turn_taking_plus_gen": declared_turn_taking(M, s1, include_general_turn=True, min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd),
                        "xquad": declared_xquad(M, s1, lam=0.5, coverage_decay=0.5, budget_limit=bcap, seed=sd),
                        "id_shuffled": declared_aperture_direct_ru(M_idsh, s1, concavity="holder", target_mode="equal", min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd),
                        "any_tag": declared_aperture_direct_ru(M_any, s1, concavity="holder", target_mode="equal", min_score_ratio=plaus_ratio, budget_limit=bcap, seed=sd),
                    }
                    for aname, idxs in ords.items():
                        ev = _eval_indices(rev, pool, _pad_to_cap(idxs, s1_j, bcap))
                        for met in ("sub", "tr", "eb", "andcg3"):
                            s_acc[aname][met].append(ev[met])
                per_rev_detail[rid] = {
                    "pub_exact_acc": round(rev_acc, 4) if rev_acc is not None else None,
                    "aperture_sub": round(float(np.mean(s_acc["aperture_holder"]["sub"])), 4),
                    "aperture_eb": round(float(np.mean(s_acc["aperture_holder"]["eb"])), 4),
                    "tt_sub": round(float(np.mean(s_acc["turn_taking_plus_gen"]["sub"])), 4),
                    "s1_sub": round(t25_locked["per_review"][rid]["methods"]["stage1_alone"]["avgK_sub_ge3"], 4),
                }
                for aname in arms:
                    for met in ("sub", "tr", "eb", "andcg3"):
                        per_rev[aname][met].append(float(np.mean(s_acc[aname][met])))

            arm_summary = {}
            for aname in arms:
                arm_summary[aname] = {
                    "sub_mean": round(float(np.mean(per_rev[aname]["sub"]) * 100.0), 2),
                    "tr_mean": round(float(np.mean(per_rev[aname]["tr"]) * 100.0), 2),
                    "eb_mean": round(float(np.mean(per_rev[aname]["eb"]) * 100.0), 2),
                    "andcg3_mean": round(float(np.mean(per_rev[aname]["andcg3"])), 4),
                    "diff_sub_vs_s1": _paired_stats(per_rev[aname]["sub"], s1_sub),
                    "diff_tr_vs_s1": _paired_stats(per_rev[aname]["tr"], s1_tr),
                    "diff_eb_vs_s1": _paired_stats(per_rev[aname]["eb"], s1_eb),
                }
            contrasts = {
                "ap_vs_idsh_sub": _paired_stats(per_rev["aperture_holder"]["sub"], per_rev["id_shuffled"]["sub"]),
                "ap_vs_idsh_eb": _paired_stats(per_rev["aperture_holder"]["eb"], per_rev["id_shuffled"]["eb"]),
                "ap_vs_any_sub": _paired_stats(per_rev["aperture_holder"]["sub"], per_rev["any_tag"]["sub"]),
                "ap_vs_any_eb": _paired_stats(per_rev["aperture_holder"]["eb"], per_rev["any_tag"]["eb"]),
                "ap_vs_tt_sub": _paired_stats(per_rev["aperture_holder"]["sub"], per_rev["turn_taking_plus_gen"]["sub"]),
                "ap_vs_tt_eb": _paired_stats(per_rev["aperture_holder"]["eb"], per_rev["turn_taking_plus_gen"]["eb"]),
            }
            diag = {
                "rel_tagged_frac": round(float(np.mean(rel_tagged_fracs)), 4),
                "irrel_tagged_frac": round(float(np.mean(irrel_tagged_fracs)), 4),
                "rel_multi_frac": round(float(np.mean(rel_multi_fracs)), 4),
                "irrel_multi_frac": round(float(np.mean(irrel_multi_fracs)), 4),
            }
            if pub_exact_accs:
                diag["pub_exact_acc_mean"] = round(float(np.mean(pub_exact_accs) * 100.0), 2)
                diag["pub_exact_acc_median"] = round(float(np.median(pub_exact_accs) * 100.0), 2)
                diag["pub_exact_acc_min"] = round(float(np.min(pub_exact_accs) * 100.0), 2)
                diag["pub_exact_acc_max"] = round(float(np.max(pub_exact_accs) * 100.0), 2)
                # Spearman & Pearson against published gain
                gains = [(per_rev["aperture_holder"]["sub"][i] - s1_sub[i]) * 100.0 for i in range(len(rids))]
                sr, sp = stats.spearmanr(pub_exact_accs, gains)
                pr, pp = stats.pearsonr(pub_exact_accs, gains)
                diag["spearman_rho"] = round(float(sr), 4)
                diag["spearman_p"] = round(float(sp), 4)
                diag["pearson_r"] = round(float(pr), 4)
                diag["pearson_p"] = round(float(pp), 4)

            t_out[fkind] = {
                "diagnostics": diag,
                "arms": arm_summary,
                "contrasts": contrasts,
                "per_review": per_rev_detail,
            }
        results[tname] = t_out
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-gemini", action="store_true")
    parser.add_argument("--gemini-model", default="gemini-3.5-flash")
    parser.add_argument("--run-qwen", action="store_true")
    parser.add_argument("--qwen-model", default="mlx-community/Qwen2.5-14B-Instruct-4bit")
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--rpp", type=int, default=6)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rpm", type=float, default=100.0)
    args = parser.parse_args()

    _load_dotenv_if_present()
    manifest = load_benchmark_manifest(BDIR / "manifest.json")
    t25_locked = json.loads((BDIR / "test25_locked_protocol_results.json").read_text())
    rids = set(t25_locked["subsets"]["all"]["review_ids"])
    reviews = [r for r in manifest["reviews"] if r["review_id"] in rids]
    records = json.loads(CACHE_FILE.read_text(encoding="utf-8"))

    # Write temporary published-facets JSON identical to locked protocol
    pub_facets_path = _ensure_published_facets_spec(reviews, REPO / "data" / "posthoc_test25_published_facets.json")

    hon_facets_path = BDIR / "honest_declared_facets.json"

    g_hon_dir = BDIR / "posthoc_test25_gemini35_flash_honest_tags"
    g_pub_dir = BDIR / "posthoc_test25_gemini35_flash_published_tags"
    q_slug = "qwen25_14b" if "14B" in args.qwen_model else "qwen25_7b"
    q_hon_dir = BDIR / f"posthoc_test25_{q_slug}_honest_tags"
    q_pub_dir = BDIR / f"posthoc_test25_{q_slug}_published_tags"

    if args.run_gemini:
        run_gemini_tagging(args.gemini_model, reviews, hon_facets_path, g_hon_dir, records, workers=args.workers, rpm=args.rpm)
        run_gemini_tagging(args.gemini_model, reviews, pub_facets_path, g_pub_dir, records, workers=args.workers, rpm=args.rpm)

    if args.run_qwen:
        run_mlx_tagging(
            args.qwen_model, manifest, hon_facets_path, pub_facets_path,
            q_hon_dir, q_pub_dir, records,
            batch_size=args.batch_size, rpp=args.rpp, offline=args.offline,
        )

    if args.evaluate:
        taggers = {
            "llama31_8b_locked": (BDIR / "test25_llama31_8b_honest_tags", BDIR / "test25_llama31_8b_published_tags"),
            "gemini35_flash_posthoc": (g_hon_dir, g_pub_dir),
            f"{q_slug}_posthoc": (q_hon_dir, q_pub_dir),
        }
        res = evaluate_tagger_suite(reviews, t25_locked, taggers)
        out_path = REPO / "paper" / "posthoc_tagger_results.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        # Print crisp summary
        for tname, td in res.items():
            print(f"\n================ {tname} ================")
            for fk in ("honest", "published"):
                d = td[fk]
                dg = d["diagnostics"]
                print(f"  [{fk}] diag={dg}")
                for a, av in d["arms"].items():
                    ds = av["diff_sub_vs_s1"]
                    de = av["diff_eb_vs_s1"]
                    print(f"    {a:24s} Sub={av['sub_mean']:5.2f}% ({ds['mean']:+5.2f} {ds['t_ci']} p={ds['wilcoxon_p']:.4f}) | EB={av['eb_mean']:5.2f}% ({de['mean']:+5.2f} {de['t_ci']} p={de['wilcoxon_p']:.4f})")
                print("    contrasts:", d["contrasts"])


if __name__ == "__main__":
    main()
