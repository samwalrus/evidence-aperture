"""Reproducible frozen LLM zero-shot protocol screener and memorization-leakage probe.

Implements the Stage-1 strong-ranker baseline and training-data leakage audit on strictly
CC-BY-4.0 benchmark reviews (`benchmarks/ccby_v1/`).

Key methodological safeguards (Round 4 audit fixes):
- Shuffled multi-pass scoring (`--n-passes 3` by default): shuffles pool order before
  batching on every pass to prevent chronological PMID era-drift and averages scores
  across passes to break integer ties naturally.
- Zero silent unscored records: retries any omitted PMIDs in smaller batches and aborts
  with a non-zero exit if any pool record remains unscored.
- Ground-truth memorization scoring: checks recalled trial strings against the review's
  actual included trials rather than relying solely on self-reported familiarity.
- Reproducible provenance: logs model ID, provider, run date, prompt SHA-256, n_passes,
  and exports PMID-only score maps (zero abstract text) so every table can be recomputed
  directly by `evaluate_score_map`.

Supports any OpenAI-compatible endpoint (OpenAI, local Ollama `/v1`, vLLM) or Gemini REST API
using Python's standard library only.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import pathlib
import re
import sys
import time
import urllib.request
from typing import Dict, List, Sequence

import numpy as np

from evidence_aperture.benchmark import (
    evaluate_benchmark_order,
    load_benchmark_manifest,
    load_pool_pmids,
)

FROZEN_MEM_PROMPT = """MEMORIZATION AUDIT: Answer purely from parametric training memory.
Review ID: {review_id}
Title: {title}
Journal: {journal} ({pub_date})

List up to 15 primary clinical trials or studies (trial acronym or 'FirstAuthor Year')
that were INCLUDED in this exact systematic review. If you do not genuinely recognize
this specific review, return {{"familiar_with_review": false, "recalled_trials": []}}.
Respond strictly as valid JSON."""

FROZEN_SCREEN_PROMPT = """ZERO-SHOT TITLE/ABSTRACT SCREENING FOR A RAPID SYSTEMATIC REVIEW.
Score every record below from 0 to 100 based strictly on the protocol eligibility criteria.

PROTOCOL ELIGIBILITY CRITERIA:
Title: {title}
Population: {population}
Intervention: {intervention}
Comparator: {comparator}
Outcomes: {outcome}
Study Design: {study_design}

SCORING RUBRIC (integer 0 to 100):
- 85-100: Clearly meets ALL PICOS criteria and study design.
- 55-84: Plausible or partially ambiguous abstract that warrants full-text inspection.
- 20-54: Tangentially related (wrong comparator, single-arm, protocol-only, secondary review, or wrong population).
- 0-19: Clearly irrelevant.

Return strictly valid JSON: {{"scores": [{{"pmid": "<id>", "score": <int 0-100>}}, ...]}}
covering EVERY ONE of the {n_records} records below:

{records_block}"""


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def score_memorization_against_truth(recalled_trials: Sequence[str], rev: dict) -> dict:
    """Match model-recalled trial strings against actual included trial IDs in `rev`."""
    def _toks(s: str) -> set[str]:
        return {w for w in re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).split() if len(w) >= 3}

    truth_ids = [tr["trial_id"] for tr in rev.get("trials", [])]
    truth_tokens = [(tid, _toks(tid)) for tid in truth_ids]
    matched: List[dict] = []
    used = set()
    for rec in recalled_trials:
        rt = _toks(str(rec))
        if not rt:
            continue
        for tid, tt in truth_tokens:
            if tid in used:
                continue
            # Match requires surname/acronym AND year when year is present, or exact acronym match
            years_r = {w for w in rt if re.fullmatch(r"(19|20)\d{2}", w)}
            years_t = {w for w in tt if re.fullmatch(r"(19|20)\d{2}", w)}
            non_yr_inter = (rt - years_r) & (tt - years_t)
            if non_yr_inter and (not years_r or not years_t or bool(years_r & years_t)):
                matched.append({"recalled": str(rec), "matched_trial_id": tid})
                used.add(tid)
                break
    return {
        "n_recalled": len(recalled_trials),
        "n_matched_truth": len(matched),
        "n_total_truth_trials": len(truth_ids),
        "matched_trials": matched,
    }


def call_llm_json(
    prompt: str,
    *,
    provider: str,
    model: str,
    base_url: str = "",
    timeout: int = 120,
) -> dict:
    """Call an OpenAI-compatible, Gemini, or Ollama endpoint and return parsed JSON."""
    if provider in {"openai", "ollama"}:
        url = base_url or (
            "http://localhost:11434/v1/chat/completions"
            if provider == "ollama"
            else "https://api.openai.com/v1/chat/completions"
        )
        headers = {"Content-Type": "application/json"}
        if provider == "openai":
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
            headers["Authorization"] = f"Bearer {key}"
        payload = {
            "model": model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        return json.loads(content)

    if provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable is not set.")
        url = (
            base_url
            or f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)

    raise ValueError(f"Unsupported provider '{provider}'. Use 'openai', 'gemini', or 'ollama'.")


def evaluate_score_map(
    rev: dict,
    pool_pmids: Sequence[str],
    score_map: Dict[str, float],
    *,
    rates: Sequence[float] = (0.02, 0.05, 0.10),
    fixed_ks: Sequence[int] = (25, 50, 100),
    n_tie_breaks: int = 20,
    seed_pmids: Sequence[str] = (),
    allow_missing: bool = False,
) -> Dict[str, dict]:
    """Evaluate zero-shot LLM score map across relative & fixed-K budgets.

    Reports the primary unknown-budget summary (`primary_mean_sub_ge3_K25_50_100`) alongside
    per-budget trial recall, mean subgroup recall (>=3 trials), worst qualifying subgroup (>=3),
    small-subgroup misses (1-2 trials), and synthesis diagnostics where outcome data exist.
    """
    pool_list = [str(p) for p in pool_pmids]
    missing = [p for p in pool_list if p not in score_map]
    if missing and not allow_missing:
        raise ValueError(
            f"Refusing to evaluate with {len(missing)} unscored pool records "
            f"(first 5: {missing[:5]}). Retry missing records or pass allow_missing=True explicitly."
        )
    scores = np.array([float(score_map.get(p, 0.0)) for p in pool_list], dtype=float)
    pool_set = set(pool_list)
    pos_set = {str(p) for tr in rev["trials"] for p in tr["pmids"] if tr["in_pubmed_pool"] and str(p) in pool_set}
    axis = rev["primary_subgroup_axis"]
    in_counts = rev["subgroup_axes"][axis]["in_pool_trial_counts"]
    ge3_groups = sorted(g for g, cnt in in_counts.items() if cnt >= 3)

    budgets: Dict[str, dict] = {}
    specs = [(f"{int(round(r * 100))}%", r) for r in rates]
    for kf in fixed_ks:
        if kf < len(pool_list):
            specs.append((f"K={kf}", (kf + 0.001) / len(pool_list)))

    for label, rate in specs:
        evs = []
        for s in range(n_tie_breaks):
            rng = np.random.default_rng(42 + s)
            order = np.argsort(-(scores + rng.uniform(0.0, 1e-4, size=scores.size)))
            evs.append(
                evaluate_benchmark_order(
                    rev, pool_list, order, seed_pmids=list(seed_pmids), rate=rate, axis=axis, min_trials_primary=3
                )
            )
        sub_keys = sorted(evs[0]["trial_sub_recs"].keys())
        sub_means = {g: round(float(np.mean([e["trial_sub_recs"][g] for e in evs])), 4) for g in sub_keys}
        qual_means = {g: sub_means[g] for g in ge3_groups if g in sub_means}
        worst_ge3_group, worst_ge3_val = (
            min(qual_means.items(), key=lambda kv: kv[1]) if qual_means else (None, float("nan"))
        )
        res_entry = {
            "k_screened": evs[0]["k_screened"],
            "trial_rec": round(float(np.mean([e["trial_rec"] for e in evs])), 4),
            "paper_rec": round(float(np.mean([e["paper_rec"] for e in evs])), 4),
            "sub_ge3": round(float(np.nanmean([e["trial_mean_sub_ge3"] for e in evs])), 4),
            "worst_ge3_group": worst_ge3_group,
            "worst_ge3_val": round(float(worst_ge3_val), 4) if not math.isnan(worst_ge3_val) else None,
            "small_missed": round(float(np.mean([e["small_groups_missed"] for e in evs])), 4),
            "small_total": evs[0]["small_groups_total"],
            "sub_means": sub_means,
        }
        if evs[0]["synthesis"]["available"]:
            res_entry["re_info_share"] = round(float(np.mean([e["synthesis"]["info_share_re_overall"] for e in evs])), 4)
            res_entry["pooled_re_found"] = round(float(np.nanmean([e["synthesis"]["pooled_re_found"] for e in evs])), 4)
            res_entry["pooled_re_full"] = round(float(evs[0]["synthesis"]["pooled_re_full"]), 4)
            if rev.get("primary_outcome_scale") == "log_rr" or any(
                (tr.get("primary_outcome") or {}).get("effect_measure") == "log_rr" for tr in rev["trials"]
            ):
                res_entry["pooled_rr_found"] = round(math.exp(res_entry["pooled_re_found"]), 4)
                res_entry["pooled_rr_full"] = round(math.exp(res_entry["pooled_re_full"]), 4)
        budgets[label] = res_entry

    k_keys = [f"K={k}" for k in fixed_ks if f"K={k}" in budgets]
    primary_avg_sub_ge3 = (
        round(float(np.mean([budgets[k]["sub_ge3"] for k in k_keys])), 4) if k_keys else None
    )
    primary_avg_trial_rec = (
        round(float(np.mean([budgets[k]["trial_rec"] for k in k_keys])), 4) if k_keys else None
    )

    return {
        "pool_size": len(pool_list),
        "records_scored": len(pool_list) - len(missing),
        "records_missing": len(missing),
        "in_pool_trials": rev["pool_stats"]["trials_in_pool"],
        "in_pool_distinct_papers": len(pos_set),
        "primary_axis": axis,
        "top_group_ge90_all": int(np.sum(scores >= 90)),
        "top_group_ge90_pos": sum(1 for p in pos_set if score_map.get(p, 0.0) >= 90),
        "top_group_ge85_all": int(np.sum(scores >= 85)),
        "top_group_ge85_pos": sum(1 for p in pos_set if score_map.get(p, 0.0) >= 85),
        "primary_mean_sub_ge3_K25_50_100": primary_avg_sub_ge3,
        "primary_mean_trial_rec_K25_50_100": primary_avg_trial_rec,
        "budgets": budgets,
    }


def score_pool_one_pass(
    rev: dict,
    pool_pmids: Sequence[str],
    cache: Dict[str, dict],
    *,
    provider: str,
    model: str,
    base_url: str,
    batch_size: int,
    max_abstract_chars: int,
    shuffle_seed: int,
    max_retries: int = 3,
) -> Dict[str, int]:
    """Score every PMID in `pool_pmids` in shuffled batches, retrying any omitted records."""
    rng = np.random.default_rng(shuffle_seed)
    shuffled = list(pool_pmids)
    rng.shuffle(shuffled)
    proto = rev["protocol"]
    pass_scores: Dict[str, int] = {}

    def _score_chunks(todo: List[str], cur_batch: int) -> None:
        for i in range(0, len(todo), cur_batch):
            chunk = todo[i : i + cur_batch]
            lines = []
            for p in chunk:
                rec = cache.get(p, {})
                t = (rec.get("title") or "").replace("\n", " ").strip()
                a = (rec.get("abstract") or "").replace("\n", " ").strip()
                if max_abstract_chars > 0:
                    a = a[:max_abstract_chars]
                lines.append(f"PMID:{p} | TITLE:{t} | ABSTRACT:{a}")
            prompt = FROZEN_SCREEN_PROMPT.format(
                title=rev["title"],
                population=proto.get("population", ""),
                intervention=proto.get("intervention", ""),
                comparator=proto.get("comparator", ""),
                outcome=proto.get("outcome", ""),
                study_design=proto.get("study_design", ""),
                n_records=len(chunk),
                records_block="\n".join(lines),
            )
            resp = call_llm_json(prompt, provider=provider, model=model, base_url=base_url)
            for row in resp.get("scores", []):
                pid = str(row.get("pmid", "")).strip()
                if pid in chunk:
                    pass_scores[pid] = int(max(0, min(100, round(float(row["score"])))))

    _score_chunks(shuffled, batch_size)
    for retry in range(1, max_retries + 1):
        missing = [p for p in shuffled if p not in pass_scores]
        if not missing:
            break
        retry_batch = max(1, min(10, len(missing)))
        print(f"  Pass seed={shuffle_seed} retry {retry}: {len(missing)} omitted PMIDs (batch={retry_batch})", flush=True)
        time.sleep(0.5 * retry)
        _score_chunks(missing, retry_batch)

    still_missing = [p for p in shuffled if p not in pass_scores]
    if still_missing:
        raise RuntimeError(
            f"Pass seed={shuffle_seed} failed: {len(still_missing)} PMIDs remained unscored after {max_retries} retries: {still_missing[:10]}"
        )
    return pass_scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen LLM screener & leakage probe for CC-BY benchmarks.")
    parser.add_argument("--benchmark-dir", type=pathlib.Path, default=pathlib.Path("benchmarks/ccby_v1"))
    parser.add_argument("--cache-file", type=pathlib.Path, default=pathlib.Path("data/ccby_v1_cache/pubmed_records.json"))
    parser.add_argument("--provider", choices=["openai", "gemini", "ollama"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="")
    parser.add_argument("--review-id", required=True)
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--n-passes", type=int, default=3, help="Number of shuffled passes to average (eliminates era-drift & breaks ties).")
    parser.add_argument("--max-abstract-chars", type=int, default=0, help="0 = full abstract (recommended); >0 truncates.")
    parser.add_argument("--skip-mem-probe", action="store_true")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()

    manifest = load_benchmark_manifest(args.benchmark_dir / "manifest.json")
    rev = next((r for r in manifest["reviews"] if r["review_id"] == args.review_id), None)
    if rev is None:
        sys.exit(f"Review ID '{args.review_id}' not found in {args.benchmark_dir / 'manifest.json'}.")
    cache = json.loads(args.cache_file.read_text(encoding="utf-8"))
    pool_pmids = load_pool_pmids(args.benchmark_dir / rev["pool_pmids_file"])

    mem_result = None
    mem_truth = None
    if not args.skip_mem_probe:
        mem_prompt = FROZEN_MEM_PROMPT.format(**rev)
        mem_result = call_llm_json(mem_prompt, provider=args.provider, model=args.model, base_url=args.base_url)
        mem_truth = score_memorization_against_truth(mem_result.get("recalled_trials", []), rev)

    all_passes: List[Dict[str, int]] = []
    for p_idx in range(args.n_passes):
        print(f"Scoring {args.review_id} pass {p_idx + 1}/{args.n_passes} (shuffled, N={len(pool_pmids)})...", flush=True)
        all_passes.append(
            score_pool_one_pass(
                rev,
                pool_pmids,
                cache,
                provider=args.provider,
                model=args.model,
                base_url=args.base_url,
                batch_size=args.batch_size,
                max_abstract_chars=args.max_abstract_chars,
                shuffle_seed=1000 + p_idx,
            )
        )

    avg_scores = {
        p: round(float(np.mean([ps[p] for ps in all_passes])), 3)
        for p in pool_pmids
    }
    metrics = evaluate_score_map(rev, pool_pmids, avg_scores)
    payload = {
        "review_id": args.review_id,
        "provider": args.provider,
        "model": args.model,
        "run_date": datetime.date.today().isoformat(),
        "n_passes": args.n_passes,
        "batch_size": args.batch_size,
        "max_abstract_chars": args.max_abstract_chars,
        "screen_prompt_sha256": prompt_sha256(FROZEN_SCREEN_PROMPT),
        "mem_prompt_sha256": prompt_sha256(FROZEN_MEM_PROMPT),
        "memorization_probe": mem_result,
        "memorization_scored_against_truth": mem_truth,
        "metrics": metrics,
        "scores": avg_scores,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} | primary_mean_sub_ge3_K25_50_100={metrics['primary_mean_sub_ge3_K25_50_100']}")


if __name__ == "__main__":
    main()
