"""Reproducible frozen LLM zero-shot protocol screener and memorization-leakage probe.

Implements the pre-specified Stage-1 strong-ranker baseline and training-data leakage
audit on strictly CC-BY-4.0 benchmark reviews (`benchmarks/ccby_pilot_v1/` or `benchmarks/ccby_v1/`).

Supports any OpenAI-compatible endpoint (OpenAI, local Ollama `/v1`, vLLM) or Gemini REST API
using Python's standard library only (zero extra dependencies). Logs model ID, prompt SHA-256,
and date alongside all screening scores for full reproducibility.

Usage examples:
  # Local Ollama (no external API key needed)
  python experiments/run_llm_ranker.py --provider ollama --model qwen2.5:14b --review-id PMC13739964

  # Gemini API (reads GEMINI_API_KEY from environment)
  python experiments/run_llm_ranker.py --provider gemini --model gemini-2.5-flash-lite --review-id PMC13739964

  # OpenAI API (reads OPENAI_API_KEY from environment)
  python experiments/run_llm_ranker.py --provider openai --model gpt-4.1-mini --review-id PMC13739964
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import pathlib
import sys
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
Score every record below from 0 to 100 based strictly on the pre-specified protocol criteria.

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
) -> Dict[str, dict]:
    """Evaluate zero-shot LLM score map across relative & fixed-K budgets, plus top-score plateau size."""
    scores = np.array([float(score_map.get(p, 0.0)) for p in pool_pmids], dtype=float)
    pos_set = {p for tr in rev["trials"] for p in tr["pmids"] if tr["in_pubmed_pool"] and p in set(pool_pmids)}
    axis = rev["primary_subgroup_axis"]
    out: Dict[str, dict] = {
        "plateau": {
            "ge90_all": int(np.sum(scores >= 90)),
            "ge90_pos": sum(1 for p in pos_set if score_map.get(p, 0) >= 90),
            "ge85_all": int(np.sum(scores >= 85)),
            "ge85_pos": sum(1 for p in pos_set if score_map.get(p, 0) >= 85),
            "total_in_pool_pos": len(pos_set),
        }
    }
    specs = [(f"{int(round(r * 100))}%", r) for r in rates]
    for kf in fixed_ks:
        if kf < len(pool_pmids):
            specs.append((f"K={kf}", (kf + 0.001) / len(pool_pmids)))
    for label, rate in specs:
        evs = []
        for s in range(n_tie_breaks):
            rng = np.random.default_rng(42 + s)
            order = np.argsort(-(scores + rng.uniform(0.0, 1e-4, size=scores.size)))
            evs.append(evaluate_benchmark_order(rev, pool_pmids, order, seed_pmids=[], rate=rate, axis=axis))
        sub_keys = sorted(evs[0]["trial_sub_recs"].keys())
        sub_means = {g: float(np.mean([e["trial_sub_recs"][g] for e in evs])) for g in sub_keys}
        res_entry = {
            "k_screened": evs[0]["k_screened"],
            "trial_rec": float(np.mean([e["trial_rec"] for e in evs])),
            "paper_rec": float(np.mean([e["paper_rec"] for e in evs])),
            "trial_mean_sub_ge3": float(np.nanmean([e["trial_mean_sub_ge3"] for e in evs])),
            "trial_sub_recs": sub_means,
            "small_groups_missed": float(np.mean([e["small_groups_missed"] for e in evs])),
            "small_groups_total": evs[0]["small_groups_total"],
        }
        if evs[0]["synthesis"]["available"]:
            res_entry["re_info_share"] = float(np.mean([e["synthesis"]["info_share_re_overall"] for e in evs]))
            res_entry["pooled_re_found"] = float(np.nanmean([e["synthesis"]["pooled_re_found"] for e in evs]))
            res_entry["pooled_re_full"] = float(evs[0]["synthesis"]["pooled_re_full"])
        out[label] = res_entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen LLM screener & leakage probe for CC-BY benchmarks.")
    parser.add_argument("--benchmark-dir", type=pathlib.Path, default=pathlib.Path("benchmarks/ccby_v1"))
    parser.add_argument("--cache-file", type=pathlib.Path, default=pathlib.Path("data/ccby_v1_cache/pubmed_records.json"))
    parser.add_argument("--provider", choices=["openai", "gemini", "ollama"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="")
    parser.add_argument("--review-id", required=True)
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--max-abstract-chars", type=int, default=550)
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
    if not args.skip_mem_probe:
        mem_prompt = FROZEN_MEM_PROMPT.format(**rev)
        mem_result = call_llm_json(mem_prompt, provider=args.provider, model=args.model, base_url=args.base_url)

    score_map: Dict[str, int] = {}
    proto = rev["protocol"]
    for i in range(0, len(pool_pmids), args.batch_size):
        chunk = pool_pmids[i : i + args.batch_size]
        lines = []
        for p in chunk:
            rec = cache.get(p, {})
            t = (rec.get("title") or "").replace("\n", " ").strip()
            a = (rec.get("abstract") or "").replace("\n", " ").strip()[: args.max_abstract_chars]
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
        resp = call_llm_json(prompt, provider=args.provider, model=args.model, base_url=args.base_url)
        for row in resp.get("scores", []):
            score_map[str(row["pmid"]).strip()] = int(row["score"])
        print(f"  Scored {min(i + args.batch_size, len(pool_pmids))}/{len(pool_pmids)}", flush=True)

    metrics = evaluate_score_map(rev, pool_pmids, score_map)
    payload = {
        "review_id": args.review_id,
        "provider": args.provider,
        "model": args.model,
        "run_date": datetime.date.today().isoformat(),
        "screen_prompt_sha256": prompt_sha256(FROZEN_SCREEN_PROMPT),
        "mem_prompt_sha256": prompt_sha256(FROZEN_MEM_PROMPT),
        "memorization_probe": mem_result,
        "metrics": metrics,
        "scores": score_map,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
