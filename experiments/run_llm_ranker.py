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
import concurrent.futures
import datetime
import gzip
import hashlib
import json
import math
import os
import pathlib
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Sequence

import numpy as np

from evidence_aperture.benchmark import (
    evaluate_benchmark_order,
    load_benchmark_manifest,
    load_pool_pmids,
)


def _load_dotenv_if_present() -> None:
    """Load key=value pairs from workspace `.env` or `~/.env` without overriding existing env vars."""
    candidates = [
        pathlib.Path(__file__).resolve().parents[1] / ".env",
        pathlib.Path.cwd() / ".env",
        pathlib.Path.home() / ".env",
    ]
    for path in candidates:
        try:
            if not path.is_file():
                continue
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
        except OSError:
            continue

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


class ContentBlockedError(RuntimeError):
    """Raised when the upstream LLM API refuses or safety-blocks a prompt/candidate."""


def _extract_gemini_json_text(body: dict) -> str:
    """Extract JSON response text from a Gemini REST response or raise ContentBlockedError."""
    pf = body.get("promptFeedback") or {}
    if pf.get("blockReason"):
        raise ContentBlockedError(f"Gemini promptFeedback blockReason={pf.get('blockReason')}")
    cands = body.get("candidates") or []
    if not cands:
        raise ContentBlockedError(f"Gemini returned empty candidates: {str(body)[:300]}")
    cand0 = cands[0]
    fin = str(cand0.get("finishReason", ""))
    blocked_reasons = {"SAFETY", "PROHIBITED_CONTENT", "RECITATION", "BLOCKLIST", "SPII", "IMAGE_SAFETY"}
    content = cand0.get("content") or {}
    parts = content.get("parts") or []
    if fin in blocked_reasons or not parts:
        raise ContentBlockedError(f"Gemini candidate blocked (finishReason={fin or 'missing_parts'})")
    text = next(
        (p["text"] for p in reversed(parts) if isinstance(p, dict) and "text" in p and not p.get("thought")),
        parts[-1].get("text", "") if isinstance(parts[-1], dict) else "",
    )
    if not text:
        raise ContentBlockedError(f"Gemini candidate returned empty text (finishReason={fin})")
    return str(text)


class RateLimiter:
    """Thread-safe RPM pacer with shared 429 cooldown coordination."""

    def __init__(self, rpm: float = 0.0) -> None:
        self.min_interval = (60.0 / rpm) if rpm and rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                if now >= self._next_allowed:
                    self._next_allowed = now + self.min_interval
                    return
                sleep_for = self._next_allowed - now
            time.sleep(min(sleep_for, 5.0))

    def backoff(self, seconds: float) -> None:
        with self._lock:
            target = time.monotonic() + max(0.0, seconds)
            if target > self._next_allowed:
                self._next_allowed = target


def _parse_retry_delay_seconds(body_text: str) -> Optional[float]:
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', body_text)
    if m:
        return float(m.group(1))
    m2 = re.search(r"Please retry in\s+(\d+(?:\.\d+)?)s", body_text)
    if m2:
        return float(m2.group(1))
    return None


def call_llm_json(
    prompt: str,
    *,
    provider: str,
    model: str,
    base_url: str = "",
    timeout: int = 180,
    max_http_retries: int = 8,
    thinking_budget: Optional[int] = None,
    rate_limiter: Optional[RateLimiter] = None,
) -> dict:
    """Call an OpenAI-compatible, Gemini, or Ollama endpoint and return parsed JSON."""
    _load_dotenv_if_present()

    def _post_with_retry(req: urllib.request.Request) -> dict:
        last_err: Exception | None = None
        for attempt in range(max_http_retries):
            if rate_limiter is not None:
                rate_limiter.wait()
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last_err = exc
                body_preview = ""
                try:
                    body_preview = exc.read().decode("utf-8", errors="replace")[:1500]
                except Exception:
                    pass
                # Detect hard daily or zero quota exhaustion and fail fast instead of spinning
                if exc.code == 429 and ("PerDay" in body_preview or "limit: 0" in body_preview):
                    raise RuntimeError(
                        f"HARD QUOTA LIMIT (HTTP 429) from {provider}/{model}: {body_preview}"
                    ) from exc
                if exc.code in {429, 500, 502, 503, 504} and attempt + 1 < max_http_retries:
                    server_delay = _parse_retry_delay_seconds(body_preview) if exc.code == 429 else None
                    delay = (server_delay + 1.5) if server_delay is not None else min(65.0, 3.0 * (2**attempt))
                    if rate_limiter is not None:
                        rate_limiter.backoff(delay)
                    print(
                        f"    [retry {attempt + 1}/{max_http_retries}] HTTP {exc.code} on {model}; sleeping {delay:.1f}s",
                        flush=True,
                    )
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"HTTP {exc.code} from {provider}/{model}: {body_preview}") from exc
            except Exception as exc:
                last_err = exc
                if attempt + 1 < max_http_retries:
                    time.sleep(min(30.0, 2.0 * (2**attempt)))
                    continue
                raise
        raise RuntimeError(f"Request failed after {max_http_retries} retries: {last_err}")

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
        body = _post_with_retry(req)
        choice0 = (body.get("choices") or [{}])[0]
        if choice0.get("finish_reason") == "content_filter":
            raise ContentBlockedError("OpenAI-compatible endpoint returned finish_reason=content_filter")
        content = (choice0.get("message") or {}).get("content")
        if not content:
            raise ContentBlockedError("OpenAI-compatible endpoint returned empty message content")
        return json.loads(content)

    if provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable is not set.")
        url = (
            base_url
            or f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        )
        gen_cfg: dict = {"temperature": 0.0, "responseMimeType": "application/json"}
        if thinking_budget is not None:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": int(thinking_budget)}
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": key},
        )
        body = _post_with_retry(req)
        text = _extract_gemini_json_text(body)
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
    workers: int = 1,
    thinking_budget: Optional[int] = None,
    rate_limiter: Optional[RateLimiter] = None,
    partial_ckpt: Optional[pathlib.Path] = None,
    blocked_log: Optional[pathlib.Path] = None,
) -> Dict[str, int]:
    """Score every PMID in `pool_pmids` in shuffled batches, retrying omitted & refused records.

    Deterministic API refusal fallback (locked protocol):
      1. If a multi-record batch triggers `ContentBlockedError`, defer it and step down batch
         sizes (10 -> 3 -> 1) so one refused record never blocks safe records in its batch.
      2. If a single-record call triggers `ContentBlockedError`, retry that single PMID with
         title-only (`ABSTRACT:[omitted due to API content filter]`) and log the fallback.
      3. If the title-only single-record call also triggers `ContentBlockedError`, assign
         deterministic score `0` and log the PMID to `blocked_log`.
    """
    rng = np.random.default_rng(shuffle_seed)
    shuffled = list(pool_pmids)
    rng.shuffle(shuffled)
    proto = rev["protocol"]
    pass_scores: Dict[str, int] = {}
    pool_set = set(shuffled)
    if partial_ckpt is not None and partial_ckpt.exists():
        for raw in partial_ckpt.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
                for k, v in obj.items():
                    if k in pool_set:
                        pass_scores[str(k)] = int(v)
            except Exception:
                continue
        if pass_scores:
            print(
                f"    Pass seed={shuffle_seed}: resumed {len(pass_scores)}/{len(shuffled)} PMIDs from {partial_ckpt.name}",
                flush=True,
            )
    lock = threading.Lock()

    def _append_partial(res: Dict[str, int]) -> None:
        if partial_ckpt is not None and res:
            partial_ckpt.parent.mkdir(parents=True, exist_ok=True)
            with partial_ckpt.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(res) + "\n")

    def _append_blocked(entry: dict) -> None:
        if blocked_log is not None:
            blocked_log.parent.mkdir(parents=True, exist_ok=True)
            with blocked_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")

    def _score_one_chunk(chunk: List[str], *, title_only: bool = False) -> Dict[str, int]:
        lines = []
        for p in chunk:
            rec = cache.get(p, {})
            t = (rec.get("title") or "").replace("\n", " ").strip()
            if title_only:
                a = "[omitted due to API content filter]"
            else:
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
        resp = call_llm_json(
            prompt,
            provider=provider,
            model=model,
            base_url=base_url,
            thinking_budget=thinking_budget,
            rate_limiter=rate_limiter,
        )
        out: Dict[str, int] = {}
        chunk_set = set(chunk)
        for row in resp.get("scores", []):
            pid = str(row.get("pmid", "")).strip()
            if pid in chunk_set:
                out[pid] = int(max(0, min(100, round(float(row["score"])))))
        return out

    def _score_chunk_safe(chunk: List[str]) -> Dict[str, int]:
        try:
            return _score_one_chunk(chunk, title_only=False)
        except ContentBlockedError as exc:
            if len(chunk) > 1:
                print(
                    f"    Pass seed={shuffle_seed} batch ({len(chunk)} PMIDs) content-blocked ({exc}); will isolate in smaller retry",
                    flush=True,
                )
                return {}
            # Single-record refusal fallback: title-only first, then logged score 0
            pid = chunk[0]
            try:
                res_t = _score_one_chunk(chunk, title_only=True)
                if pid in res_t:
                    print(
                        f"    Pass seed={shuffle_seed} PMID {pid} content-blocked on abstract; scored {res_t[pid]} via title-only fallback",
                        flush=True,
                    )
                    with lock:
                        _append_blocked(
                            {
                                "pmid": pid,
                                "shuffle_seed": shuffle_seed,
                                "fallback_stage": "title_only",
                                "score": res_t[pid],
                                "reason": str(exc),
                            }
                        )
                    return res_t
                # Model omitted PMID on title-only retry -> assign logged 0
                reason2 = "title_only_omitted"
            except ContentBlockedError as exc2:
                reason2 = str(exc2)
            print(
                f"    Pass seed={shuffle_seed} PMID {pid} content-blocked on title-only too ({reason2}); assigning logged score 0",
                flush=True,
            )
            with lock:
                _append_blocked(
                    {
                        "pmid": pid,
                        "shuffle_seed": shuffle_seed,
                        "fallback_stage": "zero_score",
                        "score": 0,
                        "reason": f"full={exc} | title_only={reason2}",
                    }
                )
            return {pid: 0}

    def _score_chunks(todo: List[str], cur_batch: int) -> None:
        if not todo:
            return
        chunks = [todo[i : i + cur_batch] for i in range(0, len(todo), cur_batch)]
        done_chunks = 0
        if workers <= 1 or len(chunks) <= 1:
            for ch in chunks:
                try:
                    res = _score_chunk_safe(ch)
                except RuntimeError as exc:
                    if "HARD QUOTA LIMIT" in str(exc) or "HTTP 403" in str(exc):
                        raise
                    print(f"    Pass seed={shuffle_seed} chunk error (will retry omitted): {exc}", flush=True)
                    res = {}
                except Exception as exc:
                    print(f"    Pass seed={shuffle_seed} chunk error (will retry omitted): {exc}", flush=True)
                    res = {}
                pass_scores.update(res)
                _append_partial(res)
                done_chunks += 1
                if done_chunks % 5 == 0 or done_chunks == len(chunks):
                    print(
                        f"    Pass seed={shuffle_seed}: scored {len(pass_scores)}/{len(shuffled)} records ({done_chunks}/{len(chunks)} batches)",
                        flush=True,
                    )
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_score_chunk_safe, ch): ch for ch in chunks}
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        res = fut.result()
                    except RuntimeError as exc:
                        if "HARD QUOTA LIMIT" in str(exc) or "HTTP 403" in str(exc):
                            raise
                        print(f"    Pass seed={shuffle_seed} chunk error (will retry omitted): {exc}", flush=True)
                        res = {}
                    except Exception as exc:
                        print(f"    Pass seed={shuffle_seed} chunk error (will retry omitted): {exc}", flush=True)
                        res = {}
                    with lock:
                        pass_scores.update(res)
                        _append_partial(res)
                        done_chunks += 1
                        if done_chunks % 5 == 0 or done_chunks == len(chunks):
                            print(
                                f"    Pass seed={shuffle_seed}: scored {len(pass_scores)}/{len(shuffled)} records ({done_chunks}/{len(chunks)} batches)",
                                flush=True,
                            )

    initial_todo = [p for p in shuffled if p not in pass_scores]
    _score_chunks(initial_todo, batch_size)
    # Deterministic step-down retry schedule guarantees single-record isolation (10 -> 3 -> 1 -> 1)
    retry_schedule = [10, 3, 1, 1] if max_retries >= 3 else ([1] * max(1, max_retries))
    for retry_idx, target_bs in enumerate(retry_schedule, start=1):
        missing = [p for p in shuffled if p not in pass_scores]
        if not missing:
            break
        retry_batch = max(1, min(target_bs, len(missing)))
        print(f"  Pass seed={shuffle_seed} retry {retry_idx}: {len(missing)} omitted PMIDs (batch={retry_batch})", flush=True)
        time.sleep(0.25 * retry_idx)
        _score_chunks(missing, retry_batch)

    still_missing = [p for p in shuffled if p not in pass_scores]
    if still_missing:
        raise RuntimeError(
            f"Pass seed={shuffle_seed} failed: {len(still_missing)} PMIDs remained unscored after retries: {still_missing[:10]}"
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
    parser.add_argument("--workers", type=int, default=1, help="Concurrent request workers per pass.")
    parser.add_argument("--rpm", type=float, default=0.0, help="Optional requests-per-minute cap (e.g. 13 for free-tier Gemini).")
    parser.add_argument("--thinking-budget", type=int, default=None, help="Optional Gemini thinkingBudget (e.g. 0 to disable hidden reasoning).")
    parser.add_argument("--checkpoint-dir", type=pathlib.Path, default=None, help="Optional dir to cache completed passes for resume.")
    parser.add_argument("--max-abstract-chars", type=int, default=0, help="0 = full abstract (recommended); >0 truncates.")
    parser.add_argument("--skip-mem-probe", action="store_true")
    parser.add_argument(
        "--allow-test-split",
        action="store_true",
        help="Required to score any review outside dev_6_probed (prevents accidental Test peeking).",
    )
    parser.add_argument("--save-scores-gz", type=pathlib.Path, default=None, help="Optional path to save PMID-only score map (.json.gz).")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()

    manifest = load_benchmark_manifest(args.benchmark_dir / "manifest.json")
    rev = next((r for r in manifest["reviews"] if r["review_id"] == args.review_id), None)
    if rev is None:
        sys.exit(f"Review ID '{args.review_id}' not found in {args.benchmark_dir / 'manifest.json'}.")
    if rev.get("eval_split") != "dev_6_probed" and not args.allow_test_split:
        sys.exit(
            f"Refusing to score '{args.review_id}' (eval_split={rev.get('eval_split')}) without --allow-test-split."
        )
    cache = json.loads(args.cache_file.read_text(encoding="utf-8"))
    pool_pmids = load_pool_pmids(args.benchmark_dir / rev["pool_pmids_file"])

    rate_limiter = RateLimiter(args.rpm) if args.rpm > 0 else None
    mem_result = None
    mem_truth = None
    if not args.skip_mem_probe:
        mem_prompt = FROZEN_MEM_PROMPT.format(**rev)
        mem_result = call_llm_json(
            mem_prompt,
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            thinking_budget=args.thinking_budget,
            rate_limiter=rate_limiter,
        )
        mem_truth = score_memorization_against_truth(mem_result.get("recalled_trials", []), rev)

    all_passes: List[Dict[str, int]] = []
    if args.checkpoint_dir is not None:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for p_idx in range(args.n_passes):
        ckpt = (
            args.checkpoint_dir / f"{args.review_id}_{args.model.replace('/', '_')}_pass{p_idx}.json"
            if args.checkpoint_dir is not None
            else None
        )
        partial_ckpt = (
            args.checkpoint_dir / f"{args.review_id}_{args.model.replace('/', '_')}_pass{p_idx}_partial.jsonl"
            if args.checkpoint_dir is not None
            else None
        )
        if ckpt is not None and ckpt.exists():
            cached_pass = json.loads(ckpt.read_text(encoding="utf-8"))
            if all(p in cached_pass for p in pool_pmids):
                print(f"Loaded cached pass {p_idx + 1}/{args.n_passes} for {args.review_id} from {ckpt}", flush=True)
                all_passes.append(cached_pass)
                continue
        print(f"Scoring {args.review_id} pass {p_idx + 1}/{args.n_passes} (shuffled, N={len(pool_pmids)}, workers={args.workers})...", flush=True)
        ps = score_pool_one_pass(
            rev,
            pool_pmids,
            cache,
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            batch_size=args.batch_size,
            max_abstract_chars=args.max_abstract_chars,
            shuffle_seed=1000 + p_idx,
            workers=args.workers,
            thinking_budget=args.thinking_budget,
            rate_limiter=rate_limiter,
            partial_ckpt=partial_ckpt,
        )
        if ckpt is not None:
            ckpt.write_text(json.dumps(ps), encoding="utf-8")
        all_passes.append(ps)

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
    if args.save_scores_gz is not None:
        import gzip

        args.save_scores_gz.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(args.save_scores_gz, "wt", encoding="utf-8") as fh:
            json.dump(
                {
                    "review_id": args.review_id,
                    "provider": args.provider,
                    "model": args.model,
                    "run_date": payload["run_date"],
                    "n_passes": args.n_passes,
                    "max_abstract_chars": args.max_abstract_chars,
                    "screen_prompt_sha256": payload["screen_prompt_sha256"],
                    "scores": avg_scores,
                },
                fh,
            )
    print(f"Wrote {args.output} | primary_mean_sub_ge3_K25_50_100={metrics['primary_mean_sub_ge3_K25_50_100']}")


if __name__ == "__main__":
    main()
