"""Local MLX GPU Stage-1 LLM Screener & Blind 9-Column Clinical Propositionalizer.

Runs 100% locally on Apple Silicon via `mlx-lm` ($0, offline once model cached) using a
model family distinct from the `Qwen2.5` synthetic generator (default:
`mlx-community/Llama-3.1-8B-Instruct-4bit`) to enforce strict anti-circularity.

Two modes:
  1. `screen`: Zero-shot protocol relevance scoring (0-100, shuffled multi-pass) over
     every paper in a benchmark (`synth_realistic_v1` or `ccby_v1`).
  2. `propositionalize`: Blind domain-general 9-column clinical attribute extraction
     (`CLINICAL_PROPOSITION_PROMPT`) on Stage-1 plausible candidates + stratified background
     sample, saving `<review_id>.clinical.json.gz` for tabular SD / DSSD algorithms.
  3. `tag_declared`: Multi-label declared-facet tagging on Stage-1 top-M records.

Strictly refuses any `ccby_v1` review outside `eval_split == "dev_6_probed"` unless
`--allow-test-split` is passed explicitly.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import os
import pathlib
import re
import sys
import time
from typing import Dict, List, Optional

import numpy as np

os.environ.setdefault(
    "HF_HOME", str(pathlib.Path(__file__).resolve().parents[1] / "data" / "hf_cache")
)

from evidence_aperture.benchmark import load_benchmark_manifest, load_pool_pmids
from evidence_aperture.propositionalize import CLINICAL_COLUMNS, CLINICAL_PROPOSITION_PROMPT

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_llm_ranker import evaluate_score_map  # noqa: E402


BATCH_SCREEN_PROMPT = """ZERO-SHOT TITLE/ABSTRACT SCREENING FOR A RAPID SYSTEMATIC REVIEW.
Score EVERY record below from 0 to 100 based strictly on the protocol criteria.

PROTOCOL CRITERIA:
Title: {rev_title}
Population: {population}
Intervention: {intervention}
Comparator: {comparator}
Outcome: {outcome}
Study Design: {study_design}

SCORING RUBRIC (integer 0 to 100):
- 85-100: Clearly meets ALL PICOS criteria and study design.
- 55-84: Plausible or partially ambiguous abstract warranting full-text inspection.
- 20-54: Near-miss or tangentially related (wrong comparator, single-arm, protocol-only, review/commentary, or wrong population).
- 0-19: Clearly irrelevant.

RECORDS ({n_records} total):
{records_block}

Respond strictly as valid JSON: {{"scores": [{{"pmid": "<id>", "score": <int 0-100>}}, ...]}} covering all {n_records} PMIDs."""


BATCH_PROPOSITION_PROMPT = """Extract a standardized 9-column clinical attribute row for EVERY record below.
Use ONLY information explicitly stated or strongly implied by each title and abstract. Keep values concise lowercase snake_case.

ALLOWED COLUMNS:
- region_income: ["hic", "lmic", "mixed", "unknown"]
- care_setting: ["academic_tertiary", "community_primary", "remote_rural", "hospital_inpatient", "registry_database", "outpatient_clinic", "unknown"]
- population_group: 1-3 words snake_case (e.g. "type_2_diabetes", "post_surgical_adults", "community_asthma", "healthy_volunteers", "animal_preclinical", "unknown")
- intervention_substance: specific primary active therapy/agent (1-3 words snake_case, e.g. "metformin", "atorvastatin", "cognitive_therapy", "laparoscopic_surgery", "unknown")
- comparator_type: ["placebo", "usual_care", "active_comparator", "no_comparator", "unknown"]
- study_design: ["rct", "cluster_or_stepped_wedge", "prospective_cohort", "retrospective_cohort", "single_arm", "protocol", "review_editorial", "preclinical", "other"]
- sample_size_bin: ["small_lt100", "medium_100_399", "large_ge400", "unknown"]
- reported_direction: ["benefit", "null_or_mixed", "harm_or_safety_signal", "no_results"]
- reporting_quality: ["structured_consort", "unstructured_standard", "sparse_short"]

RECORDS ({n_records} total):
{records_block}

Respond strictly as valid JSON: {{"rows": [{{"pmid": "<id>", "region_income": "...", "care_setting": "...", "population_group": "...", "intervention_substance": "...", "comparator_type": "...", "study_design": "...", "sample_size_bin": "...", "reported_direction": "...", "reporting_quality": "..."}}, ...]}} covering all {n_records} PMIDs."""


BATCH_DECLARED_TAG_PROMPT = """Tag EVERY biomedical record below with the matching pre-specified evidence facet(s) from the allowed list.
A record may match 0, 1, or more facets if clearly stated or strongly implied in its title or abstract. If none clearly match, return an empty list [].

REVIEW CONTEXT: {rev_title}

ALLOWED DECLARED FACETS (use exact facet IDs only):
{facets_block}

RECORDS ({n_records} total):
{records_block}

Respond strictly as valid JSON: {{"tags": [{{"pmid": "<id>", "facets": ["<facet_id>", ...]}}, ...]}} covering all {n_records} PMIDs."""


def _mlx_chat_batch(model, tokenizer, prompts: List[str], *, max_tokens: int, temp: float = 0.0) -> List[str]:
    from mlx_lm import batch_generate, generate
    from mlx_lm.sample_utils import make_sampler

    formatted = []
    for p in prompts:
        msgs = [
            {"role": "system", "content": "You are a precise clinical epidemiology assistant. Return strictly valid JSON only."},
            {"role": "user", "content": p},
        ]
        formatted.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    sampler = make_sampler(temp=temp, top_p=0.95)
    if len(formatted) == 1:
        return [generate(model, tokenizer, prompt=formatted[0], max_tokens=max_tokens, sampler=sampler, verbose=False)]
    tok_lists = [tokenizer.encode(s) for s in formatted]
    res = batch_generate(model, tokenizer, prompts=tok_lists, max_tokens=max_tokens, sampler=sampler, verbose=False)
    return list(res.texts)


def _parse_json_obj(raw: str) -> Optional[dict]:
    t = re.sub(r"^```(?:json)?\s*", "", (raw or "").strip())
    t = re.sub(r"\s*```$", "", t)
    cands = [t]
    m = re.search(r"\{.*\}", t, flags=re.DOTALL)
    if m:
        cands.append(m.group(0))
    for cand in cands:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def _select_reviews(
    manifest: dict,
    review_ids: Optional[List[str]],
    *,
    split: str = "dev_6_probed",
    allow_test_split: bool = False,
) -> List[dict]:
    revs = list(manifest["reviews"])
    is_ccby = "ccby" in manifest.get("benchmark_name", "").lower() or any(
        r.get("eval_split") == "dev_6_probed" for r in revs
    )
    if is_ccby:
        if split == "dev_6_probed":
            allowed_splits = {"dev_6_probed"}
        elif split == "test_25":
            if not allow_test_split:
                raise PermissionError(
                    "Refusing to access ccby_v1 Test split (split='test_25') without --allow-test-split."
                )
            allowed_splits = {"test_14_unseen_by_llm", "test_2026_untouched"}
        elif split == "all":
            if not allow_test_split:
                raise PermissionError(
                    "Refusing to access ccby_v1 Test split (split='all') without --allow-test-split."
                )
            allowed_splits = {"dev_6_probed", "test_14_unseen_by_llm", "test_2026_untouched"}
        else:
            raise ValueError(f"Unsupported split '{split}'. Use 'dev_6_probed', 'test_25', or 'all'.")
        if review_ids and not allow_test_split:
            by_id = {r["review_id"]: r for r in revs}
            for rid in review_ids:
                if rid in by_id and by_id[rid].get("eval_split") != "dev_6_probed":
                    raise PermissionError(
                        f"Refusing to access non-Dev review '{rid}' ({by_id[rid].get('eval_split')}) without --allow-test-split."
                    )
        revs = [r for r in revs if r.get("eval_split") in allowed_splits]
    if review_ids:
        keep = set(review_ids)
        revs = [r for r in revs if r["review_id"] in keep]
    assert revs, "No matching reviews selected."
    return revs


def _load_records(bdir: pathlib.Path, rev: dict, shared_cache: Optional[dict]) -> Dict[str, dict]:
    if shared_cache is not None:
        return shared_cache
    with gzip.open(bdir / rev["records_file"], "rt", encoding="utf-8") as fh:
        return json.load(fh)


def run_screen(args, model, tok, manifest: dict, shared_cache: Optional[dict]) -> None:
    bdir = args.benchmark_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = pathlib.Path("data/local_mlx_checkpoints") / f"screen_{bdir.name}_{args.model.replace('/', '_')}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    reviews = _select_reviews(
        manifest,
        args.review_ids,
        split=getattr(args, "split", "dev_6_probed"),
        allow_test_split=bool(getattr(args, "allow_test_split", False)),
    )
    summary = {}
    for rev in reviews:
        rid = rev["review_id"]
        pool = load_pool_pmids(bdir / rev["pool_pmids_file"])
        recs = _load_records(bdir, rev, shared_cache)
        proto = rev["protocol"]
        t0 = time.time()
        print(f"\n=== [MLX Screen] {rid} (N={len(pool)}, passes={args.n_passes}, bs={args.batch_size}) ===", flush=True)

        all_passes: List[Dict[str, int]] = []
        for p_idx in range(args.n_passes):
            ckpt = ckpt_dir / f"{rid}_pass{p_idx}.jsonl"
            scores: Dict[str, int] = {}
            if ckpt.exists():
                for line in ckpt.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        obj = json.loads(line)
                        scores[str(obj["pmid"])] = int(obj["score"])
            todo = [p for p in pool if p not in scores]
            rpp = max(1, int(args.records_per_prompt))
            if todo:
                rng = np.random.default_rng(3000 + p_idx)
                rng.shuffle(todo)
                for attempt, cur_rpp in enumerate([rpp, 1]):
                    rem = [p for p in todo if p not in scores]
                    if not rem:
                        break
                    groups = [rem[i : i + cur_rpp] for i in range(0, len(rem), cur_rpp)]
                    cur_bs = args.batch_size if cur_rpp == 1 else max(1, min(args.batch_size, 12))
                    for gi in range(0, len(groups), cur_bs):
                        batch_groups = groups[gi : gi + cur_bs]
                        prompts = []
                        for grp in batch_groups:
                            lines = [
                                f"PMID:{p} | TITLE:{(recs.get(p, {}).get('title') or '').strip()} | "
                                f"ABSTRACT:{(recs.get(p, {}).get('abstract') or '').strip()[:900]}"
                                for p in grp
                            ]
                            prompts.append(
                                BATCH_SCREEN_PROMPT.format(
                                    rev_title=rev["title"],
                                    population=proto.get("population", ""),
                                    intervention=proto.get("intervention", ""),
                                    comparator=proto.get("comparator", ""),
                                    outcome=proto.get("outcome", ""),
                                    study_design=proto.get("study_design", ""),
                                    n_records=len(grp),
                                    records_block="\n".join(lines),
                                )
                            )
                        temp = 0.0 if (p_idx == 0 and attempt == 0) else 0.30
                        outs = _mlx_chat_batch(model, tok, prompts, max_tokens=28 * cur_rpp + 32, temp=temp)
                        with ckpt.open("a", encoding="utf-8") as fh:
                            for grp, raw in zip(batch_groups, outs):
                                grp_set = set(grp)
                                obj = _parse_json_obj(raw)
                                found: Dict[str, int] = {}
                                if obj and isinstance(obj.get("scores"), list):
                                    for row in obj["scores"]:
                                        if not isinstance(row, dict):
                                            continue
                                        pid = str(row.get("pmid", "")).strip()
                                        if pid in grp_set and "score" in row:
                                            try:
                                                found[pid] = int(max(0, min(100, round(float(row["score"])))))
                                            except Exception:
                                                continue
                                # Regex fallback for single-record or truncated JSON
                                if len(found) < len(grp):
                                    for pid, sc_str in re.findall(r'"pmid"\s*:\s*"?(\d+)"?\s*,\s*"score"\s*:\s*(\d+)', raw or ""):
                                        if pid in grp_set and pid not in found:
                                            found[pid] = int(max(0, min(100, int(sc_str))))
                                if cur_rpp == 1 and not found:
                                    m = re.search(r"\b(100|[1-9]?\d)\b", raw or "")
                                    found[grp[0]] = int(m.group(1)) if m else 0
                                for pid, sc in found.items():
                                    scores[pid] = sc
                                    fh.write(json.dumps({"pmid": pid, "score": sc}) + "\n")
                        print(f"  pass {p_idx + 1} (rpp={cur_rpp}): {len(scores)}/{len(pool)} ({time.time() - t0:.1f}s)", flush=True)
            still_missing = [p for p in pool if p not in scores]
            if still_missing:
                raise RuntimeError(f"{rid} pass {p_idx}: {len(still_missing)} PMIDs unscored!")
            all_passes.append({p: scores[p] for p in pool})

        avg_scores = {p: round(float(np.mean([ps[p] for ps in all_passes])), 3) for p in pool}
        with gzip.open(out_dir / f"{rid}.scores.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(
                {
                    "review_id": rid,
                    "provider": "mlx_local",
                    "model": args.model,
                    "run_date": datetime.date.today().isoformat(),
                    "n_passes": args.n_passes,
                    "prompt_sha256": hashlib.sha256(BATCH_SCREEN_PROMPT.encode()).hexdigest()[:16],
                    "scores": avg_scores,
                    "passes": all_passes,
                },
                fh,
            )
        ev = evaluate_score_map(rev, pool, avg_scores)
        summary[rid] = ev
        print(
            f"  DONE {rid} ({time.time() - t0:.1f}s) | avgK_sub={ev['primary_mean_sub_ge3_K25_50_100']:.1%} "
            f"(K25={ev['budgets']['K=25']['sub_ge3']:.1%}, K50={ev['budgets']['K=50']['sub_ge3']:.1%}, K100={ev['budgets']['K=100']['sub_ge3']:.1%}) | "
            f"M90={ev['top_group_ge90_all']}({ev['top_group_ge90_pos']}pos)",
            flush=True,
        )

    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def run_propositionalize(args, model, tok, manifest: dict, shared_cache: Optional[dict]) -> None:
    bdir = args.benchmark_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_hash = hashlib.sha256((BATCH_PROPOSITION_PROMPT + CLINICAL_PROPOSITION_PROMPT).encode()).hexdigest()[:12]
    ckpt_dir = pathlib.Path("data/local_mlx_checkpoints") / f"prop_v2_{prompt_hash}_{bdir.name}_{args.model.replace('/', '_')}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    reviews = _select_reviews(
        manifest,
        args.review_ids,
        split=getattr(args, "split", "dev_6_probed"),
        allow_test_split=bool(getattr(args, "allow_test_split", False)),
    )
    for rev in reviews:
        rid = rev["review_id"]
        pool = load_pool_pmids(bdir / rev["pool_pmids_file"])
        recs = _load_records(bdir, rev, shared_cache)

        # Select target records to propositionalize: if --scores-dir given, take top-M plausible
        # plus a stratified background sample so DSSD has accurate full-pool enrichment lift;
        # otherwise propositionalize all pool records (when pool is small, e.g. N=400).
        if args.scores_dir is not None and args.top_m_prop > 0 and len(pool) > args.top_m_prop + args.bg_sample:
            with gzip.open(args.scores_dir / f"{rid}.scores.json.gz", "rt", encoding="utf-8") as fh:
                sc_map = json.load(fh)["scores"]
            ordered = sorted(pool, key=lambda p: (-float(sc_map.get(p, 0.0)), p))
            top_part = ordered[: args.top_m_prop]
            rem = ordered[args.top_m_prop :]
            rng = np.random.default_rng(77)
            bg_part = list(rng.choice(rem, size=min(args.bg_sample, len(rem)), replace=False))
            target_pmids = top_part + bg_part
        else:
            target_pmids = list(pool)

        ckpt = ckpt_dir / f"{rid}_clinical.jsonl"
        rows: Dict[str, dict] = {}
        if ckpt.exists():
            for line in ckpt.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    rows[str(obj["pmid"])] = obj["attrs"]

        todo = [p for p in target_pmids if p not in rows]
        rpp = max(1, int(args.records_per_prompt))
        t0 = time.time()
        print(
            f"\n=== [MLX Propositionalize] {rid}: {len(todo)}/{len(target_pmids)} target records (pool N={len(pool)}, rpp={rpp}) ===",
            flush=True,
        )
        for cur_rpp in [rpp, 1]:
            rem = [p for p in target_pmids if p not in rows]
            if not rem:
                break
            if cur_rpp == 1:
                # Single-record clean fallback for any omitted records
                for i in range(0, len(rem), max(1, min(args.batch_size, 12))):
                    batch = rem[i : i + max(1, min(args.batch_size, 12))]
                    prompts = [
                        CLINICAL_PROPOSITION_PROMPT.format(
                            title=(recs.get(p, {}).get("title") or "").strip(),
                            abstract=(recs.get(p, {}).get("abstract") or "").strip()[:1400],
                        )
                        for p in batch
                    ]
                    outs = _mlx_chat_batch(model, tok, prompts, max_tokens=150, temp=0.0)
                    with ckpt.open("a", encoding="utf-8") as fh:
                        for p, raw in zip(batch, outs):
                            obj = _parse_json_obj(raw) or {}
                            attrs = {col: str(obj.get(col, "unknown")) for col in CLINICAL_COLUMNS}
                            rows[p] = attrs
                            fh.write(json.dumps({"pmid": p, "attrs": attrs}) + "\n")
                    print(f"  [{rid}] fallback rpp=1: {len(rows)}/{len(target_pmids)} ({time.time() - t0:.1f}s)", flush=True)
            else:
                groups = [rem[i : i + cur_rpp] for i in range(0, len(rem), cur_rpp)]
                cur_bs = max(1, min(args.batch_size, 10))
                for gi in range(0, len(groups), cur_bs):
                    batch_groups = groups[gi : gi + cur_bs]
                    prompts = []
                    for grp in batch_groups:
                        lines = [
                            f"PMID:{p} | TITLE:{(recs.get(p, {}).get('title') or '').strip()} | "
                            f"ABSTRACT:{(recs.get(p, {}).get('abstract') or '').strip()[:1000]}"
                            for p in grp
                        ]
                        prompts.append(
                            BATCH_PROPOSITION_PROMPT.format(n_records=len(grp), records_block="\n".join(lines))
                        )
                    outs = _mlx_chat_batch(model, tok, prompts, max_tokens=145 * cur_rpp + 40, temp=0.0)
                    with ckpt.open("a", encoding="utf-8") as fh:
                        for grp, raw in zip(batch_groups, outs):
                            grp_set = set(grp)
                            obj = _parse_json_obj(raw)
                            if obj and isinstance(obj.get("rows"), list):
                                for item in obj["rows"]:
                                    if not isinstance(item, dict):
                                        continue
                                    pid = str(item.get("pmid", "")).strip()
                                    if pid in grp_set:
                                        attrs = {col: str(item.get(col, "unknown")) for col in CLINICAL_COLUMNS}
                                        rows[pid] = attrs
                                        fh.write(json.dumps({"pmid": pid, "attrs": attrs}) + "\n")
                    print(f"  [{rid}] rpp={cur_rpp}: {len(rows)}/{len(target_pmids)} extracted ({time.time() - t0:.1f}s)", flush=True)

        out_rows = {p: rows[p] for p in target_pmids if p in rows}
        with gzip.open(out_dir / f"{rid}.clinical.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(
                {
                    "review_id": rid,
                    "provider": "mlx_local",
                    "model": args.model,
                    "prompt_sha256": prompt_hash,
                    "run_date": datetime.date.today().isoformat(),
                    "n_extracted": len(out_rows),
                    "n_pool": len(pool),
                    "columns": list(CLINICAL_COLUMNS),
                    "rows": out_rows,
                },
                fh,
            )
        print(f"  DONE {rid}: saved {len(out_rows)} clinical attribute rows ({time.time() - t0:.1f}s)", flush=True)


def run_tag_declared(args, model, tok, manifest: dict, shared_cache: Optional[dict]) -> None:
    """Tag top-M Stage-1 plausible records against pre-specified declared facets (Dev-6 only unless unlocked)."""
    assert args.facets_json is not None, "--facets-json required for --task tag_declared"
    facets_spec = json.loads(args.facets_json.read_text(encoding="utf-8"))
    by_rev = facets_spec.get("reviews", facets_spec)
    bdir = args.benchmark_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    fhash = hashlib.sha256(args.facets_json.read_bytes()).hexdigest()[:12]
    ckpt_dir = pathlib.Path("data/local_mlx_checkpoints") / f"declared_{fhash}_{bdir.name}_{args.model.replace('/', '_')}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    reviews = _select_reviews(
        manifest,
        args.review_ids,
        split=getattr(args, "split", "dev_6_probed"),
        allow_test_split=bool(getattr(args, "allow_test_split", False)),
    )
    for rev in reviews:
        rid = rev["review_id"]
        if rid not in by_rev:
            raise KeyError(f"Review '{rid}' missing from {args.facets_json}")
        f_list = by_rev[rid]["facets"]  # list of {"id": ..., "description": ...}
        valid_ids = [str(f["id"]) for f in f_list]
        valid_set = set(valid_ids)
        facets_block = "\n".join(f"- {f['id']}: {f['description']}" for f in f_list)

        pool = load_pool_pmids(bdir / rev["pool_pmids_file"])
        recs = _load_records(bdir, rev, shared_cache)

        if args.scores_dir is not None and args.top_m_prop > 0 and len(pool) > args.top_m_prop:
            with gzip.open(args.scores_dir / f"{rid}.scores.json.gz", "rt", encoding="utf-8") as fh:
                sc_map = json.load(fh)["scores"]
            ordered = sorted(pool, key=lambda p: (-float(sc_map.get(p, 0.0)), p))
            target_pmids = ordered[: args.top_m_prop]
        else:
            target_pmids = list(pool)

        ckpt = ckpt_dir / f"{rid}_tags.jsonl"
        tags_map: Dict[str, List[str]] = {}
        if ckpt.exists():
            for line in ckpt.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    tags_map[str(obj["pmid"])] = list(obj["facets"])

        todo = [p for p in target_pmids if p not in tags_map]
        rpp = max(1, int(args.records_per_prompt))
        t0 = time.time()
        print(
            f"\n=== [MLX Declared-Tag] {rid}: {len(todo)}/{len(target_pmids)} records, {len(valid_ids)} facets (rpp={rpp}) ===",
            flush=True,
        )
        for cur_rpp in [rpp, 1]:
            rem = [p for p in target_pmids if p not in tags_map]
            if not rem:
                break
            groups = [rem[i : i + cur_rpp] for i in range(0, len(rem), cur_rpp)]
            cur_bs = max(1, min(args.batch_size, 10))
            for gi in range(0, len(groups), cur_bs):
                batch_groups = groups[gi : gi + cur_bs]
                prompts = []
                for grp in batch_groups:
                    lines = [
                        f"PMID:{p} | TITLE:{(recs.get(p, {}).get('title') or '').strip()} | "
                        f"ABSTRACT:{(recs.get(p, {}).get('abstract') or '').strip()[:1000]}"
                        for p in grp
                    ]
                    prompts.append(
                        BATCH_DECLARED_TAG_PROMPT.format(
                            rev_title=rev["title"],
                            facets_block=facets_block,
                            n_records=len(grp),
                            records_block="\n".join(lines),
                        )
                    )
                outs = _mlx_chat_batch(model, tok, prompts, max_tokens=55 * cur_rpp + 40, temp=0.0)
                with ckpt.open("a", encoding="utf-8") as fh:
                    for grp, raw in zip(batch_groups, outs):
                        grp_set = set(grp)
                        obj = _parse_json_obj(raw)
                        found_this: Dict[str, List[str]] = {}
                        if obj and isinstance(obj.get("tags"), list):
                            for item in obj["tags"]:
                                if not isinstance(item, dict):
                                    continue
                                pid = str(item.get("pmid", "")).strip()
                                if pid in grp_set:
                                    fs = item.get("facets", [])
                                    if isinstance(fs, list):
                                        clean_f = [str(x) for x in fs if str(x) in valid_set]
                                    else:
                                        clean_f = []
                                    found_this[pid] = clean_f
                        if cur_rpp == 1 and grp[0] not in found_this:
                            # Fallback: check for exact facet IDs mentioned in raw output
                            found_this[grp[0]] = [fid for fid in valid_ids if fid in (raw or "")]
                        for pid, fs in found_this.items():
                            tags_map[pid] = fs
                            fh.write(json.dumps({"pmid": pid, "facets": fs}) + "\n")
                print(f"  [{rid}] rpp={cur_rpp}: {len(tags_map)}/{len(target_pmids)} tagged ({time.time() - t0:.1f}s)", flush=True)

        out_tags = {p: tags_map[p] for p in target_pmids if p in tags_map}
        with gzip.open(out_dir / f"{rid}.declared_tags.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(
                {
                    "review_id": rid,
                    "provider": "mlx_local",
                    "model": args.model,
                    "facets_file": str(args.facets_json),
                    "facets_sha256": fhash,
                    "prompt_sha256": hashlib.sha256(BATCH_DECLARED_TAG_PROMPT.encode()).hexdigest()[:12],
                    "run_date": datetime.date.today().isoformat(),
                    "facets": f_list,
                    "n_tagged": len(out_tags),
                    "n_pool": len(pool),
                    "tags": out_tags,
                },
                fh,
            )
        print(f"  DONE {rid}: saved {len(out_tags)} declared-facet tag rows ({time.time() - t0:.1f}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local MLX Stage-1 screener & blind clinical propositionalizer.")
    parser.add_argument("--task", choices=["screen", "propositionalize", "tag_declared"], required=True)
    parser.add_argument("--benchmark-dir", type=pathlib.Path, required=True)
    parser.add_argument("--records-cache", type=pathlib.Path, default=None)
    parser.add_argument("--scores-dir", type=pathlib.Path, default=None)
    parser.add_argument("--facets-json", type=pathlib.Path, default=None)
    parser.add_argument("--model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    parser.add_argument("--n-passes", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--records-per-prompt", type=int, default=6, help="Records grouped per prompt for faster prefill.")
    parser.add_argument("--top-m-prop", type=int, default=200, help="Top plausible records to extract (0 = entire pool).")
    parser.add_argument("--bg-sample", type=int, default=60, help="Stratified background sample for enrichment baseline.")
    parser.add_argument("--review-ids", nargs="*", default=None)
    parser.add_argument(
        "--split",
        choices=["dev_6_probed", "test_25", "all"],
        default="dev_6_probed",
        help="ccby_v1 evaluation split to process (default: dev_6_probed).",
    )
    parser.add_argument(
        "--allow-test-split",
        action="store_true",
        help="Explicit unlock required to touch any review outside dev_6_probed.",
    )
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--summary-json", type=pathlib.Path, default=None)
    args = parser.parse_args()

    manifest = load_benchmark_manifest(args.benchmark_dir / "manifest.json")
    shared_cache = json.loads(args.records_cache.read_text(encoding="utf-8")) if args.records_cache else None

    from mlx_lm import load

    print(f"Loading local MLX model: {args.model} ...", flush=True)
    t0 = time.time()
    model, tok = load(args.model)
    print(f"Loaded in {time.time() - t0:.1f}s", flush=True)

    if args.task == "screen":
        run_screen(args, model, tok, manifest, shared_cache)
    elif args.task == "propositionalize":
        run_propositionalize(args, model, tok, manifest, shared_cache)
    else:
        run_tag_declared(args, model, tok, manifest, shared_cache)


if __name__ == "__main__":
    main()
