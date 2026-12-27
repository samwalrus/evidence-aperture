"""Local LLM renderer for the Causal Attribute-Seed Synthetic Realistic-Abstract Benchmark.

Renders structured `StudySeed` cards from `evidence_aperture.synthetic_papers` into
realistic PubMed-style titles and abstracts using strictly LOCAL execution:
  - `--backend mlx`: native Apple Silicon GPU batched inference via `mlx-lm`
    (recommended on Apple Silicon Macs; e.g. `mlx-community/Qwen2.5-7B-Instruct-4bit`)
  - `--backend ollama`: local Ollama OpenAI-compatible server (`http://localhost:11434/v1`)
  - `--backend template`: deterministic zero-LLM renderer for instant CI/testing

Features:
  - Incremental per-record JSONL checkpointing (resume safely at any point)
  - Strict anti-leakage & length validation (automatically regenerates any record that
    fails JSON parsing, word-count bounds, or contains forbidden schema tokens)
  - Drop-in `benchmarks/ccby_v1/`-compatible output under `benchmarks/synth_realistic_v1/`
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import re
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault(
    "HF_HOME", str(pathlib.Path(__file__).resolve().parents[1] / "data" / "hf_cache")
)

from evidence_aperture.synthetic_papers import (
    StudySeed,
    _scenario_configs,
    build_all_scenario_seeds,
    build_render_prompt,
    export_synthetic_benchmark,
    render_template_record,
    validate_rendered_record,
)


def _extract_title_abstract_json(raw_text: str) -> Optional[Tuple[str, str]]:
    """Robustly parse {"title": ..., "abstract": ...} from LLM output."""
    text = (raw_text or "").strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    candidates = [text]
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and isinstance(obj.get("title"), str) and isinstance(obj.get("abstract"), str):
                t = " ".join(obj["title"].split()).strip()
                a = " ".join(obj["abstract"].split()).strip()
                if t and a:
                    return t, a
        except Exception:
            continue
    return None


def _render_mlx_batch(
    model,
    tokenizer,
    prompts: List[str],
    *,
    max_tokens: int = 420,
    temp: float = 0.7,
) -> List[str]:
    """Generate a batch of completions locally on Apple Silicon via mlx-lm."""
    from mlx_lm import batch_generate, generate
    from mlx_lm.sample_utils import make_sampler

    formatted = []
    for p in prompts:
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are an expert medical writer producing realistic PubMed bibliographic entries "
                    "for an open benchmark. Output strictly valid JSON with keys 'title' and 'abstract'."
                ),
            },
            {"role": "user", "content": p},
        ]
        if hasattr(tokenizer, "apply_chat_template"):
            formatted.append(
                tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            )
        else:
            formatted.append(p)

    sampler = make_sampler(temp=temp, top_p=0.9)
    if len(formatted) == 1:
        return [
            generate(
                model,
                tokenizer,
                prompt=formatted[0],
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
        ]

    # Tokenize each chat-formatted prompt into token IDs for batch_generate
    token_lists = [tokenizer.encode(s) for s in formatted]
    res = batch_generate(
        model,
        tokenizer,
        prompts=token_lists,
        max_tokens=max_tokens,
        sampler=sampler,
        verbose=False,
    )
    return list(res.texts)


def _render_ollama_one(prompt: str, model_name: str, base_url: str, temp: float = 0.7) -> str:
    payload = {
        "model": model_name,
        "temperature": temp,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": "You are an expert medical writer. Return strictly valid JSON with keys 'title' and 'abstract'.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["choices"][0]["message"]["content"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate local realistic synthetic medical abstracts from causal DAG seeds.")
    parser.add_argument("--backend", choices=["mlx", "ollama", "template"], default="mlx")
    parser.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    parser.add_argument("--ollama-url", default="http://localhost:11434/v1/chat/completions")
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("benchmarks/synth_realistic_v1"))
    parser.add_argument("--ckpt-dir", type=pathlib.Path, default=pathlib.Path("data/synth_gen_checkpoints"))
    parser.add_argument("--n-total", type=int, default=400, help="Total records per scenario (40 relevant + hard-neg + bg).")
    parser.add_argument("--n-hard-neg", type=int, default=100, help="Hard near-miss PICOS distractors per scenario.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for mlx batch_generate.")
    parser.add_argument("--max-tokens", type=int, default=420)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--scenarios", nargs="*", default=None, help="Optional subset of scenario review_ids.")
    args = parser.parse_args()

    all_seeds, manifest = build_all_scenario_seeds(n_total=args.n_total, n_hard_neg=args.n_hard_neg)
    topic_by_rid = {cfg["review_id"]: cfg["topic"] for cfg in _scenario_configs()}
    if args.scenarios:
        keep = set(args.scenarios)
        manifest["reviews"] = [r for r in manifest["reviews"] if r["review_id"] in keep]
        all_seeds = {k: v for k, v in all_seeds.items() if k in keep}

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    mlx_model = mlx_tok = None
    if args.backend == "mlx":
        from mlx_lm import load

        print(f"Loading local MLX model: {args.model} ...", flush=True)
        t_load = time.time()
        mlx_model, mlx_tok = load(args.model)
        print(f"Loaded {args.model} in {time.time() - t_load:.1f}s", flush=True)

    rendered_all: Dict[str, Dict[str, Dict[str, object]]] = {}
    fallback_counts: Dict[str, int] = {}
    t0_all = time.time()

    for rev in manifest["reviews"]:
        rid = rev["review_id"]
        sc_seeds = all_seeds[rid]
        topic = topic_by_rid[rid]
        ckpt_path = args.ckpt_dir / f"{rid}_{args.backend}_{args.model.replace('/', '_')}.jsonl"

        records: Dict[str, Dict[str, object]] = {}
        if ckpt_path.exists():
            for line in ckpt_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    records[str(obj["pmid"])] = obj
                except Exception:
                    continue
            if records:
                print(f"[{rid}] Resumed {len(records)}/{len(sc_seeds)} rendered records from {ckpt_path.name}", flush=True)

        todo: List[StudySeed] = [s for s in sc_seeds if s.pmid not in records]
        n_fallback = 0
        t0 = time.time()
        print(f"\n=== Generating {rid}: {len(todo)}/{len(sc_seeds)} records via {args.backend} ({args.model}) ===", flush=True)

        def _commit_record(seed_obj: StudySeed, title: str, abstract: str, source: str) -> None:
            rec = {
                "pmid": seed_obj.pmid,
                "title": title,
                "abstract": abstract,
                "pub_year": seed_obj.pub_year,
                "journal": seed_obj.journal,
                "first_author": seed_obj.first_author,
                "renderer_source": source,
            }
            records[seed_obj.pmid] = rec
            with ckpt_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

        if args.backend == "template":
            rng = np.random.default_rng(777)
            for s in todo:
                t, a = render_template_record(s, rng)
                _commit_record(s, t, a, "template")
        elif args.backend == "ollama":
            rng = np.random.default_rng(999)
            for idx, s in enumerate(todo):
                ok = False
                for attempt in range(args.max_retries):
                    raw = _render_ollama_one(
                        build_render_prompt(s, topic),
                        args.model,
                        args.ollama_url,
                        temp=max(0.2, args.temperature - 0.15 * attempt),
                    )
                    parsed = _extract_title_abstract_json(raw)
                    if parsed and not validate_rendered_record(parsed[0], parsed[1], s):
                        _commit_record(s, parsed[0], parsed[1], f"ollama:{args.model}")
                        ok = True
                        break
                if not ok:
                    t, a = render_template_record(s, rng)
                    _commit_record(s, t, a, "template_fallback")
                    n_fallback += 1
                if (idx + 1) % 25 == 0 or idx + 1 == len(todo):
                    print(f"  [{rid}] {len(records)}/{len(sc_seeds)} done ({time.time() - t0:.1f}s)", flush=True)
        else:
            # MLX batched GPU generation with retry queue for any invalid/leaked records
            rng = np.random.default_rng(1234)
            pending = list(todo)
            for attempt in range(args.max_retries):
                if not pending:
                    break
                cur_temp = max(0.25, args.temperature - 0.15 * attempt)
                next_pending: List[StudySeed] = []
                cur_bs = args.batch_size if attempt == 0 else max(1, min(8, args.batch_size // 2))
                for i in range(0, len(pending), cur_bs):
                    batch = pending[i : i + cur_bs]
                    prompts = [build_render_prompt(s, topic) for s in batch]
                    outputs = _render_mlx_batch(
                        mlx_model,
                        mlx_tok,
                        prompts,
                        max_tokens=args.max_tokens,
                        temp=cur_temp,
                    )
                    for s, raw in zip(batch, outputs):
                        parsed = _extract_title_abstract_json(raw)
                        if parsed:
                            errs = validate_rendered_record(parsed[0], parsed[1], s)
                            if not errs:
                                _commit_record(s, parsed[0], parsed[1], f"mlx:{args.model}")
                                continue
                        next_pending.append(s)
                    done_n = len(records)
                    if ((i // cur_bs) + 1) % 4 == 0 or i + cur_bs >= len(pending):
                        rate = (done_n - (len(sc_seeds) - len(todo))) / max(1e-6, time.time() - t0)
                        print(
                            f"  [{rid}] pass {attempt + 1}: {done_n}/{len(sc_seeds)} valid "
                            f"(pending_retry={len(next_pending)}, {rate:.2f} rec/s, {time.time() - t0:.1f}s)",
                            flush=True,
                        )
                pending = next_pending

            # Any residual stubborn failures fall back cleanly to deterministic template (logged!)
            for s in pending:
                t, a = render_template_record(s, rng)
                _commit_record(s, t, a, "template_fallback")
                n_fallback += 1

        fallback_counts[rid] = n_fallback
        rendered_all[rid] = records
        print(
            f"DONE {rid}: {len(records)}/{len(sc_seeds)} records in {time.time() - t0:.1f}s "
            f"(template_fallbacks={n_fallback})",
            flush=True,
        )

    renderer_meta = {
        "backend": args.backend,
        "model": args.model if args.backend != "template" else "deterministic_template",
        "generated_date": datetime.date.today().isoformat(),
        "total_elapsed_sec": round(time.time() - t0_all, 1),
        "n_total_per_scenario": args.n_total,
        "n_hard_neg_per_scenario": args.n_hard_neg,
        "template_fallbacks": fallback_counts,
    }
    export_synthetic_benchmark(
        args.out_dir,
        all_seeds,
        manifest,
        rendered_all,
        renderer_meta=renderer_meta,
    )
    print(f"\nExported validated synthetic realistic benchmark -> {args.out_dir}")


if __name__ == "__main__":
    main()
