"""Baseline & sanity diagnostic for `benchmarks/synth_realistic_v1/`.

Evaluates standard non-diversified Stage-1 rankers (`tfidf_greedy_max`, `protocol_tfidf`,
and optionally local `ncbi/MedCPT-Cross-Encoder`) on the generated synthetic realistic-abstract
corpus to verify:
  1. Corpus quality & anti-leakage integrity (word-count distributions across reporting styles,
     zero forbidden schema tokens, distinct titles).
  2. Whether planted causal failure modes (sparse reporting bias in SYN01, multi-arm imbalance in
     SYN02, hidden elderly-CKD harm reversal + 2-trial pediatric stratum in SYN03, study-design
     bias + orthogonal surface distractors in SYN04) actually induce subgroup blind spots and
     meta-analytic effect distortion under standard ranking.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import sys
from collections import Counter
from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from evidence_aperture.benchmark import (
    evaluate_benchmark_order,
    load_benchmark_manifest,
    load_pool_pmids,
)
from evidence_aperture.synthetic_papers import FORBIDDEN_LEAK_TOKENS

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_llm_ranker import evaluate_score_map  # noqa: E402


def _tfidf_greedy_order(
    texts: List[str],
    y: np.ndarray,
    seed_idx: int,
    batch_size: int = 10,
) -> List[int]:
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words="english")
    X = vec.fit_transform(texts)
    n = len(texts)
    seen = {seed_idx}
    order = [seed_idx]
    # Add 4 random presumed negatives not matching seed_idx for initial classifier fit
    rng = np.random.default_rng(100 + seed_idx)
    neg_pool = [i for i in range(n) if i != seed_idx and y[i] == 0]
    init_negs = list(rng.choice(neg_pool, size=min(4, len(neg_pool)), replace=False))
    labeled = [seed_idx] + init_negs

    while len(order) < n:
        rem = [i for i in range(n) if i not in seen]
        y_lab = y[labeled]
        if len(np.unique(y_lab)) < 2:
            sims = cosine_similarity(X[rem], X[[seed_idx]]).ravel()
            scores = sims
        else:
            clf = LogisticRegression(max_iter=500, class_weight="balanced")
            clf.fit(X[labeled], y_lab)
            scores = clf.predict_proba(X[rem])[:, 1]
        pick_local = np.argsort(-scores)[:batch_size]
        for idx in pick_local:
            doc_i = rem[int(idx)]
            seen.add(doc_i)
            order.append(doc_i)
            labeled.append(doc_i)
    return order


def _protocol_tfidf_scores(rev: dict, pool_pmids: List[str], records: Dict[str, dict]) -> Dict[str, float]:
    proto = rev["protocol"]
    query = (
        f"{rev['title']} {proto.get('population', '')} {proto.get('intervention', '')} "
        f"{proto.get('comparator', '')} {proto.get('outcome', '')} {proto.get('study_design', '')}"
    )
    docs = [f"{records[p]['title']}. {records[p]['abstract']}" for p in pool_pmids]
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words="english")
    mat = vec.fit_transform([query] + docs)
    sims = cosine_similarity(mat[1:], mat[0:1]).ravel()
    return {p: float(s) for p, s in zip(pool_pmids, sims)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline & quality audit on benchmarks/synth_realistic_v1/.")
    parser.add_argument("--benchmark-dir", type=pathlib.Path, default=pathlib.Path("benchmarks/synth_realistic_v1"))
    parser.add_argument("--with-medcpt", action="store_true", help="Also score with local ncbi/MedCPT-Cross-Encoder.")
    parser.add_argument("--n-seeds", type=int, default=8)
    parser.add_argument("--output-json", type=pathlib.Path, default=pathlib.Path("benchmarks/synth_realistic_v1/baseline_diagnostic.json"))
    args = parser.parse_args()

    bdir = args.benchmark_dir
    manifest = load_benchmark_manifest(bdir / "manifest.json")

    medcpt_bundle = None
    if args.with_medcpt:
        from run_neural_reranker import build_protocol_query, load_cross_encoder, score_pool_cross_encoder

        medcpt_bundle = load_cross_encoder("ncbi/MedCPT-Cross-Encoder", device="auto")

    results: Dict[str, dict] = {}
    for rev in manifest["reviews"]:
        rid = rev["review_id"]
        axis = rev["primary_subgroup_axis"]
        pool = load_pool_pmids(bdir / rev["pool_pmids_file"])
        with gzip.open(bdir / rev["records_file"], "rt", encoding="utf-8") as fh:
            records = json.load(fh)
        with gzip.open(bdir / rev["seeds_file"], "rt", encoding="utf-8") as fh:
            seeds = {s["pmid"]: s for s in json.load(fh)}

        # 1. Corpus quality & anti-leakage audit
        wc_by_style: Dict[str, List[int]] = {}
        n_leaks = 0
        src_counts = Counter()
        titles = set()
        for p in pool:
            rec = records[p]
            titles.add(rec["title"].lower().strip())
            src_counts[rec.get("renderer_source", "unknown")] += 1
            st = seeds[p]["reporting_style"]
            wc_by_style.setdefault(st, []).append(len(rec["abstract"].split()))
            low = f"{rec['title']} {rec['abstract']}".lower()
            if any(tok in low for tok in FORBIDDEN_LEAK_TOKENS):
                n_leaks += 1

        quality = {
            "n_records": len(pool),
            "n_unique_titles": len(titles),
            "n_forbidden_token_leaks": n_leaks,
            "renderer_sources": dict(src_counts),
            "mean_abstract_words_by_style": {k: round(float(np.mean(v)), 1) for k, v in sorted(wc_by_style.items())},
        }

        # 2. Protocol TF-IDF
        pt_scores = _protocol_tfidf_scores(rev, pool, records)
        ev_pt = evaluate_score_map(rev, pool, pt_scores)

        # 3. Seeded TF-IDF greedy_max (seeded from dominant subgroup, mirroring ccby_v1 diagnostic)
        in_counts = rev["subgroup_axes"][axis]["in_pool_trial_counts"]
        dom_sub = max(in_counts.items(), key=lambda kv: kv[1])[0]
        dom_pmids = [tr["pmids"][0] for tr in rev["trials"] if tr["subgroups"][axis] == dom_sub]
        pmid_to_idx = {p: i for i, p in enumerate(pool)}
        pos_set = {tr["pmids"][0] for tr in rev["trials"]}
        y = np.array([1 if p in pos_set else 0 for p in pool], dtype=int)
        texts = [f"{records[p]['title']}. {records[p]['abstract']}" for p in pool]

        seed_pmids_list = dom_pmids[: args.n_seeds]
        greedy_by_k: Dict[str, List[dict]] = {"K=25": [], "K=50": [], "K=100": []}
        for sp in seed_pmids_list:
            order = _tfidf_greedy_order(texts, y, pmid_to_idx[sp], batch_size=10)
            for kf in (25, 50, 100):
                ev = evaluate_benchmark_order(
                    rev, pool, order, seed_pmids=[sp], rate=(kf + 0.001) / len(pool), axis=axis, min_trials_primary=3
                )
                greedy_by_k[f"K={kf}"].append(ev)

        greedy_summary = {}
        for klabel, evs in greedy_by_k.items():
            sub_keys = sorted(evs[0]["trial_sub_recs"].keys())
            sub_means = {g: round(float(np.mean([e["trial_sub_recs"][g] for e in evs])), 4) for g in sub_keys}
            ge3 = [g for g, c in in_counts.items() if c >= 3]
            worst_g, worst_v = min(((g, sub_means[g]) for g in ge3), key=lambda kv: kv[1])
            greedy_summary[klabel] = {
                "trial_rec": round(float(np.mean([e["trial_rec"] for e in evs])), 4),
                "sub_ge3": round(float(np.mean([e["trial_mean_sub_ge3"] for e in evs])), 4),
                "worst_ge3_group": worst_g,
                "worst_ge3_val": round(float(worst_v), 4),
                "small_missed": round(float(np.mean([e["small_groups_missed"] for e in evs])), 4),
                "abs_effect_error": round(float(np.nanmean([e["synthesis"]["abs_effect_error"] for e in evs])), 4),
                "sub_means": sub_means,
            }
        greedy_avg_sub = round(float(np.mean([greedy_summary[k]["sub_ge3"] for k in ("K=25", "K=50", "K=100")])), 4)

        entry = {
            "review_id": rid,
            "primary_axis": axis,
            "protocol_disclosed": rev["protocol_disclosure"]["primary_axis_values_named_in_protocol"],
            "quality": quality,
            "protocol_tfidf": ev_pt,
            "tfidf_greedy_max": {
                "dominant_seed_group": dom_sub,
                "n_seeds": len(seed_pmids_list),
                "avgK_sub_ge3": greedy_avg_sub,
                "budgets": greedy_summary,
            },
        }

        if medcpt_bundle is not None:
            query = build_protocol_query(rev, mode="picos")
            mc_scores = score_pool_cross_encoder(
                "ncbi/MedCPT-Cross-Encoder",
                query,
                pool,
                records,
                batch_size=64,
                max_length=512,
                loaded_bundle=medcpt_bundle,
            )
            entry["medcpt_ce_picos"] = evaluate_score_map(rev, pool, mc_scores)

        results[rid] = entry
        print(
            f"\n=== {rid} (disclosed={entry['protocol_disclosed']}, leaks={n_leaks}, uniq_titles={len(titles)}/{len(pool)}) ===",
            flush=True,
        )
        print(f"  Mean words by style: {quality['mean_abstract_words_by_style']}")
        print(
            f"  TF-IDF greedy_max: avgK_sub={greedy_avg_sub:.1%} | "
            f"K25={greedy_summary['K=25']['sub_ge3']:.1%} (worst={greedy_summary['K=25']['worst_ge3_group']} {greedy_summary['K=25']['worst_ge3_val']:.1%}) | "
            f"K50={greedy_summary['K=50']['sub_ge3']:.1%} (worst={greedy_summary['K=50']['worst_ge3_group']} {greedy_summary['K=50']['worst_ge3_val']:.1%})"
        )
        print(f"  TF-IDF greedy K50 sub_means: {greedy_summary['K=50']['sub_means']}")
        if "medcpt_ce_picos" in entry:
            mc = entry["medcpt_ce_picos"]
            print(
                f"  MedCPT-CE (PICOS): avgK_sub={mc['primary_mean_sub_ge3_K25_50_100']:.1%} | "
                f"K25={mc['budgets']['K=25']['sub_ge3']:.1%} | K50={mc['budgets']['K=50']['sub_ge3']:.1%} "
                f"(worst={mc['budgets']['K=50']['worst_ge3_group']} {mc['budgets']['K=50']['worst_ge3_val']:.1%})"
            )

    args.output_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved synthetic baseline diagnostic -> {args.output_json}")


if __name__ == "__main__":
    main()
