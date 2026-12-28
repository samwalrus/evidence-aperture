"""Unit tests for the Causal Attribute-Seed -> Realistic Abstract synthetic benchmark."""

from __future__ import annotations

import gzip
import json
import pathlib

import numpy as np
import pytest

from evidence_aperture.benchmark import (
    evaluate_benchmark_order,
    load_benchmark_manifest,
    load_pool_pmids,
    validate_review_record,
)
from evidence_aperture.synthetic_papers import (
    build_all_scenario_seeds,
    build_render_prompt,
    export_synthetic_benchmark,
    render_template_record,
    validate_rendered_record,
)


def test_causal_seed_generation_structure_and_determinism():
    seeds_a, man_a = build_all_scenario_seeds(n_total=400, n_hard_neg=100, base_seed=2026)
    seeds_b, man_b = build_all_scenario_seeds(n_total=400, n_hard_neg=100, base_seed=2026)

    assert len(man_a["reviews"]) == 4
    assert [r["review_id"] for r in man_a["reviews"]] == [
        "SYN01_CARDIO_SETTING",
        "SYN02_ONCO_FORMULATION",
        "SYN03_NEURO_HARM_SIGNAL",
        "SYN04_RESP_DESIGN_NOISE",
    ]
    # Exact reproducibility
    for rid in seeds_a:
        assert [s.pmid for s in seeds_a[rid]] == [s.pmid for s in seeds_b[rid]]
        assert [s.true_effect for s in seeds_a[rid]] == [s.true_effect for s in seeds_b[rid]]

    # Check exact role counts & protocol disclosure flags
    disclosed = {r["review_id"]: r["protocol_disclosure"]["primary_axis_values_named_in_protocol"] for r in man_a["reviews"]}
    assert disclosed["SYN01_CARDIO_SETTING"] is False
    assert disclosed["SYN02_ONCO_FORMULATION"] is True
    assert disclosed["SYN03_NEURO_HARM_SIGNAL"] is False
    assert disclosed["SYN04_RESP_DESIGN_NOISE"] is False

    for rev in man_a["reviews"]:
        rid = rev["review_id"]
        sc = seeds_a[rid]
        assert len(sc) == 400
        assert sum(1 for s in sc if s.record_role == "relevant") == 40
        assert sum(1 for s in sc if s.record_role == "hard_negative") == 100
        assert sum(1 for s in sc if s.record_role == "background") == 260
        errs = validate_review_record(rev, pool_pmids=[s.pmid for s in sc], min_pool_size=250, min_recovery_rate=0.99)
        assert errs == [], f"{rid} failed validation: {errs}"


def test_anti_leakage_validator_catches_schema_and_ai_leaks():
    seeds, _ = build_all_scenario_seeds(n_total=400, n_hard_neg=100)
    s0 = next(s for s in seeds["SYN01_CARDIO_SETTING"] if s.record_role == "relevant")

    # Good template abstract passes validation
    rng = np.random.default_rng(1)
    title, abstract = render_template_record(s0, rng)
    assert validate_rendered_record(title, abstract, s0) == []

    # Leaking a raw subgroup label fails validation
    errs_tok = validate_rendered_record(title, abstract + " This trial is rural_lmic_sparse.", s0)
    assert any("leaked_token" in e for e in errs_tok)

    # Leaking meta-AI phrasing fails validation
    errs_ai = validate_rendered_record(title, abstract + " Note this is a simulated study.", s0)
    assert "meta_ai_leak" in errs_ai

    # Prompt itself must not expose the raw subgroup identifier string
    prompt = build_render_prompt(s0, "Hypertension polypill")
    assert s0.true_subgroup not in prompt


def test_export_and_evaluate_drop_in_compatibility(tmp_path: pathlib.Path):
    seeds, manifest = build_all_scenario_seeds(n_total=400, n_hard_neg=100)
    rng = np.random.default_rng(42)
    rendered = {}
    for rid, sc_list in seeds.items():
        rendered[rid] = {}
        for s in sc_list:
            t, a = render_template_record(s, rng)
            rendered[rid][s.pmid] = {"pmid": s.pmid, "title": t, "abstract": a, "pub_year": s.pub_year}

    export_synthetic_benchmark(
        tmp_path,
        seeds,
        manifest,
        rendered,
        renderer_meta={"backend": "template", "model": "test"},
    )
    loaded = load_benchmark_manifest(tmp_path / "manifest.json")
    assert len(loaded["reviews"]) == 4

    # Verify SYN03_NEURO_HARM_SIGNAL has 4 subgroups >=3 trials + 1 small (2-trial) subgroup + meta-analysis!
    rev3 = next(r for r in loaded["reviews"] if r["review_id"] == "SYN03_NEURO_HARM_SIGNAL")
    pool = load_pool_pmids(tmp_path / rev3["pool_pmids_file"])
    # Rank dominant diabetic_neuropathy_adult trials first -> misses elderly_ckd_frailty & pediatric!
    dom_pmids = {tr["pmids"][0] for tr in rev3["trials"] if tr["subgroups"]["patient_subpopulation"] == "diabetic_neuropathy_adult"}
    order = sorted(range(len(pool)), key=lambda idx: (0 if pool[idx] in dom_pmids else 1, idx))
    ev = evaluate_benchmark_order(
        rev3, pool, order, seed_pmids=[], rate=25.001 / len(pool), axis="patient_subpopulation", min_trials_primary=3
    )
    assert ev["trial_sub_recs"]["diabetic_neuropathy_adult"] == pytest.approx(1.0)
    assert ev["trial_sub_recs"]["elderly_ckd_frailty"] == pytest.approx(0.0)
    assert ev["small_groups_total"] == 1
    assert ev["small_groups_missed"] == 1
    assert ev["synthesis"]["available"] is True
    # Missing the positive-harm elderly CKD subgroup shifts pooled effect away from true overall pooled effect
    assert ev["synthesis"]["abs_effect_error"] > 0.05

    # Verify records gzip file is readable
    with gzip.open(tmp_path / rev3["records_file"], "rt", encoding="utf-8") as fh:
        recs = json.load(fh)
    assert len(recs) == 400


def test_committed_synth_realistic_v1_corpus_integrity():
    """Verify the committed locally-generated 1,600-abstract benchmark passes all integrity & anti-leakage checks."""
    from evidence_aperture.synthetic_papers import FORBIDDEN_LEAK_TOKENS

    bdir = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "synth_realistic_v1"
    manifest = load_benchmark_manifest(bdir / "manifest.json")
    assert manifest["license"] == "CC-BY-4.0"
    assert len(manifest["reviews"]) == 4
    assert all(v == 0 for v in manifest["renderer"]["template_fallbacks"].values())

    total_recs = 0
    for rev in manifest["reviews"]:
        pool = load_pool_pmids(bdir / rev["pool_pmids_file"])
        errs = validate_review_record(rev, pool_pmids=pool, min_pool_size=250, min_recovery_rate=0.99)
        assert errs == [], f"{rev['review_id']} validation errors: {errs}"
        with gzip.open(bdir / rev["records_file"], "rt", encoding="utf-8") as fh:
            recs = json.load(fh)
        assert set(recs.keys()) == set(pool)
        total_recs += len(recs)
        # Anti-position-leak & anti-ID-leak checks: relevant papers must be mixed throughout BOTH pool order AND numeric ID order
        pos_pmids = {p for tr in rev["trials"] for p in tr["in_pool_pmids"]}
        pos_idx = [i for i, p in enumerate(pool) if p in pos_pmids]
        assert max(pos_idx) > 250, f"{rev['review_id']} relevant records clustered at top of pool!"
        assert 120.0 <= float(np.mean(pos_idx)) <= 280.0, f"{rev['review_id']} skewed position mean {np.mean(pos_idx)}"
        sorted_ids = sorted(pool, key=int)
        id_ranks = [sorted_ids.index(p) for p in pos_pmids]
        assert max(id_ranks) > 250, f"{rev['review_id']} relevant records hold the lowest numeric IDs!"
        assert 120.0 <= float(np.mean(id_ranks)) <= 280.0, f"{rev['review_id']} skewed numeric ID mean {np.mean(id_ranks)}"

        import re as _re
        for pmid, rec in recs.items():
            low = f"{rec['title']} {rec['abstract']}".lower()
            for tok in FORBIDDEN_LEAK_TOKENS:
                assert tok not in low, f"Leaked token '{tok}' in {rev['review_id']} {pmid}"
            assert not _re.search(r"syn0[1-4]-[a-z]+-\d+", low), f"Acronym leak in {rev['review_id']} {pmid}"
    assert total_recs == 1600

