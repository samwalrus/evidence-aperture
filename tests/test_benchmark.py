"""Unit tests for the CC-BY clinical-subgroup benchmark schema, validator, and meta-analysis evaluator."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from evidence_aperture.benchmark import (
    dersimonian_laird,
    evaluate_benchmark_order,
    load_pool_pmids,
    save_pool_pmids,
    se_from_ci,
    validate_review_record,
)


def _sample_review():
    return {
        "review_id": "TEST_REV_1",
        "pmcid": "PMC99999999",
        "pmid": "99999999",
        "doi": "10.1234/test.1",
        "title": "Test CC-BY Intervention Review",
        "journal": "Test Open Med",
        "pub_date": "2026-10-01",
        "license": "CC-BY-4.0",
        "temporal_split": "post_cutoff",
        "protocol": {
            "population": "Adults with condition X",
            "intervention": "Drug A",
            "comparator": "Placebo or active control",
            "outcome": "Symptom score",
            "study_design": "RCT",
        },
        "pubmed_query": {
            "query_chunks": ["(condition X) AND (Drug A) AND 1900/01/01:2026/01/01[dp]"],
            "date_from": "1900-01-01",
            "date_to": "2026-01-01",
        },
        "subgroup_axes": {
            "setting": {
                "description": "Clinical setting (HIC vs LMIC vs Rare)",
                "pre_specified": True,
                "published_interaction_p": 0.02,
            }
        },
        "trials": [
            # HIC: 4 trials (T1 has 2 papers!)
            {"trial_id": "T1", "pmids": ["1", "2"], "in_pubmed_pool": True, "subgroups": {"setting": "HIC"},
             "primary_outcome": {"effect_measure": "md", "effect": -1.0, "se": 0.2, "n_participants": 400}},
            {"trial_id": "T2", "pmids": ["3"], "in_pubmed_pool": True, "subgroups": {"setting": "HIC"},
             "primary_outcome": {"effect_measure": "md", "effect": -0.8, "se": 0.25, "n_participants": 300}},
            {"trial_id": "T3", "pmids": ["4"], "in_pubmed_pool": True, "subgroups": {"setting": "HIC"},
             "primary_outcome": {"effect_measure": "md", "effect": -1.1, "se": 0.2, "n_participants": 350}},
            {"trial_id": "T4", "pmids": ["5"], "in_pubmed_pool": True, "subgroups": {"setting": "HIC"},
             "primary_outcome": {"effect_measure": "md", "effect": -0.9, "se": 0.3, "n_participants": 250}},
            # LMIC: 3 trials
            {"trial_id": "T5", "pmids": ["6"], "in_pubmed_pool": True, "subgroups": {"setting": "LMIC"},
             "primary_outcome": {"effect_measure": "md", "effect": 0.3, "se": 0.4, "n_participants": 100}},
            {"trial_id": "T6", "pmids": ["7"], "in_pubmed_pool": True, "subgroups": {"setting": "LMIC"},
             "primary_outcome": {"effect_measure": "md", "effect": 0.2, "se": 0.45, "n_participants": 90}},
            {"trial_id": "T7", "pmids": ["8"], "in_pubmed_pool": True, "subgroups": {"setting": "LMIC"},
             "primary_outcome": {"effect_measure": "md", "effect": 0.4, "se": 0.5, "n_participants": 80}},
            # Rare: 2 trials (<3 small subgroup)
            {"trial_id": "T8", "pmids": ["9"], "in_pubmed_pool": True, "subgroups": {"setting": "Rare"},
             "primary_outcome": {"effect_measure": "md", "effect": 0.9, "se": 0.5, "n_participants": 60}},
            {"trial_id": "T9", "pmids": ["10"], "in_pubmed_pool": True, "subgroups": {"setting": "Rare"},
             "primary_outcome": {"effect_measure": "md", "effect": 0.8, "se": 0.55, "n_participants": 50}},
        ],
    }


def test_dersimonian_laird_homogeneous_and_heterogeneous():
    # Homogeneous: tau2 == 0, RE == FE
    ma_hom = dersimonian_laird([-1.0, -1.0, -1.0], [0.2, 0.4, 0.5])
    assert ma_hom.tau2 == pytest.approx(0.0, abs=1e-12)
    assert ma_hom.i2 == pytest.approx(0.0, abs=1e-12)
    assert ma_hom.pooled_re == pytest.approx(-1.0, abs=1e-12)
    assert ma_hom.pooled_fe == pytest.approx(-1.0, abs=1e-12)

    # Heterogeneous: tau2 > 0, smaller studies get relatively higher weight under RE than FE
    ma_het = dersimonian_laird([-1.0, -0.9, 0.5, 0.6], [0.1, 0.1, 0.5, 0.5])
    assert ma_het.tau2 > 0.0
    assert ma_het.i2 > 50.0
    re_small_share = float(np.sum(ma_het.weights_re[2:]) / np.sum(ma_het.weights_re))
    fe_small_share = float(np.sum(ma_het.weights_fe[2:]) / np.sum(ma_het.weights_fe))
    assert re_small_share > fe_small_share


def test_se_from_ci_roundtrip():
    eff, se = se_from_ci(0.50, 0.90, log_scale=True)
    assert math.exp(eff - 1.96 * se) == pytest.approx(0.50, rel=1e-6)
    assert math.exp(eff + 1.96 * se) == pytest.approx(0.90, rel=1e-6)


def test_validator_catches_non_ccby_and_leaked_abstract():
    rev = _sample_review()
    pool = [str(i) for i in range(1, 351)]
    assert validate_review_record(rev, pool_pmids=pool) == []

    bad_lic = dict(rev, license="CC-BY-NC-4.0")
    errs_lic = validate_review_record(bad_lic, pool_pmids=pool)
    assert any("CC-BY" in e for e in errs_lic)

    bad_abs = dict(rev, abstract="Leaked copyrighted abstract text")
    errs_abs = validate_review_record(bad_abs, pool_pmids=pool)
    assert any("Forbidden" in e for e in errs_abs)


def test_evaluate_benchmark_order_dedup_and_info_share():
    rev = _sample_review()
    pool = [str(i) for i in range(1, 101)]  # 100 PMIDs
    # Order puts HIC trials (PMIDs 1..5) first, misses all LMIC (6..8) and Rare (9..10) at 10% budget
    order = list(range(100))
    # Seed is PMID "1" (one of T1's two reports; PMID "2" is also T1 -> T1 is excluded from post-seed trials!)
    res = evaluate_benchmark_order(rev, pool, order, seed_pmids=["1"], rate=0.05, axis="setting", min_trials_primary=3)

    # At k=5, PMIDs 1..5 are screened -> HIC non-seed trials T2, T3, T4 = 3/3 (100%); LMIC = 0/3 (0%); Rare = 0/2 (missed!)
    assert res["trial_sub_recs"]["HIC"] == pytest.approx(1.0)
    assert res["trial_sub_recs"]["LMIC"] == pytest.approx(0.0)
    assert res["trial_sub_recs"]["Rare"] == pytest.approx(0.0)
    # Primary >=3 subgroups are HIC (4 trials) and LMIC (3 trials) -> mean = 0.5
    assert res["trial_mean_sub_ge3"] == pytest.approx(0.5)
    assert res["small_groups_total"] == 1
    assert res["small_groups_missed"] == 1
    # Synthesis diagnostics: finding only HIC (-0.95) misses positive LMIC/Rare -> non-zero error & info share < 1
    assert res["synthesis"]["available"] is True
    assert 0.0 < res["synthesis"]["info_share_re_overall"] < 1.0
    assert res["synthesis"]["info_share_re_by_subgroup"]["HIC"] == pytest.approx(1.0)
    assert res["synthesis"]["info_share_re_by_subgroup"]["LMIC"] == pytest.approx(0.0)
    assert res["synthesis"]["abs_effect_error"] > 0.2


def test_pool_pmid_gzip_roundtrip(tmp_path: pathlib.Path):
    p = tmp_path / "pool.txt.gz"
    n = save_pool_pmids(p, ["100", "2", "100", "45"])
    assert n == 3
    assert load_pool_pmids(p) == ["2", "45", "100"]


def test_committed_ccby_pilot_v1_manifest_is_valid():
    """Verify every committed review in benchmarks/ccby_pilot_v1/ passes strict CC-BY & pool integrity gates."""
    from evidence_aperture.benchmark import load_benchmark_manifest

    bdir = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "ccby_pilot_v1"
    manifest = load_benchmark_manifest(bdir / "manifest.json")
    assert manifest["license"] == "CC-BY-4.0"
    assert len(manifest["reviews"]) == 4

    for rev in manifest["reviews"]:
        pool_path = bdir / rev["pool_pmids_file"]
        assert pool_path.exists(), f"Missing pool file {pool_path}"
        pool = load_pool_pmids(pool_path)
        errs = validate_review_record(rev, pool_pmids=pool, min_pool_size=250, min_recovery_rate=0.80)
        assert errs == [], f"Validation errors for {rev['review_id']}: {errs}"


def test_committed_ccby_v1_manifest_is_valid():
    """Verify every committed review in the 20-review benchmarks/ccby_v1/ passes strict gates."""
    from evidence_aperture.benchmark import load_benchmark_manifest

    bdir = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "ccby_v1"
    manifest = load_benchmark_manifest(bdir / "manifest.json")
    assert manifest["license"] == "CC-BY-4.0"
    assert len(manifest["reviews"]) == 20

    splits = {"pre_cutoff": 0, "post_cutoff": 0}
    for rev in manifest["reviews"]:
        splits[rev["temporal_split"]] += 1
        pool_path = bdir / rev["pool_pmids_file"]
        assert pool_path.exists(), f"Missing pool file {pool_path}"
        pool = load_pool_pmids(pool_path)
        errs = validate_review_record(rev, pool_pmids=pool, min_pool_size=250, min_recovery_rate=0.80)
        assert errs == [], f"Validation errors for {rev['review_id']}: {errs}"
        # Every review's primary subgroup axis must have >= 2 qualifying (>= 3 trial) subgroups
        ax = rev["primary_subgroup_axis"]
        in_counts = rev["subgroup_axes"][ax]["in_pool_trial_counts"]
        n_ge3 = sum(1 for v in in_counts.values() if v >= 3)
        assert n_ge3 >= 2, f"{rev['review_id']} axis '{ax}' has only {n_ge3} subgroups with >=3 in-pool trials"

    assert splits == {"pre_cutoff": 10, "post_cutoff": 10}


