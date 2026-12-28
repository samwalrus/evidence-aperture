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
    """Verify every committed review in benchmarks/ccby_v1/ passes strict schema, license & link-consistency gates."""
    from collections import Counter
    from evidence_aperture.benchmark import load_benchmark_manifest

    bdir = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "ccby_v1"
    manifest = load_benchmark_manifest(bdir / "manifest.json")
    assert manifest["license"] == "CC-BY-4.0"
    assert len(manifest["reviews"]) == 31

    splits = {"pre_cutoff": 0, "post_cutoff": 0}
    eval_splits = Counter()
    for rev in manifest["reviews"]:
        splits[rev["temporal_split"]] += 1
        eval_splits[rev["eval_split"]] += 1
        pool_path = bdir / rev["pool_pmids_file"]
        assert pool_path.exists(), f"Missing pool file {pool_path}"
        pool = load_pool_pmids(pool_path)
        pool_set = set(pool)
        errs = validate_review_record(rev, pool_pmids=pool, min_pool_size=250, min_recovery_rate=0.80)
        assert errs == [], f"Validation errors for {rev['review_id']}: {errs}"

        # Primary axis metadata & exact count consistency
        ax = rev["primary_subgroup_axis"]
        ax_obj = rev["subgroup_axes"][ax]
        assert ax_obj.get("axis_type"), f"{rev['review_id']} missing axis_type"
        assert ax_obj.get("source_sentence"), f"{rev['review_id']} missing source_sentence"
        assert "protocol_disclosure" in rev, f"{rev['review_id']} missing protocol_disclosure"

        in_counts = ax_obj["in_pool_trial_counts"]
        actual_in_counts = Counter(
            tr["subgroups"][ax] for tr in rev["trials"] if tr["in_pubmed_pool"]
        )
        assert dict(actual_in_counts) == in_counts, f"{rev['review_id']} in_pool_trial_counts mismatch"
        n_ge3 = sum(1 for v in in_counts.values() if v >= 3)
        assert n_ge3 >= 2, f"{rev['review_id']} axis '{ax}' has only {n_ge3} subgroups with >=3 in-pool trials"

        # Verify pool_stats and in_pool_pmids agree strictly with trials & pool
        ps = rev["pool_stats"]
        assert ps["pool_size"] == len(pool)
        assert ps["total_included_trials_all"] == len(rev["trials"])
        assert ps["trials_in_pool"] == sum(1 for tr in rev["trials"] if tr["in_pubmed_pool"])
        pmid_to_trials: dict[str, list[str]] = {}
        for tr in rev["trials"]:
            expected_in = sorted((str(p) for p in tr["pmids"] if str(p) in pool_set), key=lambda x: (len(x), x))
            assert tr["in_pool_pmids"] == expected_in
            assert tr["in_pubmed_pool"] == (len(expected_in) > 0)
            for p in expected_in:
                pmid_to_trials.setdefault(p, []).append(tr["trial_id"])
        assert ps["distinct_in_pool_papers"] == len(pmid_to_trials)
        # Guard against multi-trial fuzzy-matching explosions (e.g. old CD015364 / CD004065 bugs)
        shared = {p: ts for p, ts in pmid_to_trials.items() if len(ts) > 1}
        assert len(shared) <= 5, f"{rev['review_id']} has suspiciously many shared PMIDs: {shared}"
        for p, ts in shared.items():
            assert len(ts) <= 3, f"{rev['review_id']} PMID {p} linked to >3 trials: {ts}"

    assert splits == {"pre_cutoff": 10, "post_cutoff": 21}
    assert eval_splits == {
        "dev_6_probed": 6,
        "test_14_unseen_by_llm": 14,
        "test_2026_untouched": 11,
    }


def test_standalone_pubmed_xml_parser_and_strict_llm_evaluator():
    """Verify standalone NCBI XML parser and strict zero-missing enforcement in run_llm_ranker."""
    import sys

    exp_dir = pathlib.Path(__file__).resolve().parents[1] / "experiments"
    sys.path.insert(0, str(exp_dir))
    from fetch_ccby_pilot_abstracts import parse_pubmed_xml_articles
    from run_llm_ranker import evaluate_score_map, score_memorization_against_truth

    xml_sample = b"""<PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>12345</PMID>
          <Article>
            <Journal><Title>Test Journal</Title><JournalIssue><PubDate><Year>2026</Year></PubDate></JournalIssue></Journal>
            <ArticleTitle>Trial A title.</ArticleTitle>
            <Abstract><AbstractText Label="METHODS">Randomized trial.</AbstractText></Abstract>
          </Article>
        </MedlineCitation>
        <PubmedData><ArticleIdList><ArticleId IdType="doi">10.1000/test</ArticleId></ArticleIdList></PubmedData>
      </PubmedArticle>
    </PubmedArticleSet>"""
    parsed = parse_pubmed_xml_articles(xml_sample)
    assert "12345" in parsed
    assert parsed["12345"]["doi"] == "10.1000/test"
    assert "METHODS: Randomized trial." in parsed["12345"]["abstract"]

    rev = _sample_review()
    rev["primary_subgroup_axis"] = "setting"
    rev["subgroup_axes"]["setting"]["in_pool_trial_counts"] = {"HIC": 4, "LMIC": 3, "Rare": 2}
    rev["pool_stats"] = {"trials_in_pool": 9}
    pool = [str(i) for i in range(1, 101)]
    incomplete_scores = {str(i): 50.0 for i in range(1, 99)}
    with pytest.raises(ValueError, match="unscored pool records"):
        evaluate_score_map(rev, pool, incomplete_scores)

    full_scores = {str(i): (95.0 if i <= 10 else 10.0) for i in range(1, 101)}
    res = evaluate_score_map(rev, pool, full_scores, fixed_ks=(25, 50))
    assert res["records_scored"] == 100
    assert res["records_missing"] == 0
    assert res["primary_mean_sub_ge3_K25_50_100"] == pytest.approx(1.0)

    mem = score_memorization_against_truth(["T1", "Bogus 2099"], rev)
    assert mem["n_recalled"] == 2
    assert mem["n_matched_truth"] == 0  # "T1" is <3 chars; check realistic author-year:
    rev2 = {"trials": [{"trial_id": "Neal 2021"}, {"trial_id": "Chang 2006"}]}
    mem2 = score_memorization_against_truth(["Neal 2021", "Fake 1999"], rev2)
    assert mem2["n_matched_truth"] == 1


def test_step3_rate_limiter_and_tiebreak_helpers():
    """Verify retryDelay parsing and tie-breaking monotonicity in Step-3 ranker scripts."""
    import sys

    exp_dir = pathlib.Path(__file__).resolve().parents[1] / "experiments"
    sys.path.insert(0, str(exp_dir))
    from run_llm_ranker import _parse_retry_delay_seconds
    from run_neural_reranker import blend_tiebreak

    assert _parse_retry_delay_seconds('{"retryDelay": "28.5s"}') == pytest.approx(28.5)
    assert _parse_retry_delay_seconds("Please retry in 14s.") == pytest.approx(14.0)
    assert _parse_retry_delay_seconds("no delay here") is None

    pmids = ["1", "2", "3", "4"]
    base = {"1": 95.0, "2": 95.0, "3": 90.0, "4": 40.0}
    rerank = {"1": -2.0, "2": 3.0, "3": 5.0, "4": 10.0}

    exact = blend_tiebreak(base, rerank, pmids, mode="exact_tie")
    # Strict ordering from base preserved (1,2 > 3 > 4), tie between 1 and 2 broken by rerank (2 > 1)
    assert exact["2"] > exact["1"] > exact["3"] > exact["4"]

    top90 = blend_tiebreak(base, rerank, pmids, mode="top_group", top_threshold=90.0)
    # Inside >=90 (1,2,3), rerank takes over (3 > 2 > 1), all strictly above 4
    assert top90["3"] > top90["2"] > top90["1"] > top90["4"]


def test_step3_dev_scores_zero_test_peeking_and_zero_abstracts():
    """Verify every committed dev_*_scores directory touches ONLY dev_6_probed and stores zero abstracts."""
    import gzip
    import json
    from evidence_aperture.benchmark import load_benchmark_manifest

    bdir = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "ccby_v1"
    manifest = load_benchmark_manifest(bdir / "manifest.json")
    dev_ids = {r["review_id"] for r in manifest["reviews"] if r["eval_split"] == "dev_6_probed"}
    assert len(dev_ids) == 6

    forbidden = {"abstract", "title", "full_text", "body_text"}
    score_dirs = sorted(bdir.glob("dev_*_scores"))
    assert len(score_dirs) >= 5, f"Expected Step-3 dev score dirs, found {score_dirs}"
    for sdir in score_dirs:
        files = sorted(sdir.glob("*.scores.json.gz"))
        assert files, f"No score maps in {sdir}"
        for fpath in files:
            with gzip.open(fpath, "rt", encoding="utf-8") as fh:
                blob = json.load(fh)
            assert blob["review_id"] in dev_ids, f"Test split leakage in {fpath}: {blob['review_id']}"
            assert not (set(blob.keys()) & forbidden), f"Forbidden text key in {fpath}"

    comp = json.loads((bdir / "dev_step3_ranker_comparison.json").read_text(encoding="utf-8"))
    assert set(comp["dev_reviews"]) == dev_ids
    for method, per_rev in comp["per_review"].items():
        assert set(per_rev.keys()).issubset(dev_ids), f"Test leakage in {method}: {set(per_rev.keys()) - dev_ids}"

    # Verify clinical propositionalization tables, declared-facet tags & study JSONs touch ONLY dev_6_probed
    for tdir_name, glob_pat in (
        ("dev_llama31_8b_clinical_tables", "*.clinical.json.gz"),
        ("dev_llama31_8b_honest_tags", "*.declared_tags.json.gz"),
        ("dev_llama31_8b_ceiling_tags", "*.declared_tags.json.gz"),
    ):
        tdir = bdir / tdir_name
        if tdir.exists():
            for fpath in sorted(tdir.glob(glob_pat)):
                with gzip.open(fpath, "rt", encoding="utf-8") as fh:
                    blob = json.load(fh)
                assert blob["review_id"] in dev_ids, f"Test split leakage in {fpath}: {blob['review_id']}"
                assert not (set(blob.keys()) & forbidden), f"Forbidden text key in {fpath}"

    ceil_path = bdir / "dev6_ceiling_facets.json"
    if ceil_path.exists():
        cblob = json.loads(ceil_path.read_text(encoding="utf-8"))
        assert set(cblob["reviews"].keys()) == dev_ids, "dev6_ceiling_facets.json must cover strictly dev_6_probed"

    honest_path = bdir / "honest_declared_facets.json"
    if honest_path.exists():
        hblob = json.loads(honest_path.read_text(encoding="utf-8"))
        all_ids = {r["review_id"] for r in manifest["reviews"]}
        assert set(hblob["reviews"].keys()) == all_ids, "honest_declared_facets.json must cover all 31 reviews"

    for sp in sorted(bdir.glob("dev_*_study.json")):
        sblob = json.loads(sp.read_text(encoding="utf-8"))
        if "per_review" in sblob:
            assert set(sblob["per_review"].keys()).issubset(dev_ids), f"Test leakage in {sp.name}"
        if "arms" in sblob:
            for arm_name, arm_blob in sblob["arms"].items():
                if "per_review" in arm_blob:
                    assert set(arm_blob["per_review"].keys()).issubset(dev_ids), f"Test leakage in {sp.name}:{arm_name}"




