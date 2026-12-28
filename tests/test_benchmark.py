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

    for sp in sorted(bdir.glob("dev_*_study.json")) + [
        bdir / "dev_locked_protocol_rehearsal.json",
        bdir / "dev_lock_manifest.json",
    ]:
        if not sp.exists():
            continue
        sblob = json.loads(sp.read_text(encoding="utf-8"))
        if "per_review" in sblob:
            assert set(sblob["per_review"].keys()).issubset(dev_ids), f"Test leakage in {sp.name}"
        if "review_ids" in sblob:
            assert set(sblob["review_ids"]).issubset(dev_ids), f"Test leakage in {sp.name}"
        if "arms" in sblob:
            for arm_name, arm_blob in sblob["arms"].items():
                if "per_review" in arm_blob:
                    assert set(arm_blob["per_review"].keys()).issubset(dev_ids), f"Test leakage in {sp.name}:{arm_name}"

    dev_rk = bdir / "dev_locked_rankings.json.gz"
    if dev_rk.exists():
        with gzip.open(dev_rk, "rt", encoding="utf-8") as fh:
            rk_blob = json.load(fh)
        assert set(rk_blob["rankings"].keys()) == dev_ids, "dev_locked_rankings.json.gz must cover strictly dev_6_probed"


def test_evaluate_early_breadth_and_protocol_decision_outcomes():
    """Verify Early Breadth (K=5,10,15,20), 3-outcome Go/No-Go rule, and Turn-Taking recommendation clause."""
    from evidence_aperture.benchmark import evaluate_early_breadth, evaluate_protocol_decision

    rev = _sample_review()
    pool = [str(i) for i in range(1, 101)]  # PMIDs "1".."5" = HIC, "6".."8" = LMIC, "9".."10" = Rare

    # Monoculture order: puts HIC (idx 0..4) first, then negatives (10..29), then LMIC/Rare later
    order_mono = [0, 1, 2, 3, 4] + list(range(10, 30)) + [5, 6, 7, 8, 9] + list(range(30, 100))
    eb_mono = evaluate_early_breadth(rev, pool, order_mono, axis="setting", ks=(5, 10, 15, 20))
    assert eb_mono["n_strata"] == 3
    assert eb_mono["early_breadth_mean"] == pytest.approx(1.0 / 3.0)
    assert all(eb_mono["by_k"][k] == pytest.approx(1.0 / 3.0) for k in (5, 10, 15, 20))

    # Interleaved order: touches HIC (idx 0), LMIC (idx 5), AND 2-trial Rare (idx 8) in top 5!
    order_div = [0, 5, 8] + [i for i in range(100) if i not in {0, 5, 8}]
    eb_div = evaluate_early_breadth(rev, pool, order_div, axis="setting", ks=(5, 10, 15, 20))
    assert eb_div["n_strata"] == 3
    assert eb_div["early_breadth_mean"] == pytest.approx(1.0)

    # Truncated prefix invariance: passing order[:25] must match full order[:100] identically,
    # and a prefix with ZERO relevant hits must return 0.0 (never NaN or dropped strata!).
    from evidence_aperture.benchmark import evaluate_trial_utility_curves

    eb_mono_trunc = evaluate_early_breadth(rev, pool, order_mono[:25], axis="setting", ks=(5, 10, 15, 20))
    assert eb_mono_trunc["n_strata"] == 3
    assert eb_mono_trunc["early_breadth_mean"] == pytest.approx(eb_mono["early_breadth_mean"])
    c_full = evaluate_trial_utility_curves(rev, pool, order_mono, axis="setting", k_max=20)
    c_trunc = evaluate_trial_utility_curves(rev, pool, order_mono[:25], axis="setting", k_max=20)
    for key in ("rAUC_trial", "rU_aNDCG_trial", "rU_aNDCG_ge3_trial", "rU_temp_trial"):
        assert c_trunc[key] == pytest.approx(c_full[key])

    order_zero_hits = list(range(20, 45))  # strictly irrelevant PMIDs 21..45
    eb_zero = evaluate_early_breadth(rev, pool, order_zero_hits, axis="setting", ks=(5, 10, 15, 20))
    assert eb_zero["n_strata"] == 3
    assert eb_zero["early_breadth_mean"] == pytest.approx(0.0)
    c_zero = evaluate_trial_utility_curves(rev, pool, order_zero_hits, axis="setting", k_max=20)
    assert c_zero["rAUC_trial"] == pytest.approx(0.0)
    assert c_zero["rU_aNDCG_trial"] == pytest.approx(0.0)

    # 1. Go outcome: mean >= +0.05, CI_lo > 0, recall CI_lo > -0.05
    d_go = evaluate_protocol_decision(
        primary_diffs=[0.06, 0.08, 0.07, 0.09, 0.06, 0.07],
        trial_recall_diffs=[0.00, -0.01, 0.01, -0.01, 0.00, 0.01],
        vs_tt_gen_primary=[0.03, 0.04, 0.02, 0.03, 0.02, 0.04],
        vs_tt_facets_primary=[0.02, 0.03, 0.01, 0.02, 0.02, 0.03],
    )
    assert d_go["outcome"] == "go"
    assert d_go["beats_both_turn_taking_primary"] is True
    assert d_go["recommend_aperture_over_turn_taking"] is True

    # 2. Safeguard violation blocks Go (falls into inconclusive when CI_hi >= 0.05)
    d_unsafe = evaluate_protocol_decision(
        primary_diffs=[0.06, 0.08, 0.07, 0.09, 0.06, 0.07],
        trial_recall_diffs=[-0.07, -0.08, -0.06, -0.09, -0.07, -0.08],
    )
    assert d_unsafe["outcome"] == "inconclusive"

    # 3. No worthwhile gain: CI_hi < +0.05
    d_nogo = evaluate_protocol_decision(
        primary_diffs=[0.00, 0.01, -0.01, 0.01, 0.00, 0.01],
        trial_recall_diffs=[0.00] * 6,
    )
    assert d_nogo["outcome"] == "no_worthwhile_gain"

    # 4. Inconclusive: CI spans both 0 and +0.05, and turn-taking beats only 1 of 2 variants -> recommend simpler!
    d_inc = evaluate_protocol_decision(
        primary_diffs=[-0.04, 0.09, 0.01, 0.08, -0.02, 0.06],
        trial_recall_diffs=[0.00] * 6,
        vs_tt_gen_eb=[0.04, 0.05, 0.03, 0.04, 0.03, 0.05],
        vs_tt_facets_eb=[-0.02, 0.03, -0.01, 0.02, -0.01, 0.01],
    )
    assert d_inc["outcome"] == "inconclusive"
    assert d_inc["beats_both_turn_taking_early_breadth"] is False
    assert d_inc["recommend_aperture_over_turn_taking"] is False


def test_pre_lock_provenance_facet_match_and_split_guards():
    """Verify honest_facets_provenance.json, blind facet_match_coding.json, and MLX split guards."""
    import json
    import sys

    from evidence_aperture.benchmark import load_benchmark_manifest

    bdir = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "ccby_v1"
    manifest = load_benchmark_manifest(bdir / "manifest.json")
    all_ids = {r["review_id"] for r in manifest["reviews"]}
    by_split = {r["review_id"]: r["eval_split"] for r in manifest["reviews"]}

    # Provenance covers all 31 reviews with CC-BY excerpts and zero primary-study abstracts
    prov = json.loads((bdir / "honest_facets_provenance.json").read_text(encoding="utf-8"))
    assert prov.get("authoring_prompt") and prov.get("authoring_model")
    excerpts = prov["excerpts"]
    assert {item["review_id"] for item in excerpts} == all_ids
    for item in excerpts:
        assert item.get("title") and "objective_only" in item
        assert "abstract" not in item and "primary_studies" not in item
    assert sum(1 for item in excerpts if item.get("objective_only")) >= 20

    # Blind facet-match coding covers all 31 reviews and agrees with split counts
    fmc = json.loads((bdir / "facet_match_coding.json").read_text(encoding="utf-8"))
    assert set(fmc["reviews"].keys()) == all_ids
    dev_m = sum(1 for r, v in fmc["reviews"].items() if by_split[r] == "dev_6_probed" and v["facet_match"])
    test25_m = sum(1 for r, v in fmc["reviews"].items() if by_split[r] != "dev_6_probed" and v["facet_match"])
    test11_m = sum(1 for r, v in fmc["reviews"].items() if by_split[r] == "test_2026_untouched" and v["facet_match"])
    assert dev_m == 3 and test25_m == 15 and test11_m == 4
    for v in fmc["reviews"].values():
        assert isinstance(v["facet_match"], bool)
        assert v["match_strength"] in {"exact", "partial_same_axis", "orthogonal"}

    # Split guard in run_local_llm_propositionalize & run_locked_protocol strictly blocks Test unless unlocked
    exp_dir = pathlib.Path(__file__).resolve().parents[1] / "experiments"
    sys.path.insert(0, str(exp_dir))
    from run_local_llm_propositionalize import _select_reviews
    import run_locked_protocol as rlp

    assert len(_select_reviews(manifest, None, split="dev_6_probed", allow_test_split=False)) == 6
    with pytest.raises(PermissionError):
        _select_reviews(manifest, None, split="test_25", allow_test_split=False)
    with pytest.raises(PermissionError):
        _select_reviews(manifest, ["CD013696_PMC9009295"], split="dev_6_probed", allow_test_split=False)
    assert len(_select_reviews(manifest, None, split="test_25", allow_test_split=True)) == 25

    assert len(rlp._select_split_reviews(manifest, "dev_6_probed", unlock_test=False)) == 6
    with pytest.raises(PermissionError):
        rlp._select_split_reviews(manifest, "test_25", unlock_test=False)
    assert len(rlp._select_split_reviews(manifest, "test_25", unlock_test=True)) == 25
    # Verify label-stripping helper removes ground-truth trials completely
    stripped = rlp._strip_labels_for_blind_stage(manifest["reviews"][0])
    assert "trials" not in stripped and stripped["review_id"] == manifest["reviews"][0]["review_id"]


def test_refusal_fallback_cache_guard_and_2pass_fallback(tmp_path: pathlib.Path, monkeypatch):
    """Verify content-refusal isolation/fallback, upfront PubMed cache guard, and zero-API 2-pass fallback."""
    import gzip
    import json
    import sys
    from types import SimpleNamespace

    exp_dir = pathlib.Path(__file__).resolve().parents[1] / "experiments"
    sys.path.insert(0, str(exp_dir))
    import run_llm_ranker as rlr
    import run_locked_protocol as rlp

    # 1. Gemini safety/promptFeedback extraction raises ContentBlockedError (never KeyError)
    with pytest.raises(rlr.ContentBlockedError):
        rlr._extract_gemini_json_text({"promptFeedback": {"blockReason": "SAFETY"}})
    with pytest.raises(rlr.ContentBlockedError):
        rlr._extract_gemini_json_text({"candidates": [{"finishReason": "PROHIBITED_CONTENT"}]})
    with pytest.raises(rlr.ContentBlockedError):
        rlr._extract_gemini_json_text({"candidates": []})
    assert rlr._extract_gemini_json_text({"candidates": [{"content": {"parts": [{"text": '{"scores":[]}'}]}}]}) == '{"scores":[]}'

    # 2. Batch refusal isolates individual PMIDs -> title-only retry -> logged score 0
    pool = [str(i) for i in range(1, 21)]
    cache = {p: {"title": f"Trial {p} title", "abstract": f"Abstract text {p}"} for p in pool}
    cache["7"]["abstract"] = "SENSITIVE_ABSTRACT_ONLY"
    cache["13"]["title"] = "SENSITIVE_TITLE_AND_ABSTRACT"
    cache["13"]["abstract"] = "SENSITIVE_TITLE_AND_ABSTRACT"
    rev = _sample_review()

    def _mock_call(prompt: str, **kwargs):
        if "SENSITIVE_TITLE_AND_ABSTRACT" in prompt:
            raise rlr.ContentBlockedError("blocked_both")
        if "SENSITIVE_ABSTRACT_ONLY" in prompt:
            raise rlr.ContentBlockedError("blocked_abstract")
        import re
        pmids = re.findall(r"PMID:(\d+)", prompt)
        return {"scores": [{"pmid": pid, "score": 85 if pid == "7" else 60} for pid in pmids]}

    monkeypatch.setattr(rlr, "call_llm_json", _mock_call)
    blocked_log = tmp_path / "blocked.jsonl"
    scores = rlr.score_pool_one_pass(
        rev, pool, cache, provider="gemini", model="mock", base_url="",
        batch_size=20, max_abstract_chars=0, shuffle_seed=2000, workers=1,
        blocked_log=blocked_log,
    )
    assert len(scores) == 20
    assert scores["7"] == 85  # recovered cleanly via title-only fallback
    assert scores["13"] == 0  # title-only also blocked -> logged deterministic score 0
    assert all(scores[p] == 60 for p in pool if p not in {"7", "13"})
    entries = [json.loads(line) for line in blocked_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_pid = {e["pmid"]: e for e in entries}
    assert by_pid["7"]["fallback_stage"] == "title_only" and by_pid["7"]["score"] == 85
    assert by_pid["13"]["fallback_stage"] == "zero_score" and by_pid["13"]["score"] == 0

    # 3. Missing-PMID cache guard refuses to start before any API call
    bdir = tmp_path / "bench"
    (bdir / "pools").mkdir(parents=True)
    save_pool_pmids(bdir / "pools" / "r1.txt.gz", ["1", "2", "3"])
    save_pool_pmids(bdir / "pools" / "r2.txt.gz", ["4", "5", "6"])
    fake_revs = [
        {"review_id": "R1", "eval_split": "dev_6_probed", "pool_pmids_file": "pools/r1.txt.gz", "protocol": {}, "title": "R1"},
        {"review_id": "R2", "eval_split": "dev_6_probed", "pool_pmids_file": "pools/r2.txt.gz", "protocol": {}, "title": "R2"},
    ]
    partial_cache = {str(i): {"title": f"T{i}", "abstract": ""} for i in range(1, 6)}  # missing "6"
    with pytest.raises(RuntimeError, match="missing from local PubMed cache"):
        rlp._validate_records_cache(bdir, fake_revs, partial_cache, tmp_path / "cache.json")

    # 4. 2-pass uniform fallback rewrites partial pass-3 checkpoints to exact n_passes_completed=2 with 0 API calls
    full_cache = {str(i): {"title": f"T{i}", "abstract": ""} for i in range(1, 7)}
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps(full_cache), encoding="utf-8")
    (bdir / "manifest.json").write_text(
        json.dumps({"benchmark_name": "test_ccby", "reviews": fake_revs + [
            {"review_id": f"D{i}", "eval_split": "dev_6_probed", "pool_pmids_file": "pools/r1.txt.gz", "protocol": {}, "title": f"D{i}"}
            for i in range(4)
        ]}),
        encoding="utf-8",
    )
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    scores_dir = tmp_path / "scores"
    # R1 finished passes 0, 1, AND 2; R2 finished ONLY passes 0 and 1 (partial pass 3)
    for rid, pool_ids, n_done in [("R1", ["1", "2", "3"], 3), ("R2", ["4", "5", "6"], 2)]:
        (ckpt_dir / f"{rid}_mem.json").write_text('{"familiar_with_review": false, "recalled_trials": []}', encoding="utf-8")
        for p_idx in range(n_done):
            (ckpt_dir / f"{rid}_pass{p_idx}.json").write_text(
                json.dumps({p: 50 + 10 * p_idx for p in pool_ids}), encoding="utf-8"
            )

    def _forbid_api(*a, **kw):
        raise AssertionError("2-pass uniform fallback must make ZERO API calls!")

    monkeypatch.setattr(rlp, "call_llm_json", _forbid_api)
    monkeypatch.setattr(rlp, "score_pool_one_pass", _forbid_api)
    rlp.cmd_score(
        SimpleNamespace(
            split="dev_6_probed", unlock_test=False, benchmark_dir=bdir, records_cache=cache_path,
            scores_dir=scores_dir, ckpt_dir=ckpt_dir, provider="gemini", model="mock",
            n_passes=2, pass_indices=None, batch_size=50, workers=1, rpm=0.0,
            max_abstract_chars=0, skip_mem_probe=False, review_ids=["R1", "R2"],
        )
    )
    for rid in ("R1", "R2"):
        with gzip.open(scores_dir / f"{rid}.scores.json.gz", "rt", encoding="utf-8") as fh:
            blob = json.load(fh)
        assert blob["n_passes_completed"] == 2
        assert len(blob["passes"]) == 2
        assert all(v == pytest.approx(55.0) for v in blob["scores"].values())






