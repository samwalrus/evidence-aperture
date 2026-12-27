"""Unit tests for Subgroup Discovery (Beam SD, CN2-SD, van Leeuwen DSSD), Document-DSSD,
propositionalization, and anytime subgroup interleaving.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evidence_aperture.dssd import (
    Condition,
    Subgroup,
    beam_sd,
    cn2_sd,
    dssd_document_aperture,
    dssd_van_leeuwen,
    embedding_cluster_subgroups,
    interleave_subgroups,
    subgroup_quality,
)
from evidence_aperture.propositionalize import (
    canonicalize_clinical_table,
    propositionalize_tfidf_concepts,
)


def _make_mona_lisa_tabular_dataset():
    """Tabular benchmark with 1 large dominant cluster (with redundant attributes) + 3 distinct rarer clusters.

    - Cluster A (dominant, 24 positives): setting=academic, region=hic, reporting=structured, journal=top
      (4 redundant attributes all picking out the exact same 24 rows -> tests redundancy!)
    - Cluster B (secondary, 10 positives): setting=community, region=hic_suburb
    - Cluster C (minority, 6 positives): setting=rural, region=lmic
    - Cluster D (rare harm, 4 positives): patient=elderly_ckd, safety=falls
    - Background (200 negatives): mixed attributes with target ~ 0.05
    """
    rows = []
    y = []
    # Dominant A (24 rows, y ~ 0.95)
    for _ in range(24):
        rows.append(
            {
                "setting": "academic",
                "region": "hic_core",
                "reporting": "structured",
                "journal": "top_tier",
                "patient": "adult_std",
                "safety": "mild",
            }
        )
        y.append(0.95)
    # Secondary B (10 rows, y ~ 0.88)
    for _ in range(10):
        rows.append(
            {
                "setting": "community",
                "region": "hic_suburb",
                "reporting": "unstructured",
                "journal": "specialty",
                "patient": "adult_std",
                "safety": "mild",
            }
        )
        y.append(0.88)
    # Minority C (6 rows, y ~ 0.78)
    for _ in range(6):
        rows.append(
            {
                "setting": "rural",
                "region": "lmic",
                "reporting": "sparse",
                "journal": "regional",
                "patient": "adult_std",
                "safety": "mild",
            }
        )
        y.append(0.78)
    # Rare D (4 rows, y ~ 0.72)
    for _ in range(4):
        rows.append(
            {
                "setting": "outpatient",
                "region": "mixed",
                "reporting": "sparse",
                "journal": "regional",
                "patient": "elderly_ckd",
                "safety": "falls",
            }
        )
        y.append(0.72)
    # Background negatives (200 rows, y ~ 0.05)
    rng = np.random.default_rng(7)
    for _ in range(200):
        rows.append(
            {
                "setting": str(rng.choice(["other_a", "other_b", "other_c", "other_d"])),
                "region": str(rng.choice(["bg_1", "bg_2", "bg_3"])),
                "reporting": str(rng.choice(["unstructured", "bg_rep"])),
                "journal": str(rng.choice(["specialty", "bg_j"])),
                "patient": str(rng.choice(["bg_pop1", "bg_pop2"])),
                "safety": "none",
            }
        )
        y.append(0.05)
    return pd.DataFrame(rows), np.array(y, dtype=float)


def test_wracc_and_zscore_identities():
    y = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    mask = np.array([True, True, True, True, False, False, False, False, False, False])
    q_w, sup, mt = subgroup_quality(mask, y, metric="wracc")
    assert sup == 4
    assert mt == pytest.approx(1.0)
    # WRAcc = (4/10) * (1.0 - 0.4) = 0.24
    assert q_w == pytest.approx(0.24)
    q_z, _, _ = subgroup_quality(mask, y, metric="zscore")
    assert q_z == pytest.approx(np.sqrt(0.4) * 0.6)


def test_dssd_and_cn2_beat_vanilla_beam_sd_on_diversity():
    df, y = _make_mona_lisa_tabular_dataset()
    # Ground-truth cluster index sets: A=[0..23], B=[24..33], C=[34..39], D=[40..43]
    clusters = [
        set(range(0, 24)),
        set(range(24, 34)),
        set(range(34, 40)),
        set(range(40, 44)),
    ]

    def _clusters_isolated(sgs):
        """Count how many distinct planted clusters are cleanly isolated (Jaccard >= 0.65) by a subgroup."""
        hit = 0
        for cl in clusters:
            for g in sgs:
                gset = set(np.where(g.mask)[0])
                inter = len(cl & gset)
                union = len(cl | gset)
                if union > 0 and (inter / union) >= 0.65:
                    hit += 1
                    break
        return hit

    # Vanilla Beam SD without diversity returns redundant descriptions of dominant Cluster A / catch-all adult_std
    df_noisy = df.copy()
    df_noisy.loc[0, "journal"] = "bg_j"
    df_noisy.loc[1, "reporting"] = "bg_rep"
    df_noisy.loc[2, "region"] = "bg_1"

    sgs_beam = beam_sd(df_noisy, y, k=4, max_depth=2, min_support=3, metric="wracc")
    sgs_dssd = dssd_van_leeuwen(df_noisy, y, k=4, max_depth=2, min_support=3, metric="zscore", alpha=0.2)
    sgs_cn2 = cn2_sd(df_noisy, y, k=4, max_depth=2, min_support=3, metric="zscore", weight_scheme="multiplicative", gamma=0.2)
    sgs_doc = dssd_document_aperture(df_noisy, y, k=5, plausible_top_m=60, min_support=3, size_exponent=0.4, alpha=0.2)

    # Beam SD gets stuck in redundant Cluster A / lump descriptions (<= 1 distinct cluster isolated)
    assert _clusters_isolated(sgs_beam) <= 1
    # Cover-based DSSD and CN2-SD break redundancy and isolate significantly more distinct clusters than Beam SD
    assert _clusters_isolated(sgs_dssd) >= 3
    assert _clusters_isolated(sgs_cn2) >= 2
    # Document-adapted DSSD inside the plausible set isolates all 4 distinct clusters within k=5!
    assert _clusters_isolated(sgs_doc) == 4


def test_interleave_modes_recover_rare_groups_and_throttle_dead_group():
    df, y = _make_mona_lisa_tabular_dataset()
    # Add a dead false-positive subgroup (15 irrelevant background rows with moderate Stage-1 score)
    scores = y.copy()
    scores[50:65] = 0.75  # false positives fooling Stage-1 ranker
    true_labels = np.zeros(len(df), dtype=int)
    true_labels[:44] = 1

    sgs = dssd_document_aperture(df, scores, k=6, plausible_top_m=70, min_support=3, size_exponent=0.4, alpha=0.2)
    # Plain ranker top-16 only reads Cluster A (all 24 of Cluster A have score 0.95) -> misses B, C, D!
    plain_top16 = set(np.argsort(-scores)[:16])
    assert len(plain_top16 & set(range(34, 40))) == 0  # C missed completely
    assert len(plain_top16 & set(range(40, 44))) == 0  # D missed completely

    # Interleaving across DSSD subgroups surfaces ALL 4 clusters inside budget K=20!
    for mode in ("round_robin", "yield_throttled", "aperture_bounded"):
        order = interleave_subgroups(
            sgs,
            scores,
            mode=mode,
            labels=true_labels if mode != "round_robin" else None,
            budget_limit=20,
        )
        top20 = set(order[:20])
        assert len(top20 & set(range(0, 24))) >= 1
        assert len(top20 & set(range(24, 34))) >= 1
        assert len(top20 & set(range(34, 40))) >= 1
        assert len(top20 & set(range(40, 44))) >= 1

    # Verify yield throttling reduces reads of an explicitly injected dead subgroup
    dead_mask = np.zeros(len(df), dtype=bool)
    dead_mask[50:65] = True
    sgs_plus_dead = list(sgs) + [Subgroup((Condition("dead", "1"),), dead_mask, 0.5, 15, 0.75)]
    ord_rr = interleave_subgroups(sgs_plus_dead, scores, mode="round_robin", budget_limit=30)
    ord_yt = interleave_subgroups(sgs_plus_dead, scores, mode="yield_throttled", labels=true_labels, budget_limit=30)
    dead_rr = sum(1 for i in ord_rr if 50 <= i < 65)
    dead_yt = sum(1 for i in ord_yt if 50 <= i < 65)
    assert dead_yt < dead_rr


def test_propositionalizers_and_embedding_cluster_baseline():
    recs = [
        {"title": "Polypill in rural Ghana clinics", "abstract": "BACKGROUND: Trial in rural Ghana.", "pub_year": 2024},
        {"title": "Polypill in rural Bihar clinics", "abstract": "Trial in rural Bihar village.", "pub_year": 2023},
        {"title": "Polypill in rural Malawi clinics", "abstract": "Trial in rural Malawi district.", "pub_year": 2022},
        {"title": "Polypill in academic Boston hospitals", "abstract": "BACKGROUND: METHODS: RESULTS: CONCLUSIONS: " + "word " * 150, "pub_year": 2025},
        {"title": "Polypill in academic Toronto hospitals", "abstract": "BACKGROUND: METHODS: RESULTS: CONCLUSIONS: " + "word " * 150, "pub_year": 2025},
        {"title": "Polypill in academic London hospitals", "abstract": "BACKGROUND: METHODS: RESULTS: CONCLUSIONS: " + "word " * 150, "pub_year": 2024},
    ] * 3
    df_tfidf = propositionalize_tfidf_concepts(recs, min_df=3, max_concepts=20)
    assert len(df_tfidf) == len(recs)
    assert {"struct_headings", "abstract_len_bin", "pub_year_bin"}.issubset(df_tfidf.columns)
    assert any(c.startswith("term_") for c in df_tfidf.columns)

    raw_llm_rows = [
        {"region_income": "Rural Ghana (LMIC)", "care_setting": "rural village dispensary", "study_design": "cluster randomized trial", "reported_direction": "no significant benefit", "reporting_quality": "sparse brief", "population_group": "rural_adults", "intervention_substance": "polypill", "comparator_type": "usual care", "sample_size_bin": "medium_100_399"},
        {"region_income": "North America HIC", "care_setting": "tertiary university hospital", "study_design": "multicenter RCT", "reported_direction": "strong improvement", "reporting_quality": "structured CONSORT", "population_group": "rural_adults", "intervention_substance": "polypill", "comparator_type": "usual care", "sample_size_bin": "large_ge400"},
    ]
    df_clin = canonicalize_clinical_table(raw_llm_rows, min_level_count=1)
    assert df_clin.loc[0, "region_income"] == "lmic"
    assert df_clin.loc[0, "care_setting"] == "rural_district"
    assert df_clin.loc[0, "study_design"] == "cluster_or_stepped_wedge"
    assert df_clin.loc[0, "reported_direction"] == "null_or_mixed"
    assert df_clin.loc[1, "region_income"] == "hic"
    assert df_clin.loc[1, "care_setting"] == "academic_tertiary"
    assert df_clin.loc[1, "study_design"] == "rct"
    assert df_clin.loc[1, "reported_direction"] == "benefit"

    # Embedding cluster baseline runs cleanly
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(2.0, 0.2, (10, 8)), rng.normal(-2.0, 0.2, (10, 8))])
    sc = np.linspace(0.9, 0.1, 20)
    cl_sgs = embedding_cluster_subgroups(X, sc, k=2, plausible_top_m=20)
    assert len(cl_sgs) == 2
    assert sum(g.support for g in cl_sgs) == 20


def test_active_dssd_equalized_online_loop():
    """Verify equalized active_dssd_screen runs cleanly across greedy and Active-DSSD strategies."""
    from evidence_aperture.dssd import active_dssd_screen

    df, y = _make_mona_lisa_tabular_dataset()
    X = pd.get_dummies(df).to_numpy(dtype=float)
    labels = np.zeros(len(df), dtype=int)
    labels[:44] = 1
    ord_g, _ = active_dssd_screen(df, X, y, labels, strategy="active_greedy", budget_limit=30)
    ord_d, sgs_d = active_dssd_screen(df, X, y, labels, strategy="active_dssd_doc_aperture", budget_limit=30)
    assert len(ord_g) == 30 and len(set(ord_g)) == 30
    assert len(ord_d) == 30 and len(set(ord_d)) == 30
    assert len(sgs_d) >= 3
    # Active-DSSD covers rarer clusters (C or D) within K=20 where active_greedy stays in dominant A
    assert len(set(ord_g[:20]) & set(range(34, 44))) == 0
    assert len(set(ord_d[:20]) & set(range(34, 44))) >= 1

