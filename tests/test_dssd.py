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
    assert df_clin.loc[0, "care_setting"] == "remote_rural"
    assert df_clin.loc[0, "study_design"] == "cluster_or_stepped_wedge"
    assert df_clin.loc[0, "reported_direction"] == "null_or_mixed"
    assert df_clin.loc[1, "region_income"] == "hic"
    assert df_clin.loc[1, "care_setting"] == "academic_tertiary"
    assert df_clin.loc[1, "study_design"] == "rct"
    assert df_clin.loc[1, "reported_direction"] == "benefit"

    # Anti-leakage guard: clinical extraction prompt must NEVER name planted synthetic or Dev-6 strata
    from evidence_aperture.propositionalize import CLINICAL_PROPOSITION_PROMPT
    prompt_low = CLINICAL_PROPOSITION_PROMPT.lower()
    for forbidden in (
        "curcumin", "omega_3", "boswellia", "tart_cherry", "polypill",
        "elderly_ckd", "postherpetic", "pregabalin", "hfnc", "low_flow_oxygen",
        "siponimod", "cervarix", "gardasil", "resveratrol", "rural_district",
    ):
        assert forbidden not in prompt_low, f"Prompt leaks benchmark term: {forbidden}"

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


def test_pysubgroup_official_dssd_and_direct_metric_optimization():
    """Verify official pysubgroup v2 DSSD & BeamSearch wrappers and direct-metric optimization."""
    from evidence_aperture.benchmark import evaluate_trial_utility_curves
    from evidence_aperture.dssd import (
        active_dssd_screen,
        pysubgroup_beam_sd,
        pysubgroup_dssd,
    )

    df, y = _make_mona_lisa_tabular_dataset()
    sgs_ps_beam = pysubgroup_beam_sd(df, y, k=4, max_depth=2, min_support=3, size_exponent=1.0)
    sgs_ps_dssd = pysubgroup_dssd(df, y, k=4, selection="cover", max_depth=2, min_support=3, size_exponent=0.5, alpha=0.5)
    sgs_ps_plaus = pysubgroup_dssd(df, y, k=4, selection="cover", max_depth=2, min_support=3, max_support_frac=0.55, plausible_top_m=60)
    assert len(sgs_ps_beam) >= 2
    assert len(sgs_ps_dssd) >= 3
    assert len(sgs_ps_plaus) >= 3
    clusters = [set(range(0, 24)), set(range(24, 34)), set(range(34, 40)), set(range(40, 44))]
    def _n_iso(sgs):
        hit = 0
        for cl in clusters:
            for g in sgs:
                gset = set(np.where(g.mask)[0])
                if len(cl | gset) > 0 and (len(cl & gset) / len(cl | gset)) >= 0.65:
                    hit += 1
                    break
        return hit
    # Official pysubgroup DSSD isolates at least as many distinct clusters as BeamSearch
    assert _n_iso(sgs_ps_dssd) >= _n_iso(sgs_ps_beam)

    # Active direct-metric optimization strategies run cleanly and surface rare clusters
    X = pd.get_dummies(df).to_numpy(dtype=float)
    labels = np.zeros(len(df), dtype=int)
    labels[:44] = 1
    for strat in ("active_pysubgroup_dssd", "active_ea_direct_andcg", "active_ea_direct_holder"):
        ord_s, _ = active_dssd_screen(df, X, y, labels, strategy=strat, budget_limit=30)
        assert len(ord_s) == 30 and len(set(ord_s)) == 30

    # Verify trial-level continuous curve metrics satisfy rAUC nesting at gamma=1.0
    pool = [f"P{i}" for i in range(40)]
    rev = {
        "review_id": "T1",
        "trials": [
            {"trial_id": f"TR{i}", "pmids": [f"P{i}"], "subgroups": {"arm": "A" if i < 6 else "B"}}
            for i in range(10)
        ],
    }
    order_diverse = [0, 6, 1, 7, 2, 8, 3, 9, 4, 5] + list(range(10, 40))
    order_mono = list(range(40))
    c_div = evaluate_trial_utility_curves(rev, pool, order_diverse, axis="arm", k_max=20, gamma=0.5, alpha_ndcg=0.5)
    c_mono = evaluate_trial_utility_curves(rev, pool, order_mono, axis="arm", k_max=20, gamma=0.5, alpha_ndcg=0.5)
    c_nest = evaluate_trial_utility_curves(rev, pool, order_diverse, axis="arm", k_max=20, gamma=1.0, alpha_ndcg=0.5)
    # Identical recall curve => identical rAUC, but diverse order strictly wins rU_aNDCG, rU_temp, and rU_eq!
    assert abs(c_div["rAUC_trial"] - c_mono["rAUC_trial"]) < 1e-9
    assert c_div["rU_aNDCG_trial"] > c_mono["rU_aNDCG_trial"] + 0.05
    assert c_div["rU_temp_trial"] > c_mono["rU_temp_trial"] + 0.02
    assert c_div["rU_eq_trial"] > c_mono["rU_eq_trial"] + 0.02
    # Exact Millard rAUC nesting at gamma=1.0
    assert abs(c_nest["rU_temp_trial"] - c_nest["rAUC_trial"]) < 1e-9
    assert abs(c_nest["rU_eq_trial"] - c_nest["rAUC_trial"]) < 1e-9


def test_soft_wordification_soft_bias_lens_and_direct_ru_evidence_aperture():
    """Verify Soft Wordification, scale-normalized SoftBiasLens override math, and Direct-rU Aperture."""
    from evidence_aperture.dssd import (
        active_evidence_aperture_screen,
        default_clinical_lens,
        discover_soft_aperture_subgroups,
        equity_setting_lens,
        flat_unbiased_lens,
        intervention_focus_lens,
        rank_direct_expected_ru,
    )
    from evidence_aperture.propositionalize import TfidfSvdEncoder, soft_transformer_wordify

    # 1. Scale-normalized SoftBiasLens override ratio is prevalence-invariant and never a hard filter
    lens = default_clinical_lens()
    ratio = lens.override_ratio("sample_size_bin", "intervention_substance")
    assert 1.1 < ratio < 3.0  # inspectable finite override ratio (~1.53x), NEVER infinity
    # First 2 slots of same column pay no repeat penalty; 3rd slot smoothly decays
    assert abs(lens.bias_factor(["population_group"], {"population_group": 0}) - 1.0) < 1e-9
    assert abs(lens.bias_factor(["population_group"], {"population_group": 1}) - 1.0) < 1e-9
    assert 0.4 < lens.bias_factor(["population_group"], {"population_group": 2}) < 0.85
    # Flat lens has factor 1.0 everywhere
    flat = flat_unbiased_lens()
    assert abs(flat.bias_factor(["sample_size_bin", "reporting_quality"], {"sample_size_bin": 5}) - 1.0) < 1e-9
    # Equity lens gives zero cost to region/setting while intervention lens gives zero cost to intervention
    assert equity_setting_lens().attribute_cost("region_income") == 0.0
    assert intervention_focus_lens().attribute_cost("intervention_substance") == 0.0

    # 2. Soft Wordification builds continuous [0, 1] memberships + imputed hard_df offline
    recs = (
        [{"title": "Curcumin randomized trial for knee osteoarthritis pain", "abstract": "Curcumin reduced WOMAC knee pain in adults."} for _ in range(12)]
        + [{"title": "Omega 3 marine fatty acids knee osteoarthritis", "abstract": "Omega 3 fatty acid supplementation for knee arthritis."} for _ in range(8)]
        + [{"title": "Rural Ghana polypill clinic blood pressure", "abstract": "Primary rural clinic in Ghana hypertension trial."} for _ in range(6)]
        + [{"title": "Background unrelated cardiology observational registry", "abstract": "Hospital administrative billing coding audit."} for _ in range(54)]
    )
    df_clin = pd.DataFrame(
        {
            "intervention_substance": ["curcumin"] * 10 + ["unknown"] * 2 + ["omega_3"] * 6 + ["unknown"] * 2 + ["polypill"] * 5 + ["unknown"] * 55,
            "care_setting": ["academic_tertiary"] * 18 + ["unknown"] * 2 + ["rural_district"] * 6 + ["unknown"] * 54,
            "sample_size_bin": ["large_ge400"] * 26 + ["unknown"] * 54,
        }
    )
    scores = np.array([0.95] * 12 + [0.88] * 8 + [0.80] * 6 + [0.10] * 54, dtype=float)
    labels = np.array([1] * 26 + [0] * 54, dtype=int)
    plaus_idx = np.argsort(-scores)[:30]

    soft_tbl = soft_transformer_wordify(
        recs, df_hard=df_clin, plausible_indices=plaus_idx, encoder=TfidfSvdEncoder(n_components=16)
    )
    assert soft_tbl.memberships.shape[0] == len(recs)
    assert soft_tbl.memberships.shape[1] >= 3
    assert float(soft_tbl.memberships.min()) >= 0.0
    assert float(soft_tbl.memberships.max()) <= 1.0
    # Un-extracted curcumin records (indices 10, 11) receive positive soft membership for curcumin!
    curc_cols = [j for j, w in enumerate(soft_tbl.witems) if w.value == "curcumin"]
    assert curc_cols and float(soft_tbl.memberships[10:12, curc_cols[0]].mean()) > 0.1

    # 3. Direct-rU Evidence Aperture discovers diverse soft subgroups & surfaces all 3 groups early
    sgs_ea = discover_soft_aperture_subgroups(soft_tbl, scores, lens=lens, k=4, plausible_top_m=30, min_plaus_mass=2.0)
    assert len(sgs_ea) >= 3
    for conc in ("alpha_ndcg", "holder"):
        ord_ea = rank_direct_expected_ru(sgs_ea, scores, concavity=conc, budget_limit=15)
        top10 = set(ord_ea[:10])
        # Plain score order reads only curcumin (0..9); Direct-rU Aperture surfaces all 3 clinical groups inside K=10!
        assert len(top10 & set(range(0, 12))) >= 1
        assert len(top10 & set(range(12, 20))) >= 1
        assert len(top10 & set(range(20, 26))) >= 1

    # 4. Equalized active Evidence Aperture loop runs cleanly
    X_feat = soft_tbl.doc_embeddings
    ord_act, act_sgs = active_evidence_aperture_screen(
        soft_tbl, X_feat, scores, labels, lens=lens, concavity="alpha_ndcg", budget_limit=20
    )
    assert len(ord_act) == 20 and len(set(ord_act)) == 20
    assert len(act_sgs) >= 2

    # 5. Zero-feedback Declared-Facet baselines & Aperture run cleanly and surface all 3 declared facets early
    from evidence_aperture.dssd import (
        declared_aperture_direct_ru,
        declared_turn_taking,
        declared_xquad,
    )

    f_masks = np.zeros((3, len(recs)), dtype=float)
    f_masks[0, 0:12] = 1.0
    f_masks[1, 12:20] = 1.0
    f_masks[2, 20:26] = 1.0
    for fn in (
        lambda: declared_turn_taking(f_masks, scores, include_general_turn=True, budget_limit=15),
        lambda: declared_xquad(f_masks, scores, lam=0.5, budget_limit=15),
        lambda: declared_aperture_direct_ru(f_masks, scores, concavity="holder", budget_limit=15),
        lambda: declared_aperture_direct_ru(f_masks, scores, concavity="alpha_ndcg", budget_limit=15),
    ):
        ord_f = fn()
        assert len(ord_f) == 15 and len(set(ord_f)) == 15
        top9 = set(ord_f[:9])
        assert len(top9 & set(range(0, 12))) >= 1
        assert len(top9 & set(range(12, 20))) >= 1
        assert len(top9 & set(range(20, 26))) >= 1


def test_fixed_declared_xquad_and_round6_controls():
    """Verify calibrated declared_xquad diversifies at high LLM scores and Round-6 negative/bound controls work."""
    from evidence_aperture.dssd import (
        build_any_tag_mask,
        build_correct_tags_mask,
        declared_xquad,
        shuffle_facet_identity_within_bands,
    )

    # 30 papers on 0-100 LLM scale: 15 Facet-0 at score 95, 10 Facet-1 at score 94, 5 Facet-2 at score 93, 20 untagged at 20
    n = 50
    scores = np.array([95.0] * 15 + [94.0] * 10 + [93.0] * 5 + [20.0] * 20, dtype=float)
    M = np.zeros((3, n), dtype=float)
    M[0, 0:15] = 1.0
    M[1, 15:25] = 1.0
    M[2, 25:30] = 1.0

    # Plain Stage-1 top-6 takes only Facet 0; calibrated declared_xquad (coverage_decay=0.5) must surface all 3 facets!
    ord_xq = declared_xquad(M, scores, lam=0.5, coverage_decay=0.5, budget_limit=12, seed=42)
    top6 = set(ord_xq[:6])
    assert len(top6 & set(range(0, 15))) >= 1
    assert len(top6 & set(range(15, 25))) >= 1
    assert len(top6 & set(range(25, 30))) >= 1
    # Must strictly differ from pure Stage-1 top-12 (which is 0..11)
    assert set(ord_xq[:12]) != set(range(12))

    # shuffle_facet_identity_within_bands keeps EXACT same tagged papers & score bands, swapping only facet identity
    scores_bands = np.array([96.0] * 10 + [96.0] * 10 + [82.0] * 5 + [82.0] * 5 + [20.0] * 20, dtype=float)
    M_b = np.zeros((2, n), dtype=float)
    M_b[0, 0:10] = 1.0
    M_b[1, 10:20] = 1.0
    M_b[0, 20:25] = 1.0
    M_b[1, 25:30] = 1.0
    M_shuf = shuffle_facet_identity_within_bands(M_b, scores_bands, band_width=5.0, seed=42)
    assert np.array_equal(M_shuf.sum(axis=0) > 0, M_b.sum(axis=0) > 0)
    assert np.array_equal(M_shuf[:, 0:20].sum(axis=1), M_b[:, 0:20].sum(axis=1))
    assert np.array_equal(M_shuf[:, 20:30].sum(axis=1), M_b[:, 20:30].sum(axis=1))
    assert not np.array_equal(M_shuf, M_b)

    # build_any_tag_mask collapses all facets into a single (1, N) binary union mask
    M_any = build_any_tag_mask(M_b)
    assert M_any.shape == (1, n)
    assert int(M_any.sum()) == 30

    # build_correct_tags_mask replaces relevant-paper tags with exact ground-truth strata while keeping irrelevant LLM tags
    pool = [str(i) for i in range(6)]
    rev = {
        "primary_subgroup_axis": "arm",
        "trials": [
            {"trial_id": "T1", "in_pubmed_pool": True, "in_pool_pmids": ["0"], "subgroups": {"arm": "A"}},
            {"trial_id": "T2", "in_pubmed_pool": True, "in_pool_pmids": ["1"], "subgroups": {"arm": "B"}},
        ],
    }
    M_llm = np.array(
        [
            [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],  # wrong on relevant PMID "0" & "1", tagged on irrel "2"
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    M_corr = build_correct_tags_mask(rev, pool, M_llm, ["A", "B"])
    assert list(M_corr[:, 0]) == [1.0, 0.0]  # fixed to truth A
    assert list(M_corr[:, 1]) == [0.0, 1.0]  # fixed to truth B
    assert np.array_equal(M_corr[:, 2:], M_llm[:, 2:])  # irrelevant LLM tags preserved verbatim





