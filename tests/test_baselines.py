"""Unit tests for screening baselines, Evidence Aperture search, and soft-bias lens controllability."""

from __future__ import annotations

import numpy as np

from evidence_aperture.baselines import (
    LensConfig,
    run_aperture_search,
    run_cluster_round_robin,
    run_embedding_mmr,
    run_greedy_max,
    run_hard_filter_priority,
    run_max_random,
    run_popularity_semantic_agent,
    run_random,
)
from evidence_aperture.metrics import (
    RateDistribution,
    audit_external_shortlist,
    budget_to_all_subgroups,
    ru_theta,
    subgroup_recall_at_rate,
    worst_subgroup_recall,
)
from evidence_aperture.simulator import generate_mona_lisa_corpus


def test_all_strategies_return_valid_orders_and_probs() -> None:
    corpus = generate_mona_lisa_corpus(n_total=400, prevalence=0.08, seed=10)
    dom_pos = np.flatnonzero(corpus.subgroup_labels == "dominant_hic_rct")[:1]
    neg_seed = np.flatnonzero(corpus.y == 0)[:2]
    budget = 100

    results = [
        run_random(corpus.y, budget=budget, seed=1),
        run_greedy_max(corpus.embeddings, corpus.y, budget=budget, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=1),
        run_max_random(corpus.embeddings, corpus.y, budget=budget, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=1),
        run_cluster_round_robin(corpus.embeddings, corpus.y, n_clusters=6, budget=budget, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=1),
        run_embedding_mmr(corpus.embeddings, corpus.y, budget=budget, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=1),
        run_aperture_search(
            corpus.embeddings,
            corpus.y,
            corpus.observed_prop_matrix,
            proposition_names=corpus.observed_prop_names,
            lens=LensConfig(name="cov", mode="coverage", gamma=0.35),
            budget=budget,
            seed_pos=dom_pos,
            seed_neg=neg_seed,
            batch_size=10,
            seed=1,
        ),
        run_aperture_search(
            corpus.embeddings,
            corpus.y,
            corpus.observed_prop_matrix,
            proposition_names=corpus.observed_prop_names,
            lens=LensConfig(name="cal", mode="calibrated", lambda_cal=1.5),
            budget=budget,
            seed_pos=dom_pos,
            seed_neg=neg_seed,
            batch_size=10,
            seed=1,
        ),
    ]

    for res in results:
        assert res.order.size == budget
        assert np.unique(res.order).size == budget
        assert np.all(res.step_probs > 0.0) and np.all(res.step_probs <= 1.0 + 1e-12)
        full_order = res.completed_order(seed=0)
        assert full_order.size == corpus.y.size
        assert np.unique(full_order).size == corpus.y.size

    # Also verify sparse CSR matrix inputs (e.g., TF-IDF from SYNERGY reviews)
    from scipy import sparse

    X_sparse = sparse.csr_matrix(np.maximum(corpus.embeddings, 0.0))
    for res in [
        run_greedy_max(X_sparse, corpus.y, budget=50, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=1),
        run_cluster_round_robin(X_sparse, corpus.y, n_clusters=4, budget=50, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=1),
        run_embedding_mmr(X_sparse, corpus.y, budget=50, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=1),
        run_aperture_search(
            X_sparse,
            corpus.y,
            corpus.observed_prop_matrix,
            proposition_names=corpus.observed_prop_names,
            budget=50,
            seed_pos=dom_pos,
            seed_neg=neg_seed,
            batch_size=10,
            seed=1,
        ),
    ]:
        assert res.order.size == 50
        assert np.unique(res.order).size == 50


def test_aperture_beats_greedy_on_diverse_coverage_and_lens_is_controllable() -> None:
    """On the Mona Lisa benchmark, Aperture beats greedy exploitation on subgroup coverage & obeys soft-bias lenses."""
    dist = RateDistribution.uniform(0.20)
    ru_greedy_list = []
    ru_aperture_list = []
    budget_greedy_list = []
    budget_aperture_list = []

    for seed in (10, 20, 30):
        corpus = generate_mona_lisa_corpus(n_total=1200, prevalence=0.05, seed=seed)
        # Seed strictly inside the dominant well-reported subgroup (realistic rapid-review cold start)
        dom_pos = np.flatnonzero(corpus.subgroup_labels == "dominant_hic_rct")[:2]
        neg_seed = np.flatnonzero(corpus.y == 0)[:4]

        res_greedy = run_greedy_max(
            corpus.embeddings, corpus.y, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed
        )
        res_aperture = run_aperture_search(
            corpus.embeddings,
            corpus.y,
            corpus.observed_prop_matrix,
            proposition_names=corpus.observed_prop_names,
            lens=LensConfig(name="diverse_cov", mode="coverage", gamma=0.25, exploration_floor=0.05),
            seed_pos=dom_pos,
            seed_neg=neg_seed,
            batch_size=10,
            seed=seed,
        )

        ru_greedy_list.append(
            ru_theta(
                corpus.y,
                res_greedy.order,
                corpus.subgroup_matrix,
                rate_dist=dist,
                mode="coverage",
                gamma=0.35,
                subgroup_names=corpus.subgroup_names,
            )
        )
        ru_aperture_list.append(
            ru_theta(
                corpus.y,
                res_aperture.order,
                corpus.subgroup_matrix,
                rate_dist=dist,
                mode="coverage",
                gamma=0.35,
                subgroup_names=corpus.subgroup_names,
            )
        )
        budget_greedy_list.append(budget_to_all_subgroups(corpus.y, res_greedy.order, corpus.subgroup_matrix))
        budget_aperture_list.append(budget_to_all_subgroups(corpus.y, res_aperture.order, corpus.subgroup_matrix))

    assert float(np.mean(ru_aperture_list)) > float(np.mean(ru_greedy_list))
    assert float(np.mean(budget_aperture_list)) < float(np.mean(budget_greedy_list))

    # Lens controllability: LMIC equity lens vs HIC quality lens
    corpus = generate_mona_lisa_corpus(n_total=1200, prevalence=0.05, seed=42)
    dom_pos = np.flatnonzero(corpus.subgroup_labels == "dominant_hic_rct")[:2]
    neg_seed = np.flatnonzero(corpus.y == 0)[:4]
    lmic_weights = {
        name: (8.0 if "setting=LMIC" in name or "design=CaseSeries" in name else 0.5)
        for name in corpus.observed_prop_names
    }
    hic_weights = {
        name: (8.0 if "setting=HIC" in name or "rob=Low" in name else 0.5)
        for name in corpus.observed_prop_names
    }
    res_lmic = run_aperture_search(
        corpus.embeddings,
        corpus.y,
        corpus.observed_prop_matrix,
        proposition_names=corpus.observed_prop_names,
        lens=LensConfig(name="equity_lmic", mode="coverage", gamma=0.3, subgroup_weights=lmic_weights),
        budget=200,
        seed_pos=dom_pos,
        seed_neg=neg_seed,
        batch_size=10,
        seed=42,
    )
    res_hic = run_aperture_search(
        corpus.embeddings,
        corpus.y,
        corpus.observed_prop_matrix,
        proposition_names=corpus.observed_prop_names,
        lens=LensConfig(name="quality_hic", mode="coverage", gamma=0.3, subgroup_weights=hic_weights),
        budget=200,
        seed_pos=dom_pos,
        seed_neg=neg_seed,
        batch_size=10,
        seed=42,
    )
    rec_lmic = subgroup_recall_at_rate(
        corpus.y, res_lmic.completed_order(), corpus.subgroup_matrix, rate=200 / len(corpus.y), subgroup_names=corpus.subgroup_names
    )
    rec_hic = subgroup_recall_at_rate(
        corpus.y, res_hic.completed_order(), corpus.subgroup_matrix, rate=200 / len(corpus.y), subgroup_names=corpus.subgroup_names
    )
    lmic_target_recall = rec_lmic["minority_lmic_conflicting"] + rec_lmic["elusive_poorly_reported"]
    hic_target_recall = rec_hic["minority_lmic_conflicting"] + rec_hic["elusive_poorly_reported"]
    assert lmic_target_recall > hic_target_recall


def test_practice_baselines_and_external_shortlist_auditor() -> None:
    """Verify formal hard-filter shortcut, popularity-biased AI agent proxy, and external shortlist audit."""
    corpus = generate_mona_lisa_corpus(n_total=600, prevalence=0.06, seed=19)
    dom_pos = np.flatnonzero(corpus.subgroup_labels == "dominant_hic_rct")[:2]
    neg_seed = np.flatnonzero(corpus.y == 0)[:4]

    # Formal rapid-review hard shortcut: drop sparse/CaseSeries studies completely
    hard_excl = (
        (corpus.observed_propositions["reporting"] == "Sparse")
        | (corpus.observed_propositions["design"] == "CaseSeries")
    ).to_numpy()
    allowed_neg = np.flatnonzero((corpus.y == 0) & (~hard_excl))[:4]
    res_hard = run_hard_filter_priority(
        corpus.embeddings,
        corpus.y,
        hard_excl,
        budget=120,
        seed_pos=dom_pos,
        seed_neg=allowed_neg,
        batch_size=10,
        seed=19,
    )
    assert res_hard.order.size == 120
    # Hard cutoff creates a 0%-override blind spot for excluded items while unexcluded pool remains
    assert not np.any(hard_excl[res_hard.order])

    # Popularity/visibility-biased LLM/search agent proxy
    salience = (
        (corpus.observed_propositions["setting"] == "HIC").astype(float)
        + (corpus.observed_propositions["reporting"] == "Structured").astype(float)
    ).to_numpy()
    res_pop = run_popularity_semantic_agent(
        corpus.embeddings,
        corpus.y,
        salience,
        salience_weight=0.45,
        budget=120,
        seed_pos=dom_pos,
        seed_neg=neg_seed,
        batch_size=10,
        seed=19,
    )
    assert res_pop.order.size == 120

    # External shortlist audit (e.g., auditing papers cited by Gemini Deep Research / Claude / Elicit)
    selected_mask = np.zeros(corpus.y.size, dtype=bool)
    selected_mask[res_hard.order[:60]] = True
    report = audit_external_shortlist(
        selected_mask,
        corpus.y,
        corpus.subgroup_matrix,
        corpus.observed_propositions,
        subgroup_names=corpus.subgroup_names,
        min_support=15,
    )
    assert report["n_selected"] == 60
    assert report["recall"] > 0.0
    assert not report["bias_audit"].empty
    assert "elusive_poorly_reported" in report["subgroups_missed"]
