"""Unit tests for all screening strategies, xQuAD, per-facet greedy, Aperture, and external shortlist auditing."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from evidence_aperture.baselines import (
    LensConfig,
    run_aperture_search,
    run_cluster_round_robin,
    run_embedding_mmr,
    run_greedy_max,
    run_hard_filter_priority,
    run_max_random,
    run_per_facet_greedy,
    run_popularity_semantic_agent,
    run_random,
    run_xquad,
)
from evidence_aperture.metrics import (
    RateDistribution,
    audit_external_shortlist,
    ru_theta,
    subgroup_recall_at_rate,
)
from evidence_aperture.simulator import generate_mona_lisa_corpus


def test_all_strategies_return_valid_orders_dense_and_sparse() -> None:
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
        run_xquad(corpus.embeddings, corpus.y, corpus.observed_prop_matrix, budget=budget, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=1),
        run_per_facet_greedy(corpus.embeddings, corpus.y, corpus.observed_propositions["setting"].to_numpy(), budget=budget, batch_size=10, seed=1),
        run_aperture_search(
            corpus.embeddings,
            corpus.y,
            corpus.observed_prop_matrix,
            proposition_names=corpus.observed_prop_names,
            lens=LensConfig(name="temp", target="tempered", target_alpha=0.5, gamma=0.45),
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
            lens=LensConfig(name="prop", target="proportional", gamma=0.5),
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
            lens=LensConfig(name="eq_within", target="equal", gamma=0.4, within_subgroup_explore=0.10),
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
        full_order = res.completed_order(seed=0)
        assert full_order.size == corpus.y.size
        assert np.unique(full_order).size == corpus.y.size

    # Verify sparse CSR inputs (TF-IDF)
    X_sparse = sparse.csr_matrix(np.maximum(corpus.embeddings, 0.0))
    for res in [
        run_greedy_max(X_sparse, corpus.y, budget=50, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=1),
        run_embedding_mmr(X_sparse, corpus.y, budget=50, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=1),
        run_xquad(X_sparse, corpus.y, corpus.observed_prop_matrix, budget=50, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=1),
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


def test_lens_controllability_and_equal_target_coverage() -> None:
    """Explicit target lenses predictably steer subgroup recall across fresh synthetic seeds."""
    lmic_scores = []
    hic_scores = []
    for seed in (1000, 1001, 1002):
        corpus = generate_mona_lisa_corpus(n_total=1500, prevalence=0.05, seed=seed)
        dom_pos = np.flatnonzero(corpus.subgroup_labels == "dominant_hic_rct")[:2]
        neg_seed = np.flatnonzero(corpus.y == 0)[:4]

        lmic_target = {
            name: (8.0 if "setting=LMIC" in name or "design=CaseSeries" in name else 0.5)
            for name in corpus.observed_prop_names
        }
        hic_target = {
            name: (8.0 if "setting=HIC" in name or "rob=Low" in name else 0.5)
            for name in corpus.observed_prop_names
        }
        res_lmic = run_aperture_search(
            corpus.embeddings,
            corpus.y,
            corpus.observed_prop_matrix,
            proposition_names=corpus.observed_prop_names,
            lens=LensConfig(name="equity_lmic", target=lmic_target, gamma=0.45, diversity_weight=0.50),
            budget=150,
            seed_pos=dom_pos,
            seed_neg=neg_seed,
            batch_size=10,
            seed=seed,
        )
        res_hic = run_aperture_search(
            corpus.embeddings,
            corpus.y,
            corpus.observed_prop_matrix,
            proposition_names=corpus.observed_prop_names,
            lens=LensConfig(name="quality_hic", target=hic_target, gamma=0.45, diversity_weight=0.50),
            budget=150,
            seed_pos=dom_pos,
            seed_neg=neg_seed,
            batch_size=10,
            seed=seed,
        )
        rec_lmic = subgroup_recall_at_rate(
            corpus.y, res_lmic.completed_order(), corpus.subgroup_matrix, rate=0.10, subgroup_names=corpus.subgroup_names
        )
        rec_hic = subgroup_recall_at_rate(
            corpus.y, res_hic.completed_order(), corpus.subgroup_matrix, rate=0.10, subgroup_names=corpus.subgroup_names
        )
        lmic_scores.append(rec_lmic["minority_lmic_conflicting"] + rec_lmic["elusive_poorly_reported"])
        hic_scores.append(rec_hic["minority_lmic_conflicting"] + rec_hic["elusive_poorly_reported"])

    assert float(np.mean(lmic_scores)) > float(np.mean(hic_scores))
    dist = RateDistribution.uniform(0.20)
    assert ru_theta(corpus.y, res_lmic.completed_order(), corpus.subgroup_matrix, rate_dist=dist, target="equal", gamma=0.5) > 0.0


def test_practice_baselines_and_conditioned_external_shortlist_auditor() -> None:
    """Verify formal hard-filter shortcut, popularity-biased AI agent proxy, and relevance-conditioned shortlist audit."""
    corpus = generate_mona_lisa_corpus(n_total=600, prevalence=0.08, seed=19)
    dom_pos = np.flatnonzero(corpus.subgroup_labels == "dominant_hic_rct")[:2]

    # Formal rapid-review hard shortcut: drop LMIC / CaseSeries studies
    hard_excl = (
        (corpus.observed_propositions["setting"] == "LMIC")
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
    assert not np.any(hard_excl[res_hard.order])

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
        seed_neg=allowed_neg,
        batch_size=10,
        seed=19,
    )
    assert res_pop.order.size == 120

    # External shortlist audit conditioned on y==1 catches the missing LMIC subgroup cleanly
    selected_mask = np.zeros(corpus.y.size, dtype=bool)
    selected_mask[res_hard.order[:80]] = True
    report = audit_external_shortlist(
        selected_mask,
        corpus.y,
        corpus.subgroup_matrix,
        corpus.observed_propositions,
        subgroup_names=corpus.subgroup_names,
        min_support=5,
        alpha=0.05,
    )
    assert report["n_selected"] == 80
    assert report["recall"] > 0.0
    assert not report["bias_audit"].empty
    assert any("setting=LMIC" in s for s in report["bias_audit"]["subgroup"].tolist())


def test_adaptive_yield_throttling_and_sparse_facets_stay_bounded() -> None:
    """Bounded normalization prevents sparse-facet collapse, and single-variable yield throttling resists dead facets."""
    rec_unthrottled = []
    rec_throttled = []
    rec_greedy_sparse = []
    rec_aperture_sparse = []

    for seed in range(5):
        corpus = generate_mona_lisa_corpus(n_total=1000, prevalence=0.05, seed=200 + seed)
        dom_pos = np.flatnonzero(corpus.subgroup_labels == "dominant_hic_rct")[:2]
        neg_seed = np.flatnonzero(corpus.y == 0)[:4]
        rng = np.random.default_rng(700 + seed)
        neg_idx = np.flatnonzero(corpus.y == 0)
        dead1 = np.zeros(corpus.y.size)
        dead2 = np.zeros(corpus.y.size)
        dead1[rng.choice(neg_idx, 120, replace=False)] = 1.0
        dead2[rng.choice(neg_idx, 120, replace=False)] = 1.0
        M_dead = np.column_stack([corpus.observed_prop_matrix, dead1, dead2])
        names_dead = list(corpus.observed_prop_names) + ["dead=A", "dead=B"]

        # Clean single-variable ablation: identical parameters except use_yield_throttle
        r_no = run_aperture_search(
            corpus.embeddings,
            corpus.y,
            M_dead,
            proposition_names=names_dead,
            lens=LensConfig(name="no_throttle", target="equal", gamma=0.45, diversity_weight=0.80, use_yield_throttle=False),
            budget=120,
            seed_pos=dom_pos,
            seed_neg=neg_seed,
            batch_size=10,
            seed=seed,
        )
        r_yes = run_aperture_search(
            corpus.embeddings,
            corpus.y,
            M_dead,
            proposition_names=names_dead,
            lens=LensConfig(name="throttled", target="equal", gamma=0.45, diversity_weight=0.80, use_yield_throttle=True),
            budget=120,
            seed_pos=dom_pos,
            seed_neg=neg_seed,
            batch_size=10,
            seed=seed,
        )
        rec_unthrottled.append(float(r_no.labels.sum() / corpus.y.sum()))
        rec_throttled.append(float(r_yes.labels.sum() / corpus.y.sum()))

        # Regression test for median-division bug: only 2 sparse facets (<50% of pool tagged)
        sparse_cols = [
            i for i, nm in enumerate(corpus.observed_prop_names)
            if nm in ("setting=LMIC", "design=CaseSeries")
        ]
        M_sparse = corpus.observed_prop_matrix[:, sparse_cols]
        names_sparse = [corpus.observed_prop_names[i] for i in sparse_cols]
        assert float((M_sparse.sum(axis=1) > 0).mean()) < 0.60

        r_g = run_greedy_max(
            corpus.embeddings, corpus.y, budget=100, seed_pos=dom_pos, seed_neg=neg_seed, batch_size=10, seed=seed
        )
        r_sp = run_aperture_search(
            corpus.embeddings,
            corpus.y,
            M_sparse,
            proposition_names=names_sparse,
            lens=LensConfig(name="tempered_sparse", target="tempered", target_alpha=0.5, gamma=0.45, diversity_weight=0.50),
            budget=100,
            seed_pos=dom_pos,
            seed_neg=neg_seed,
            batch_size=10,
            seed=seed,
        )
        rec_greedy_sparse.append(float(r_g.labels.sum() / corpus.y.sum()))
        rec_aperture_sparse.append(float(r_sp.labels.sum() / corpus.y.sum()))

    # Yield throttle improves or protects recall under dead facets (and never collapses)
    assert float(np.mean(rec_throttled)) >= float(np.mean(rec_unthrottled))
    # Bounded normalization keeps sparse-facet recall within 5 percentage points of greedy (was -48 pts before fix!)
    assert float(np.mean(rec_aperture_sparse)) >= float(np.mean(rec_greedy_sparse)) - 0.05
