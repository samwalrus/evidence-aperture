"""Unit tests verifying exact rAUC identities, rU_theta nesting, LURE unbiasedness, and bias auditing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from evidence_aperture.metrics import (
    RateDistribution,
    audit_selection_bias,
    budget_to_all_subgroups,
    calibration_divergence_at_rate,
    lure_estimate,
    lure_weights,
    rauc,
    ru_theta,
    subgroup_recall_at_rate,
    tpr_curve,
    worst_subgroup_recall,
)


def test_rauc_uniform_matches_exact_roc_auc_identity() -> None:
    """Analytical identity (Millard et al. 2014): Uniform rAUC == (1 - pi_1) * ROC_AUC + pi_1 / 2."""
    rng = np.random.default_rng(123)
    n = 250
    y = (rng.random(n) < 0.12).astype(int)
    scores = rng.normal(loc=1.2 * y, scale=1.0, size=n)
    order = np.argsort(-scores)

    pi_1 = float(y.mean())
    auc = float(roc_auc_score(y, scores))
    expected_rauc = (1.0 - pi_1) * auc + 0.5 * pi_1

    got_rauc = rauc(y, order, RateDistribution.uniform(1.0))
    assert got_rauc == pytest.approx(expected_rauc, abs=1e-10)


def test_rate_distribution_beta_matches_dense_quadrature() -> None:
    """Analytical Beta piecewise-linear integral matches fine numerical integration."""
    rng = np.random.default_rng(7)
    n = 80
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, size=10, replace=False)] = 1
    order = rng.permutation(n)
    curve = tpr_curve(y, order)

    for dist in [
        RateDistribution.uniform(0.23),
        RateDistribution.beta(2.0, 18.0, r_max=1.0),
        RateDistribution.beta(1.5, 4.0, r_max=0.35),
    ]:
        exact = dist.integrate_curve(curve)
        # Fine midpoint quadrature on [0, r_max]
        grid_n = 200_000
        u = (np.arange(grid_n) + 0.5) / grid_n
        r = u * dist.r_max
        from scipy.stats import beta as beta_dist

        pdf = beta_dist.pdf(u, dist.a, dist.b) / dist.r_max
        f_vals = np.interp(r, np.linspace(0.0, 1.0, n + 1), curve)
        numerical = float(np.mean(f_vals * pdf) * dist.r_max)
        assert exact == pytest.approx(numerical, abs=5e-4)


def test_ru_theta_nests_rauc_exactly() -> None:
    """Nesting theorem: power gamma=1 + proportional weights on disjoint subgroups == rAUC."""
    rng = np.random.default_rng(99)
    n = 200
    y = np.zeros(n, dtype=int)
    pos_idx = rng.choice(n, size=24, replace=False)
    y[pos_idx] = 1
    subgroups = rng.choice(["A", "B", "C", "D"], size=n, p=[0.5, 0.25, 0.15, 0.10])
    order = rng.permutation(n)

    for dist in [
        RateDistribution.uniform(1.0),
        RateDistribution.uniform(0.20),
        RateDistribution.beta(2.0, 18.0),
        RateDistribution.discrete([0.05, 0.10, 0.20]),
    ]:
        base = rauc(y, order, dist)
        nested_cov = ru_theta(
            y,
            order,
            subgroups,
            rate_dist=dist,
            mode="coverage",
            concavity="power",
            gamma=1.0,
            subgroup_weights="proportional",
        )
        nested_cal = ru_theta(
            y,
            order,
            subgroups,
            rate_dist=dist,
            mode="calibrated",
            lambda_cal=0.0,
        )
        assert nested_cov == pytest.approx(base, abs=1e-12)
        assert nested_cal == pytest.approx(base, abs=1e-12)


def test_mona_lisa_separation_equal_rauc_higher_ru() -> None:
    """Two rankings with identical rAUC are cleanly separated by rU_theta when one is diverse."""
    # 100 items: 12 positives across 4 subgroups (6 in A, 2 in B, 2 in C, 2 in D)
    n = 100
    y = np.zeros(n, dtype=int)
    subgroups = np.array(["bg"] * n, dtype=object)
    groups = [("A", 6), ("B", 2), ("C", 2), ("D", 2)]
    cursor = 0
    group_indices = {}
    for name, count in groups:
        idxs = list(range(cursor, cursor + count))
        y[idxs] = 1
        subgroups[idxs] = name
        group_indices[name] = idxs
        cursor += count
    neg_indices = list(range(cursor, n))

    # Ranking 1 (Monoculture): all 6 of A first, then B, C, D, then negatives
    mono_pos = group_indices["A"] + group_indices["B"] + group_indices["C"] + group_indices["D"]
    order_mono = np.array(mono_pos + neg_indices, dtype=int)

    # Ranking 2 (Diverse / Mona Lisa): round-robin across A, B, C, D first, then rest of A, then negatives
    div_pos = [
        group_indices["A"][0],
        group_indices["B"][0],
        group_indices["C"][0],
        group_indices["D"][0],
        group_indices["A"][1],
        group_indices["B"][1],
        group_indices["C"][1],
        group_indices["D"][1],
        *group_indices["A"][2:],
    ]
    order_div = np.array(div_pos + neg_indices, dtype=int)

    dist = RateDistribution.uniform(0.10)
    # Identical rAUC!
    assert rauc(y, order_mono, dist) == pytest.approx(rauc(y, order_div, dist), abs=1e-12)

    # Strictly higher diverse utility & calibration, lower budget to hit all subgroups
    ru_mono = ru_theta(y, order_mono, subgroups, rate_dist=dist, mode="coverage", gamma=0.35)
    ru_div = ru_theta(y, order_div, subgroups, rate_dist=dist, mode="coverage", gamma=0.35)
    assert ru_div > ru_mono

    ru_alpha_mono = ru_theta(y, order_mono, subgroups, rate_dist=dist, mode="coverage", concavity="alpha_ndcg")
    ru_alpha_div = ru_theta(y, order_div, subgroups, rate_dist=dist, mode="coverage", concavity="alpha_ndcg")
    assert ru_alpha_div > ru_alpha_mono

    assert budget_to_all_subgroups(y, order_div, subgroups) < budget_to_all_subgroups(y, order_mono, subgroups)
    assert worst_subgroup_recall(y, order_div, subgroups, rate=0.06) > worst_subgroup_recall(
        y, order_mono, subgroups, rate=0.06
    )

    kl_mono, tv_mono = calibration_divergence_at_rate(y, order_mono, subgroups, rate=0.06)
    kl_div, tv_div = calibration_divergence_at_rate(y, order_div, subgroups, rate=0.06)
    assert kl_div < kl_mono
    assert tv_div < tv_mono

    recalls_div = subgroup_recall_at_rate(y, order_div, subgroups, rate=0.06)
    assert all(val > 0.0 for val in recalls_div.values())


def test_lure_weights_unbiased_under_heavily_biased_adaptive_sampling() -> None:
    """Monte Carlo check that LURE weights debias heavily skewed without-replacement sampling."""
    rng = np.random.default_rng(2026)
    n = 120
    # 20 positives: 12 with high effect (+1.0), 8 with low effect (-1.0)
    y = np.zeros(n, dtype=int)
    y[:20] = 1
    effects = np.zeros(n, dtype=float)
    effects[:12] = 1.0
    effects[12:20] = -1.0
    true_total_rel = 20.0
    true_rel_mean = float(np.mean(effects[:20]))  # +0.20

    # Sampling scores strongly favour high-effect positives (huge selection bias!)
    raw_pref = np.ones(n, dtype=float)
    raw_pref[:12] = 15.0  # 15x more likely to be picked
    raw_pref[12:20] = 1.5

    k = 30
    n_trials = 600
    est_totals = []
    est_outcomes = []
    est_lure_means = []
    est_naive_means = []

    for _ in range(n_trials):
        avail = np.ones(n, dtype=bool)
        chosen = []
        step_q = []
        for _step in range(k):
            rem = np.flatnonzero(avail)
            w = raw_pref[rem]
            q = w / w.sum()
            local_pick = int(rng.choice(rem.size, p=q))
            item = int(rem[local_pick])
            avail[item] = False
            chosen.append(item)
            step_q.append(float(q[local_pick]))

        chosen_arr = np.array(chosen, dtype=int)
        res = lure_estimate(effects[chosen_arr], y[chosen_arr], step_q, n_total=n)
        est_totals.append(res.lure_total_relevant)
        est_outcomes.append(res.lure_total_outcome)
        if not np.isnan(res.lure_relevant_mean):
            est_lure_means.append(res.lure_relevant_mean)
            est_naive_means.append(res.naive_relevant_mean)

    # Full-corpus LURE weights must equal 1
    assert np.allclose(lure_weights(n, np.full(n, 0.5)), np.ones(n))

    # Linear LURE estimators (total relevant count and total relevant outcome sum) are exact unbiased
    true_total_outcome = float(np.sum(effects[:20]))  # +4.0
    assert abs(float(np.mean(est_totals)) - true_total_rel) < 0.7
    assert abs(float(np.mean(est_outcomes)) - true_total_outcome) < 0.8
    # Ratio of unbiased expectations matches true pooled mean tightly
    ratio_of_means = float(np.mean(est_outcomes)) / float(np.mean(est_totals))
    assert abs(ratio_of_means - true_rel_mean) < 0.04
    # Even per-trial Hajek-LURE ratio dramatically cuts bias relative to naive unweighted mean
    naive_bias = abs(float(np.mean(est_naive_means)) - true_rel_mean)
    lure_bias = abs(float(np.mean(est_lure_means)) - true_rel_mean)
    assert naive_bias > 0.35
    assert lure_bias < 0.3 * naive_bias


def test_audit_selection_bias_recovers_injected_skew() -> None:
    """Post-hoc DSSD-style auditor surfaces over- and under-represented conjunctive subgroups."""
    rng = np.random.default_rng(11)
    n = 400
    facets = pd.DataFrame(
        {
            "setting": rng.choice(["HIC", "LMIC"], size=n, p=[0.6, 0.4]),
            "rob": rng.choice(["Low", "High"], size=n, p=[0.5, 0.5]),
            "year": rng.choice(["old", "recent"], size=n, p=[0.5, 0.5]),
        }
    )
    # Strongly over-select setting=HIC & rob=Low, under-select setting=LMIC
    probs = np.full(n, 0.10)
    probs[(facets["setting"] == "HIC") & (facets["rob"] == "Low")] = 0.65
    probs[facets["setting"] == "LMIC"] = 0.03
    screened = rng.random(n) < probs

    audit = audit_selection_bias(screened, facets, include_pairs=True, min_support=15, top_k=8)
    assert not audit.empty
    over = audit[audit["direction"] == "over_represented"]["subgroup"].tolist()
    under = audit[audit["direction"] == "under_represented"]["subgroup"].tolist()
    assert any("setting=HIC" in s and "rob=Low" in s for s in over[:3])
    assert any("setting=LMIC" in s for s in under[:3])
    lmic_row = audit[audit["subgroup"] == "setting=LMIC"].iloc[0]
    assert lmic_row["direction"] == "under_represented"
    assert lmic_row["lift"] < 0.5
