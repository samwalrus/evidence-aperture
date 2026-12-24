"""Unit tests verifying rAUC identities, unified Holder/Renyi rU_{q*,gamma}, random-sample audit, and conditioned bias testing."""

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
    estimate_missed_relevant,
    rauc,
    ru_theta,
    subgroup_recall_at_rate,
    tpr_curve,
    utility_curve,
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

    assert rauc(y, order, RateDistribution.uniform(1.0)) == pytest.approx(expected_rauc, abs=1e-10)


def test_rate_distribution_beta_matches_dense_quadrature() -> None:
    """Analytical Beta piecewise-linear integral matches fine numerical quadrature."""
    rng = np.random.default_rng(7)
    n = 80
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, size=10, replace=False)] = 1
    order = rng.permutation(n)
    curve = tpr_curve(y, order)

    from scipy.stats import beta as beta_dist

    for dist in [
        RateDistribution.uniform(0.23),
        RateDistribution.beta(2.0, 18.0, r_max=1.0),
        RateDistribution.beta(1.5, 4.0, r_max=0.35),
    ]:
        exact = dist.integrate_curve(curve)
        grid_n = 200_000
        u = (np.arange(grid_n) + 0.5) / grid_n
        r = u * dist.r_max
        pdf = beta_dist.pdf(u, dist.a, dist.b) / dist.r_max
        f_vals = np.interp(r, np.linspace(0.0, 1.0, n + 1), curve)
        numerical = float(np.mean(f_vals * pdf) * dist.r_max)
        assert exact == pytest.approx(numerical, abs=5e-4)


def test_unified_ru_nests_rauc_at_gamma_one_for_any_target() -> None:
    """When gamma = 1.0 over disjoint subgroups, rU_{q*, 1} == rAUC identically for ANY target q*."""
    rng = np.random.default_rng(99)
    n = 200
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, size=24, replace=False)] = 1
    subgroups = rng.choice(["A", "B", "C", "D"], size=n, p=[0.5, 0.25, 0.15, 0.10])
    order = rng.permutation(n)

    for dist in [
        RateDistribution.uniform(1.0),
        RateDistribution.uniform(0.20),
        RateDistribution.beta(2.0, 18.0),
        RateDistribution.discrete([0.05, 0.10, 0.20]),
    ]:
        base = rauc(y, order, dist)
        for target in ["tempered", "proportional", "equal", {"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4}]:
            nested = ru_theta(y, order, subgroups, rate_dist=dist, gamma=1.0, target=target)
            assert nested == pytest.approx(base, abs=1e-12)


def test_holder_bhattacharyya_decomposition_and_no_size_inversion() -> None:
    """Verify exact Bhattacharyya decomposition at gamma=0.5 and no small-group size inversion."""
    # Sizes 48, 18, 10, 4 (total 80 positives inside N=160)
    sizes = [48, 18, 10, 4]
    names = ["A", "B", "C", "D"]
    n_pos = sum(sizes)
    n = 160
    y = np.zeros(n, dtype=int)
    sub = np.array(["bg"] * n, dtype=object)
    groups = {}
    cursor = 0
    for nm, sz in zip(names, sizes):
        idxs = list(range(cursor, cursor + sz))
        y[idxs] = 1
        sub[idxs] = nm
        groups[nm] = idxs
        cursor += sz
    negs = list(range(cursor, n))

    def build_order(counts_at_20: list[int]) -> np.ndarray:
        first20 = []
        rest = []
        for nm, c in zip(names, counts_at_20):
            first20.extend(groups[nm][:c])
            rest.extend(groups[nm][c:])
        assert len(first20) == 20
        return np.array(first20 + rest + negs, dtype=int)

    # Compare allocations of 20 finds:
    # - Proportional to (48, 18, 10, 4): (12, 5, 2, 1)
    # - Tempered (alpha=0.5, sqrt-proportional): (8, 5, 4, 3)
    # - Equal-count (capped at n_D=4): (6, 5, 5, 4)
    # - Inverted (what old equal-weight fractional utility preferred): (3, 5, 8, 4)
    # - Monoculture: (20, 0, 0, 0)
    ord_prop = build_order([12, 5, 2, 1])
    ord_temp = build_order([8, 5, 4, 3])
    ord_eq = build_order([6, 5, 5, 4])
    ord_inv = build_order([3, 5, 8, 4])
    ord_mono = build_order([20, 0, 0, 0])

    # Exact Bhattacharyya decomposition check at k=20 for proportional target, gamma=0.5
    curve_prop = utility_curve(y, ord_prop, sub, gamma=0.5, target="proportional")
    q_star = np.array(sizes, dtype=float) / n_pos
    q_hat = np.array([12, 5, 2, 1], dtype=float) / 20.0
    expected_u20 = np.sqrt(20.0 / n_pos) * float(np.sum(np.sqrt(q_star * q_hat)))
    assert curve_prop[20] == pytest.approx(expected_u20, abs=1e-12)

    # Proportional target strictly prefers proportional (12, 5, 2, 1) over tempered, equal, inverted, monoculture
    u_prop_at_20 = {
        label: utility_curve(y, o, sub, gamma=0.35, target="proportional")[20]
        for label, o in [("prop", ord_prop), ("temp", ord_temp), ("eq", ord_eq), ("inv", ord_inv), ("mono", ord_mono)]
    }
    assert u_prop_at_20["prop"] > u_prop_at_20["temp"] > u_prop_at_20["eq"] > u_prop_at_20["inv"] > u_prop_at_20["mono"]

    # Tempered target (alpha=0.5) strictly prefers tempered (8, 5, 4, 3) over proportional, equal, inverted, monoculture!
    u_temp_at_20 = {
        label: utility_curve(y, o, sub, gamma=0.35, target="tempered", target_alpha=0.5)[20]
        for label, o in [("prop", ord_prop), ("temp", ord_temp), ("eq", ord_eq), ("inv", ord_inv), ("mono", ord_mono)]
    }
    assert u_temp_at_20["temp"] > u_temp_at_20["prop"] > u_temp_at_20["mono"]
    assert u_temp_at_20["temp"] > u_temp_at_20["eq"] > u_temp_at_20["inv"] > u_temp_at_20["mono"]

    # Equal target strictly prefers equal-count (6, 5, 5, 4) over inverted (3, 5, 8, 4) and monoculture!
    u_eq_at_20 = {
        label: utility_curve(y, o, sub, gamma=0.35, target="equal")[20]
        for label, o in [("prop", ord_prop), ("temp", ord_temp), ("eq", ord_eq), ("inv", ord_inv), ("mono", ord_mono)]
    }
    assert u_eq_at_20["eq"] > u_eq_at_20["inv"]
    assert u_eq_at_20["eq"] > u_eq_at_20["temp"] > u_eq_at_20["prop"] > u_eq_at_20["mono"]


def test_mona_lisa_separation_equal_rauc_higher_ru() -> None:
    """Two rankings with identical rAUC are cleanly separated by unified rU_{q*, gamma}."""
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

    order_mono = np.array(
        group_indices["A"] + group_indices["B"] + group_indices["C"] + group_indices["D"] + neg_indices, dtype=int
    )
    order_div = np.array(
        [
            group_indices["A"][0], group_indices["B"][0], group_indices["C"][0], group_indices["D"][0],
            group_indices["A"][1], group_indices["B"][1], group_indices["C"][1], group_indices["D"][1],
            *group_indices["A"][2:],
            *neg_indices,
        ],
        dtype=int,
    )

    dist = RateDistribution.uniform(0.10)
    assert rauc(y, order_mono, dist) == pytest.approx(rauc(y, order_div, dist), abs=1e-12)

    for target in ("proportional", "equal"):
        assert ru_theta(y, order_div, subgroups, rate_dist=dist, gamma=0.5, target=target) > ru_theta(
            y, order_mono, subgroups, rate_dist=dist, gamma=0.5, target=target
        )
    assert ru_theta(y, order_div, subgroups, rate_dist=dist, concavity="alpha_ndcg") > ru_theta(
        y, order_mono, subgroups, rate_dist=dist, concavity="alpha_ndcg"
    )
    assert budget_to_all_subgroups(y, order_div, subgroups) < budget_to_all_subgroups(y, order_mono, subgroups)
    assert worst_subgroup_recall(y, order_div, subgroups, rate=0.06) > worst_subgroup_recall(
        y, order_mono, subgroups, rate=0.06
    )
    kl_mono, tv_mono = calibration_divergence_at_rate(y, order_mono, subgroups, rate=0.06)
    kl_div, tv_div = calibration_divergence_at_rate(y, order_div, subgroups, rate=0.06)
    assert kl_div < kl_mono and tv_div < tv_mono
    assert all(v > 0.0 for v in subgroup_recall_at_rate(y, order_div, subgroups, rate=0.06).values())


def test_separate_random_sample_missed_evidence_ci_coverage() -> None:
    """Separate random audit sample gives calibrated Clopper-Pearson coverage for missed relevant count."""
    rng = np.random.default_rng(2026)
    n_unscreened = 1800
    true_missed = 36  # 2% residual prevalence in unscreened pool
    pool = np.zeros(n_unscreened, dtype=int)
    pool[:true_missed] = 1

    covered = 0
    estimates = []
    n_trials = 400
    for _ in range(n_trials):
        sample = rng.choice(pool, size=100, replace=False)
        est = estimate_missed_relevant(
            n_screened_relevant=44,
            n_unscreened=n_unscreened,
            audit_sample_labels=sample,
            confidence=0.95,
        )
        estimates.append(est.est_missed_relevant)
        if est.missed_ci_low <= true_missed <= est.missed_ci_high:
            covered += 1

    # Unbiased point estimate and conservative >= 93% Clopper-Pearson interval coverage
    assert abs(float(np.mean(estimates)) - true_missed) < 2.0
    assert covered / n_trials >= 0.93


def test_conditioned_audit_zero_false_flags_on_oracle_and_calibrated_on_random() -> None:
    """Relevance-conditioned FDR audit never flags an oracle screener and stays calibrated under random screening."""
    rng = np.random.default_rng(11)
    n = 500
    # Replicate Appenzeller-Herzog pattern: 200 short abstracts that are ALL irrelevant, 300 medium/long with 60 positives
    abstract_len = np.array(["short"] * 200 + ["medium"] * 300)
    setting = rng.choice(["HIC", "LMIC"], size=n, p=[0.6, 0.4])
    rob = rng.choice(["Low", "High"], size=n, p=[0.5, 0.5])
    facets = pd.DataFrame({"abstract_len": abstract_len, "setting": setting, "rob": rob})

    y = np.zeros(n, dtype=int)
    y[rng.choice(np.arange(200, 500), size=60, replace=False)] = 1

    # 1. Oracle screener screens ONLY the 60 relevant records (0 short abstracts screened!)
    oracle_screened = y == 1
    audit_oracle = audit_selection_bias(oracle_screened, facets, y=y, min_support=5, alpha=0.05)
    assert audit_oracle.empty
    assert audit_oracle.attrs["underpowered"] is True
    assert "Underpowered" in audit_oracle.attrs["power_note"]

    # 2. Purely random screening of 50% of relevant items across 80 trials: calibrated FDR (<= 10% trials flag anything)
    false_alarm_trials = 0
    for t in range(80):
        t_rng = np.random.default_rng(1000 + t)
        rand_screened = t_rng.random(n) < 0.5
        aud = audit_selection_bias(rand_screened, facets, y=y, min_support=5, alpha=0.05)
        if not aud.empty:
            false_alarm_trials += 1
    assert false_alarm_trials / 80.0 <= 0.10

    # 3. Genuine recall bias among relevant studies (HIC recalled 85%, LMIC recalled 10%): cleanly detected!
    biased_screened = np.zeros(n, dtype=bool)
    for i in np.flatnonzero(y == 1):
        p = 0.85 if setting[i] == "HIC" else 0.10
        biased_screened[i] = rng.random() < p
    audit_biased = audit_selection_bias(biased_screened, facets, y=y, min_support=5, alpha=0.05)
    assert not audit_biased.empty
    under = audit_biased[audit_biased["direction"] == "under_represented"]["subgroup"].tolist()
    assert any("setting=LMIC" in s for s in under)
    assert float(audit_biased["q_value"].min()) <= 0.05
