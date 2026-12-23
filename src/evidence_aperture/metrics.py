"""Core evaluation metrics, rate-weighted diversified utility (rU_theta), LURE IPW, and bias auditing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist


@dataclass(frozen=True)
class RateDistribution:
    """Distribution p(r) over screening rates r in (0, 1].

    Supports:
    - Continuous Beta(a, b) scaled to [0, r_max] (includes Uniform[0, r_max] as a=1, b=1).
    - Discrete budget points with optional weights.
    """

    kind: Literal["beta", "discrete"]
    a: float = 1.0
    b: float = 1.0
    r_max: float = 1.0
    rates: Optional[Tuple[float, ...]] = None
    weights: Optional[Tuple[float, ...]] = None

    @classmethod
    def uniform(cls, r_max: float = 1.0) -> "RateDistribution":
        if not (0.0 < r_max <= 1.0):
            raise ValueError(f"r_max must be in (0, 1], got {r_max}")
        return cls(kind="beta", a=1.0, b=1.0, r_max=float(r_max))

    @classmethod
    def beta(cls, a: float, b: float, r_max: float = 1.0) -> "RateDistribution":
        if a <= 0.0 or b <= 0.0:
            raise ValueError(f"Beta parameters must be > 0, got a={a}, b={b}")
        if not (0.0 < r_max <= 1.0):
            raise ValueError(f"r_max must be in (0, 1], got {r_max}")
        return cls(kind="beta", a=float(a), b=float(b), r_max=float(r_max))

    @classmethod
    def discrete(
        cls,
        rates: Sequence[float],
        weights: Optional[Sequence[float]] = None,
    ) -> "RateDistribution":
        r_arr = np.asarray(rates, dtype=float)
        if r_arr.ndim != 1 or r_arr.size == 0:
            raise ValueError("rates must be a non-empty 1D sequence")
        if np.any(r_arr <= 0.0) or np.any(r_arr > 1.0):
            raise ValueError("all discrete rates must lie in (0, 1]")
        if weights is None:
            w_arr = np.full_like(r_arr, 1.0 / r_arr.size)
        else:
            w_arr = np.asarray(weights, dtype=float)
            if w_arr.shape != r_arr.shape or np.any(w_arr < 0.0) or w_arr.sum() <= 0.0:
                raise ValueError("weights must match rates shape, be non-negative, and sum > 0")
            w_arr = w_arr / w_arr.sum()
        return cls(
            kind="discrete",
            rates=tuple(float(x) for x in r_arr),
            weights=tuple(float(x) for x in w_arr),
        )

    def integrate_curve(self, curve: np.ndarray) -> float:
        """Analytically integrate a piecewise-linear curve over rates 0/N, 1/N, ..., N/N."""
        vals = np.asarray(curve, dtype=float)
        if vals.ndim != 1 or vals.size < 2:
            raise ValueError("curve must be a 1D array of length N + 1 (N >= 1)")
        n = vals.size - 1
        r_grid = np.linspace(0.0, 1.0, n + 1)

        if self.kind == "discrete":
            assert self.rates is not None and self.weights is not None
            r_eval = np.asarray(self.rates, dtype=float)
            w_eval = np.asarray(self.weights, dtype=float)
            interp_vals = np.interp(r_eval, r_grid, vals)
            return float(np.dot(w_eval, interp_vals))

        # Exact piecewise-linear integral against Beta(a, b) scaled onto [0, r_max]:
        # F(r) = I_{r / r_max}(a, b)
        # M1(r) = int_0^r u p(u) du = r_max * (a / (a + b)) * I_{r / r_max}(a + 1, b)
        u = np.clip(r_grid / self.r_max, 0.0, 1.0)
        cdf = beta_dist.cdf(u, self.a, self.b)
        m1 = self.r_max * (self.a / (self.a + self.b)) * beta_dist.cdf(u, self.a + 1.0, self.b)

        slopes = (vals[1:] - vals[:-1]) * n
        intercepts = vals[:-1] - slopes * r_grid[:-1]
        integral = np.sum(intercepts * np.diff(cdf) + slopes * np.diff(m1))
        return float(integral)


def _validate_order_and_labels(
    y: Sequence[int] | np.ndarray,
    order: Sequence[int] | np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=float)
    order_arr = np.asarray(order, dtype=int)
    if y_arr.ndim != 1:
        raise ValueError("y must be a 1D binary array")
    if order_arr.ndim != 1 or order_arr.size == 0:
        raise ValueError("order must be a non-empty 1D index array")
    if np.any((y_arr != 0.0) & (y_arr != 1.0)):
        raise ValueError("y must contain only 0 and 1 values")
    if order_arr.size != y_arr.size:
        raise ValueError(
            f"order length ({order_arr.size}) must equal y length ({y_arr.size}) for full-curve metrics"
        )
    if np.unique(order_arr).size != y_arr.size or order_arr.min() < 0 or order_arr.max() >= y_arr.size:
        raise ValueError("order must be a valid permutation of 0..N-1")
    return y_arr, order_arr


def encode_subgroups(
    subgroups: Union[Sequence[object], np.ndarray, pd.Series],
) -> Tuple[np.ndarray, List[str]]:
    """Convert 1D categorical subgroup labels or a 2D membership matrix into (M, names)."""
    arr = np.asarray(subgroups)
    if arr.ndim == 2:
        m = arr.astype(float)
        if np.any(m < 0.0):
            raise ValueError("Subgroup memberships must be non-negative")
        names = [f"g_{j}" for j in range(m.shape[1])]
        return m, names
    if arr.ndim != 1:
        raise ValueError("subgroups must be 1D labels or a 2D membership matrix")
    unique_vals = list(dict.fromkeys(arr.tolist()))
    idx_map = {val: idx for idx, val in enumerate(unique_vals)}
    m = np.zeros((arr.size, len(unique_vals)), dtype=float)
    for row, val in enumerate(arr.tolist()):
        m[row, idx_map[val]] = 1.0
    names = [str(val) for val in unique_vals]
    return m, names


def _resolve_weights(
    active_mass: np.ndarray,
    active_names: Sequence[str],
    subgroup_weights: Union[Literal["equal", "proportional"], Sequence[float], Dict[str, float]],
) -> np.ndarray:
    m_active = active_mass.size
    if isinstance(subgroup_weights, str):
        if subgroup_weights == "equal":
            w = np.full(m_active, 1.0 / m_active, dtype=float)
        elif subgroup_weights == "proportional":
            w = active_mass / active_mass.sum()
        else:
            raise ValueError(f"Unknown subgroup_weights preset: {subgroup_weights}")
    elif isinstance(subgroup_weights, dict):
        w = np.array([float(subgroup_weights.get(name, 1.0)) for name in active_names], dtype=float)
    else:
        w = np.asarray(subgroup_weights, dtype=float)
        if w.shape != (m_active,):
            raise ValueError(
                f"Expected subgroup_weights of length {m_active} (matching active subgroups), got {w.shape}"
            )
    if np.any(w < 0.0) or w.sum() <= 0.0:
        raise ValueError("subgroup_weights must be non-negative and sum > 0")
    return w / w.sum()


def tpr_curve(
    y: Sequence[int] | np.ndarray,
    order: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Return exact cumulative recall (TPR) curve of length N + 1 over rates 0/N..N/N."""
    y_arr, order_arr = _validate_order_and_labels(y, order)
    n_pos = float(y_arr.sum())
    if n_pos <= 0.0:
        raise ValueError("y must contain at least one positive label")
    cum_pos = np.cumsum(y_arr[order_arr])
    return np.concatenate(([0.0], cum_pos / n_pos))


def rauc(
    y: Sequence[int] | np.ndarray,
    order: Sequence[int] | np.ndarray,
    rate_dist: Optional[RateDistribution] = None,
) -> float:
    """Rate-Weighted AUC (Millard, Flach, & Higgins, ECML PKDD 2014).

    Defaults to Uniform[0, 1], where rAUC = (1 - pi_1) * ROC_AUC + pi_1 / 2.
    """
    dist = rate_dist if rate_dist is not None else RateDistribution.uniform(1.0)
    return dist.integrate_curve(tpr_curve(y, order))


def utility_curve(
    y: Sequence[int] | np.ndarray,
    order: Sequence[int] | np.ndarray,
    memberships: Union[np.ndarray, Sequence[object], pd.Series],
    *,
    mode: Literal["coverage", "calibrated"] = "coverage",
    concavity: Literal["power", "alpha_ndcg"] = "power",
    gamma: float = 0.5,
    alpha: float = 0.5,
    subgroup_weights: Union[
        Literal["equal", "proportional"], Sequence[float], Dict[str, float]
    ] = "equal",
    subgroup_names: Optional[Sequence[str]] = None,
    target_dist: Optional[Union[Sequence[float], Dict[str, float]]] = None,
    lambda_cal: float = 1.0,
    smoothing_eta: float = 0.01,
) -> np.ndarray:
    """Compute the prefix utility curve U_theta(S_k) of length N + 1 for k = 0..N."""
    y_arr, order_arr = _validate_order_and_labels(y, order)
    if y_arr.sum() <= 0.0:
        raise ValueError("y must contain at least one positive label")

    m_mat, inferred_names = encode_subgroups(memberships)
    if m_mat.shape[0] != y_arr.size:
        raise ValueError("memberships row count must match length of y")
    names = list(subgroup_names) if subgroup_names is not None else inferred_names
    if len(names) != m_mat.shape[1]:
        raise ValueError("subgroup_names length must match memberships column count")

    # Relevant mass matrix (N, m)
    rel_m = m_mat * y_arr[:, None]
    total_mass = rel_m.sum(axis=0)
    active_mask = total_mass > 0.0
    if not np.any(active_mask):
        raise ValueError("No subgroup has positive relevant mass")

    active_rel_m = rel_m[:, active_mask]
    active_totals = total_mass[active_mask]
    active_names = [name for name, keep in zip(names, active_mask) if keep]

    ordered_mass = active_rel_m[order_arr]
    cum_mass = np.vstack([np.zeros((1, active_totals.size)), np.cumsum(ordered_mass, axis=0)])

    if mode == "coverage":
        w = _resolve_weights(active_totals, active_names, subgroup_weights)
        if concavity == "power":
            if not (0.0 < gamma <= 1.0):
                raise ValueError(f"gamma must be in (0, 1], got {gamma}")
            cov = np.clip(cum_mass / active_totals[None, :], 0.0, 1.0)
            gains = np.power(cov, gamma)
        elif concavity == "alpha_ndcg":
            if not (0.0 < alpha < 1.0):
                raise ValueError(f"alpha must be in (0, 1), got {alpha}")
            denom = 1.0 - np.power(1.0 - alpha, active_totals)
            gains = (1.0 - np.power(1.0 - alpha, cum_mass)) / denom[None, :]
        else:
            raise ValueError(f"Unknown concavity: {concavity}")
        return gains @ w

    if mode == "calibrated":
        if lambda_cal < 0.0:
            raise ValueError(f"lambda_cal must be >= 0, got {lambda_cal}")
        if not (0.0 < smoothing_eta < 1.0):
            raise ValueError(f"smoothing_eta must be in (0, 1), got {smoothing_eta}")
        if target_dist is None:
            q_star = active_totals / active_totals.sum()
        elif isinstance(target_dist, dict):
            q_star = np.array([float(target_dist.get(name, 0.0)) for name in active_names], dtype=float)
            q_star = q_star / q_star.sum()
        else:
            q_star = np.asarray(target_dist, dtype=float)
            if q_star.shape == (m_mat.shape[1],):
                q_star = q_star[active_mask]
            if q_star.shape != (active_totals.size,):
                raise ValueError("target_dist shape does not match active subgroups")
            q_star = q_star / q_star.sum()

        recall = tpr_curve(y_arr, order_arr)
        row_sums = cum_mass.sum(axis=1)
        curve = np.zeros_like(recall)
        nz = row_sums > 0.0
        q_hat = cum_mass[nz] / row_sums[nz, None]
        # Steck (2018) smoothed distribution to keep KL finite when a subgroup has 0 hits
        q_tilde = (1.0 - smoothing_eta) * q_hat + smoothing_eta * q_star[None, :]
        mask_pos = q_star > 0.0
        kl = np.sum(
            q_star[None, mask_pos] * np.log(q_star[None, mask_pos] / q_tilde[:, mask_pos]),
            axis=1,
        )
        curve[nz] = recall[nz] * np.exp(-lambda_cal * kl)
        return curve

    raise ValueError(f"Unknown mode: {mode}")


def ru_theta(
    y: Sequence[int] | np.ndarray,
    order: Sequence[int] | np.ndarray,
    memberships: Union[np.ndarray, Sequence[object], pd.Series],
    rate_dist: Optional[RateDistribution] = None,
    **utility_kwargs,
) -> float:
    """Rate-Weighted Diversified Utility rU_theta = int U_theta(S_r) p(r) dr."""
    dist = rate_dist if rate_dist is not None else RateDistribution.uniform(1.0)
    curve = utility_curve(y, order, memberships, **utility_kwargs)
    return dist.integrate_curve(curve)


def subgroup_recall_at_rate(
    y: Sequence[int] | np.ndarray,
    order: Sequence[int] | np.ndarray,
    memberships: Union[np.ndarray, Sequence[object], pd.Series],
    rate: float,
    subgroup_names: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Return recall per active relevant subgroup at screening rate r in (0, 1]."""
    if not (0.0 < rate <= 1.0):
        raise ValueError(f"rate must be in (0, 1], got {rate}")
    y_arr, order_arr = _validate_order_and_labels(y, order)
    m_mat, inferred_names = encode_subgroups(memberships)
    names = list(subgroup_names) if subgroup_names is not None else inferred_names

    k = max(1, int(np.floor(rate * y_arr.size)))
    prefix = order_arr[:k]
    rel_all = m_mat * y_arr[:, None]
    totals = rel_all.sum(axis=0)
    found = rel_all[prefix].sum(axis=0)
    return {
        names[j]: float(found[j] / totals[j])
        for j in range(m_mat.shape[1])
        if totals[j] > 0.0
    }


def worst_subgroup_recall(
    y: Sequence[int] | np.ndarray,
    order: Sequence[int] | np.ndarray,
    memberships: Union[np.ndarray, Sequence[object], pd.Series],
    rate: float,
) -> float:
    """Minimum recall achieved across all active relevant subgroups at screening rate r."""
    recalls = subgroup_recall_at_rate(y, order, memberships, rate)
    return float(min(recalls.values()))


def budget_to_all_subgroups(
    y: Sequence[int] | np.ndarray,
    order: Sequence[int] | np.ndarray,
    memberships: Union[np.ndarray, Sequence[object], pd.Series],
    min_hits_per_subgroup: float = 1.0,
) -> float:
    """Minimum screening rate r = k/N needed to hit at least `min_hits_per_subgroup` in every active subgroup."""
    y_arr, order_arr = _validate_order_and_labels(y, order)
    m_mat, _ = encode_subgroups(memberships)
    rel_m = m_mat * y_arr[:, None]
    totals = rel_m.sum(axis=0)
    active = totals > 0.0
    active_rel = rel_m[:, active]
    thresholds = np.minimum(min_hits_per_subgroup, totals[active])

    cum = np.cumsum(active_rel[order_arr], axis=0)
    satisfied = np.all(cum >= thresholds[None, :] - 1e-12, axis=1)
    hits = np.flatnonzero(satisfied)
    if hits.size == 0:
        return 1.0
    return float((hits[0] + 1) / y_arr.size)


def calibration_divergence_at_rate(
    y: Sequence[int] | np.ndarray,
    order: Sequence[int] | np.ndarray,
    memberships: Union[np.ndarray, Sequence[object], pd.Series],
    rate: float,
    target_dist: Optional[Sequence[float]] = None,
    smoothing_eta: float = 0.01,
) -> Tuple[float, float]:
    """Return (smoothed KL divergence, Total Variation distance) between target and screened subgroup mix at rate r."""
    if not (0.0 < rate <= 1.0):
        raise ValueError(f"rate must be in (0, 1], got {rate}")
    y_arr, order_arr = _validate_order_and_labels(y, order)
    m_mat, _ = encode_subgroups(memberships)
    rel_m = m_mat * y_arr[:, None]
    totals = rel_m.sum(axis=0)
    active = totals > 0.0
    active_totals = totals[active]

    if target_dist is None:
        q_star = active_totals / active_totals.sum()
    else:
        q_star = np.asarray(target_dist, dtype=float)
        if q_star.shape == (m_mat.shape[1],):
            q_star = q_star[active]
        q_star = q_star / q_star.sum()

    k = max(1, int(np.floor(rate * y_arr.size)))
    found = rel_m[order_arr[:k]][:, active].sum(axis=0)
    if found.sum() <= 0.0:
        q_hat = np.zeros_like(q_star)
    else:
        q_hat = found / found.sum()

    q_tilde = (1.0 - smoothing_eta) * q_hat + smoothing_eta * q_star
    pos = q_star > 0.0
    kl = float(np.sum(q_star[pos] * np.log(q_star[pos] / q_tilde[pos])))
    tv = float(0.5 * np.sum(np.abs(q_star - q_hat)))
    return kl, tv


def lure_weights(n_total: int, step_probs: Sequence[float] | np.ndarray) -> np.ndarray:
    """Compute exact LURE weights (Farquhar, Gal, & Rainforth, ICLR 2021) for adaptive without-replacement sampling.

    For K sequential draws from a pool of size N, with step_probs[t-1] = q_t(d_t) being the
    conditional selection probability of the t-th drawn item from the remaining N - t + 1 items:
        v_t = 1 + ((N - K) / (N - t)) * (1 / ((N - t + 1) * q_t) - 1)   for t < N
        v_N = 1.0                                                       when K == N
    """
    q = np.asarray(step_probs, dtype=float)
    k = q.size
    if k == 0 or k > n_total:
        raise ValueError(f"Number of draws K={k} must be in [1, N={n_total}]")
    if np.any(q <= 0.0) or np.any(q > 1.0 + 1e-12):
        raise ValueError("All step_probs must lie in (0, 1]")

    if k == n_total:
        return np.ones(k, dtype=float)

    t = np.arange(1, k + 1, dtype=float)
    remaining_before = n_total - t + 1.0
    remaining_after = n_total - t
    v = 1.0 + ((n_total - k) / remaining_after) * (1.0 / (remaining_before * q) - 1.0)
    return v


@dataclass(frozen=True)
class LUREEstimate:
    """Unbiased / IPW-adjusted summary statistics from adaptive without-replacement screening."""

    naive_relevant_mean: float
    lure_relevant_mean: float
    lure_total_outcome: float
    lure_total_relevant: float
    lure_estimated_recall: float
    effective_sample_size: float
    n_screened: int
    n_relevant_found: int


def lure_estimate(
    values: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    step_probs: Sequence[float] | np.ndarray,
    n_total: int,
) -> LUREEstimate:
    """Compute naive vs. LURE/Hajek IPW estimates for pooled study outcomes and residual recall."""
    vals = np.asarray(values, dtype=float)
    y = np.asarray(labels, dtype=float)
    q = np.asarray(step_probs, dtype=float)
    if not (vals.shape == y.shape == q.shape) or vals.ndim != 1:
        raise ValueError("values, labels, and step_probs must be 1D arrays of equal length K")

    k = vals.size
    v = lure_weights(n_total=n_total, step_probs=q)
    rel_mask = y > 0.5
    n_rel_found = int(rel_mask.sum())

    est_total_rel = float((n_total / k) * np.sum(v * y))
    est_total_outcome = float((n_total / k) * np.sum(v * y * vals))
    if n_rel_found == 0:
        return LUREEstimate(
            naive_relevant_mean=float("nan"),
            lure_relevant_mean=float("nan"),
            lure_total_outcome=est_total_outcome,
            lure_total_relevant=est_total_rel,
            lure_estimated_recall=0.0,
            effective_sample_size=0.0,
            n_screened=k,
            n_relevant_found=0,
        )

    naive_mean = float(np.mean(vals[rel_mask]))
    rel_weights = v[rel_mask]
    w_sum = float(np.sum(rel_weights))
    lure_mean = float(np.sum(rel_weights * vals[rel_mask]) / w_sum) if abs(w_sum) > 1e-12 else float("nan")
    est_recall = float(np.clip(n_rel_found / max(est_total_rel, 1e-12), 0.0, 1.0))
    ess = float((np.sum(np.abs(rel_weights)) ** 2) / max(np.sum(rel_weights ** 2), 1e-12))

    return LUREEstimate(
        naive_relevant_mean=naive_mean,
        lure_relevant_mean=lure_mean,
        lure_total_outcome=est_total_outcome,
        lure_total_relevant=est_total_rel,
        lure_estimated_recall=est_recall,
        effective_sample_size=ess,
        n_screened=k,
        n_relevant_found=n_rel_found,
    )


def audit_selection_bias(
    screened_mask: Sequence[bool] | np.ndarray,
    facets_df: pd.DataFrame,
    *,
    include_pairs: bool = True,
    min_support: int = 10,
    max_jaccard: float = 0.7,
    top_k: int = 15,
) -> pd.DataFrame:
    """Post-hoc DSSD-style selection-bias auditor targeting `screened` vs. `unscreened`.

    Discovers interpretable single-facet and conjunctive-pair subgroups that are systematically
    over- or under-represented in the screened set, scored by Weighted Relative Accuracy (WRAcc)
    and greedily diversified by Jaccard overlap (mirroring van Leeuwen & Knobbe, 2012).
    """
    s = np.asarray(screened_mask, dtype=bool)
    n = s.size
    if len(facets_df) != n:
        raise ValueError("facets_df length must match screened_mask length")
    base_rate = float(s.mean())
    if base_rate <= 0.0 or base_rate >= 1.0:
        return pd.DataFrame(
            columns=[
                "subgroup",
                "support",
                "pool_share",
                "screened_share",
                "selection_rate",
                "lift",
                "wracc",
                "direction",
            ]
        )

    # Build atomic boolean propositions from categorical columns
    atoms: List[Tuple[str, np.ndarray]] = []
    for col in facets_df.columns:
        series = facets_df[col].astype(str)
        for val in series.unique():
            mask = (series == val).to_numpy()
            if mask.sum() >= min_support and mask.sum() < n:
                atoms.append((f"{col}={val}", mask))

    candidates: List[Tuple[str, np.ndarray]] = list(atoms)
    if include_pairs:
        for i in range(len(atoms)):
            col_i = atoms[i][0].split("=", 1)[0]
            for j in range(i + 1, len(atoms)):
                col_j = atoms[j][0].split("=", 1)[0]
                if col_i == col_j:
                    continue
                pair_mask = atoms[i][1] & atoms[j][1]
                if pair_mask.sum() >= min_support:
                    candidates.append((f"{atoms[i][0]} AND {atoms[j][0]}", pair_mask))

    scored = []
    n_screened = float(s.sum())
    for desc, mask in candidates:
        support = int(mask.sum())
        screened_in_g = int((mask & s).sum())
        sel_rate = screened_in_g / support
        wracc = (support / n) * (sel_rate - base_rate)
        lift = sel_rate / base_rate
        scored.append(
            (
                abs(wracc),
                desc,
                mask,
                {
                    "subgroup": desc,
                    "support": support,
                    "pool_share": support / n,
                    "screened_share": screened_in_g / n_screened,
                    "selection_rate": sel_rate,
                    "lift": lift,
                    "wracc": wracc,
                    "direction": "over_represented" if wracc >= 0 else "under_represented",
                },
            )
        )

    scored.sort(key=lambda item: item[0], reverse=True)

    # Greedy DSSD-style redundancy filtering balanced across over- and under-represented subgroups
    def _filter_diverse(items: list, limit: int) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        masks: List[np.ndarray] = []
        for _, _, mask, row in items:
            if len(rows) >= limit:
                break
            redundant = False
            for prev in masks:
                union = int((mask | prev).sum())
                if union > 0 and (int((mask & prev).sum()) / union) > max_jaccard:
                    redundant = True
                    break
            if not redundant:
                masks.append(mask)
                rows.append(row)
        return rows

    over_items = [item for item in scored if item[3]["wracc"] >= 0]
    under_items = [item for item in scored if item[3]["wracc"] < 0]
    half_over = (top_k + 1) // 2
    half_under = top_k - half_over

    over_rows = _filter_diverse(over_items, half_over)
    under_rows = _filter_diverse(under_items, half_under)
    # Fill any spare slots if one side had fewer candidates
    if len(over_rows) < half_over:
        under_rows = _filter_diverse(under_items, top_k - len(over_rows))
    elif len(under_rows) < half_under:
        over_rows = _filter_diverse(over_items, top_k - len(under_rows))

    combined = over_rows + under_rows
    combined.sort(key=lambda r: abs(float(r["wracc"])), reverse=True)
    return pd.DataFrame(combined)


def audit_external_shortlist(
    selected_mask: Sequence[bool] | np.ndarray,
    y: Sequence[int] | np.ndarray,
    subgroups: Union[np.ndarray, Sequence[object], pd.Series],
    facets_df: pd.DataFrame,
    *,
    subgroup_names: Optional[Sequence[str]] = None,
    min_support: int = 10,
    top_k: int = 10,
) -> Dict[str, object]:
    """Audit any external shortlist (e.g., papers cited by Claude, Gemini Deep Research, Elicit, or Undermind)
    against a locked reference pool.

    Returns overall recall, per-subgroup recall, worst-subgroup recall, calibration KL/TV divergence,
    and a balanced DSSD-style post-hoc selection-bias audit table.
    """
    sel = np.asarray(selected_mask, dtype=bool)
    y_arr = np.asarray(y, dtype=int)
    n = y_arr.size
    if sel.shape != (n,):
        raise ValueError("selected_mask length must match y length")

    n_selected = int(sel.sum())
    n_pos = int(y_arr.sum())
    if n_pos == 0:
        raise ValueError("y must contain at least one positive label")

    m_mat, inferred_names = encode_subgroups(subgroups)
    names = list(subgroup_names) if subgroup_names is not None else inferred_names
    rel_all = m_mat * y_arr[:, None]
    totals = rel_all.sum(axis=0)
    found = rel_all[sel].sum(axis=0)

    sub_recalls = {
        names[j]: float(found[j] / totals[j])
        for j in range(m_mat.shape[1])
        if totals[j] > 0.0
    }
    active = totals > 0.0
    q_star = totals[active] / totals[active].sum()
    if found[active].sum() > 0.0:
        q_hat = found[active] / found[active].sum()
    else:
        q_hat = np.zeros_like(q_star)
    q_tilde = 0.99 * q_hat + 0.01 * q_star
    cal_kl = float(np.sum(q_star * np.log(q_star / q_tilde)))
    cal_tv = float(0.5 * np.sum(np.abs(q_star - q_hat)))

    bias_table = audit_selection_bias(
        sel,
        facets_df,
        include_pairs=True,
        min_support=min_support,
        top_k=top_k,
    )

    return {
        "n_pool": n,
        "n_selected": n_selected,
        "selection_rate": float(n_selected / n),
        "precision": float(y_arr[sel].mean()) if n_selected > 0 else 0.0,
        "recall": float(y_arr[sel].sum() / n_pos),
        "subgroup_recalls": sub_recalls,
        "worst_subgroup_recall": float(min(sub_recalls.values())),
        "subgroups_missed": [name for name, rec in sub_recalls.items() if rec <= 0.0],
        "calibration_kl": cal_kl,
        "calibration_tv": cal_tv,
        "bias_audit": bias_table,
    }
