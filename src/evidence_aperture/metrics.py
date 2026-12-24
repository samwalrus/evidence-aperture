"""Core evaluation metrics: rAUC, unified target-parameterized rU_{q*, gamma}, random-sample audit, and conditioned bias testing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import fisher_exact


@dataclass(frozen=True)
class RateDistribution:
    """Distribution p(r) over screening rates r in (0, 1].

    Supports:
    - Continuous Beta(a, b) scaled to [0, r_max] (Uniform[0, r_max] when a=1, b=1).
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


def _resolve_target_dist(
    active_totals: np.ndarray,
    active_names: Sequence[str],
    target: Union[Literal["tempered", "proportional", "equal"], Sequence[float], Dict[str, float]],
    full_cols: int,
    active_mask: np.ndarray,
    target_alpha: float = 0.5,
) -> np.ndarray:
    """Resolve target subgroup distribution q* on the simplex over active relevant subgroups.

    Presets:
    - "proportional": q*_g proportional to n_g (alpha = 1.0).
    - "tempered":     q*_g proportional to n_g^{target_alpha} (default alpha = 0.5, square-root
                      tempered diversity: protects rare strata without small-group size inversion).
    - "equal":        q*_g = 1 / m (alpha = 0.0, Mona Lisa equal-count breadth).
    """
    m_active = active_totals.size
    if isinstance(target, str):
        if target == "proportional":
            q = active_totals / active_totals.sum()
        elif target == "tempered":
            if not (0.0 <= target_alpha <= 1.0):
                raise ValueError(f"target_alpha must be in [0, 1], got {target_alpha}")
            q = np.power(active_totals, target_alpha)
        elif target == "equal":
            q = np.full(m_active, 1.0 / m_active, dtype=float)
        else:
            raise ValueError(
                f"Unknown target preset: {target!r} (expected 'tempered', 'proportional', 'equal', dict, or array)"
            )
    elif isinstance(target, dict):
        q = np.array([float(target.get(name, 0.0)) for name in active_names], dtype=float)
    else:
        arr = np.asarray(target, dtype=float)
        if arr.shape == (full_cols,):
            q = arr[active_mask]
        elif arr.shape == (m_active,):
            q = arr
        else:
            raise ValueError(f"target shape {arr.shape} does not match {m_active} active subgroups")
    if np.any(q < 0.0) or q.sum() <= 0.0:
        raise ValueError("target distribution must be non-negative and sum > 0")
    return q / q.sum()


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
    gamma: float = 0.5,
    target: Union[Literal["tempered", "proportional", "equal"], Sequence[float], Dict[str, float]] = "tempered",
    target_alpha: float = 0.5,
    subgroup_names: Optional[Sequence[str]] = None,
    concavity: Literal["holder", "alpha_ndcg"] = "holder",
    alpha: float = 0.5,
) -> np.ndarray:
    """Compute unified target-parameterized prefix utility curve U_{q*, gamma}(S_k) for k = 0..N.

    Default (`concavity="holder"`):
        U_{q*, gamma}(S_k) = sum_g (q*_g)^{1 - gamma} * x_g(S_k)^gamma
                             -----------------------------------------
                             sum_g (q*_g)^{1 - gamma} * n_g^gamma

    Note on scope of exact identities:
    The exact identities below hold for a **disjoint partition (one facet at a time)** where
    sum_g x_g(S_k) = K. For multi-facet evaluations, compute per facet and average across facets.
    Also note that tempered (alpha=0.5) and equal (alpha=0) targets depend on how categories are
    partitioned (splitting a group increases its combined share), whereas proportional (alpha=1)
    is partition-invariant.

    Mathematical properties (disjoint partition):
    1. Strictly monotone submodular in subgroup hit counts x_g for gamma in (0, 1].
    2. For ANY fixed total relevant hits K = sum_g x_g and ANY gamma in (0, 1), the unique
       interior maximizer is x_g = K * q*_g (no small-group size inversion):
       - target="tempered" (default, target_alpha=0.5; q*_g proportional to p_g^alpha):
         protects rare evidence by 1/sqrt(p_g) while preserving subgroup size order.
       - target="equal" (alpha=0; q*_g = 1/m): equal-count Mona Lisa breadth across subgroups.
       - target="proportional" (alpha=1; q*_g = n_g / N_+): mirrors true relevant mix, factoring
         as (Recall)^gamma * exp(-(1 - gamma) * D_gamma(q_hat || q*)) (Bhattacharyya at gamma=0.5).
       - target={...}: explicit soft-bias lens target distribution q*_theta.
    3. Exact nesting of Millard et al. (2014) rAUC: when gamma = 1.0 over disjoint subgroups,
       U_{q*, 1}(S_k) == TPR(S_k) identically for every target q*.

    Alternative (`concavity="alpha_ndcg"`, Clarke et al., SIGIR 2008):
        Prioritizes early first-exemplar discovery (saturating rapidly after 1-3 hits per subgroup)
        rather than continued depth across subgroups.
    """
    y_arr, order_arr = _validate_order_and_labels(y, order)
    if y_arr.sum() <= 0.0:
        raise ValueError("y must contain at least one positive label")

    m_mat, inferred_names = encode_subgroups(memberships)
    if m_mat.shape[0] != y_arr.size:
        raise ValueError("memberships row count must match length of y")
    names = list(subgroup_names) if subgroup_names is not None else inferred_names
    if len(names) != m_mat.shape[1]:
        raise ValueError("subgroup_names length must match memberships column count")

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
    q_star = _resolve_target_dist(
        active_totals, active_names, target, m_mat.shape[1], active_mask, target_alpha=target_alpha
    )

    if concavity == "holder":
        if not (0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        weights = np.power(q_star, 1.0 - gamma)
        denom = float(np.sum(weights * np.power(active_totals, gamma)))
        if denom <= 0.0:
            raise ValueError("Utility normalization denominator is zero")
        return (np.power(cum_mass, gamma) @ weights) / denom

    if concavity == "alpha_ndcg":
        # Clarke et al. (SIGIR 2008) diminishing-returns subtopic coverage weighted by target q*
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        max_gain = 1.0 - np.power(1.0 - alpha, active_totals)
        gains = (1.0 - np.power(1.0 - alpha, cum_mass)) / max_gain[None, :]
        return gains @ q_star

    raise ValueError(f"Unknown concavity: {concavity!r}")


def ru_theta(
    y: Sequence[int] | np.ndarray,
    order: Sequence[int] | np.ndarray,
    memberships: Union[np.ndarray, Sequence[object], pd.Series],
    rate_dist: Optional[RateDistribution] = None,
    **utility_kwargs,
) -> float:
    """Rate-Weighted Diversified Utility rU_{q*, gamma} = int U_{q*, gamma}(S_r) p(r) dr."""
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


@dataclass(frozen=True)
class MissedEvidenceEstimate:
    """Separate random-sample estimate of residual relevant records in the unscreened pool (cf. Lewis et al., 2021)."""

    n_unscreened: int
    n_audit_sample: int
    n_audit_relevant: int
    est_missed_relevant: float
    missed_ci_low: float
    missed_ci_high: float
    est_recall: float
    recall_ci_low: float
    recall_ci_high: float


def estimate_missed_relevant(
    n_screened_relevant: int,
    n_unscreened: int,
    audit_sample_labels: Sequence[int] | np.ndarray,
    *,
    confidence: float = 0.95,
) -> MissedEvidenceEstimate:
    """Estimate missed relevant studies and recall from an independent random sample of the unscreened pool.

    Uses exact Clopper-Pearson binomial intervals on the unscreened prevalence rate (more reliable
    at tight rapid-review budgets than raw sequential IPW / LURE; cf. Lewis et al., CIKM 2021 and
    Xiao et al., 2026 CESS).
    """
    sample_y = np.asarray(audit_sample_labels, dtype=int)
    m = int(sample_y.size)
    if m == 0 or n_unscreened < 0:
        raise ValueError("audit_sample_labels must be non-empty and n_unscreened >= 0")
    x = int(sample_y.sum())
    alpha = 1.0 - confidence

    p_hat = x / m
    p_low = 0.0 if x == 0 else float(beta_dist.ppf(alpha / 2.0, x, m - x + 1))
    p_high = 1.0 if x == m else float(beta_dist.ppf(1.0 - alpha / 2.0, x + 1, m - x))

    # Account for the audit sample's known hits plus the remaining unsampled pool
    rem_unsampled = max(0, n_unscreened - m)
    est_missed = float(x + rem_unsampled * p_hat)
    missed_low = float(x + rem_unsampled * p_low)
    missed_high = float(x + rem_unsampled * p_high)

    found_prior = float(n_screened_relevant)
    denom_hat = found_prior + est_missed
    est_rec = float(found_prior / denom_hat) if denom_hat > 0 else 1.0
    rec_low = float(found_prior / (found_prior + missed_high)) if (found_prior + missed_high) > 0 else 1.0
    rec_high = float(found_prior / (found_prior + missed_low)) if (found_prior + missed_low) > 0 else 1.0

    return MissedEvidenceEstimate(
        n_unscreened=int(n_unscreened),
        n_audit_sample=m,
        n_audit_relevant=x,
        est_missed_relevant=est_missed,
        missed_ci_low=missed_low,
        missed_ci_high=missed_high,
        est_recall=est_rec,
        recall_ci_low=rec_low,
        recall_ci_high=rec_high,
    )


def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values."""
    m = pvals.size
    if m == 0:
        return np.empty(0, dtype=float)
    order = np.argsort(pvals)
    ranked_p = pvals[order]
    ranks = np.arange(1, m + 1, dtype=float)
    q_ranked = ranked_p * m / ranks
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q = np.empty(m, dtype=float)
    q[order] = q_ranked
    return q


def audit_selection_bias(
    screened_mask: Sequence[bool] | np.ndarray,
    facets_df: pd.DataFrame,
    *,
    y: Optional[Sequence[int] | np.ndarray] = None,
    include_pairs: bool = True,
    min_support: int = 5,
    max_jaccard: float = 0.7,
    alpha: float = 0.05,
    fdr_control: bool = True,
    top_k: int = 10,
) -> pd.DataFrame:
    """Relevance-conditioned, statistically calibrated selection-bias auditor.

    CRITICAL DESIGN RULE:
    - When `y` (ground-truth relevance) is supplied (offline / retrospective audit), auditing is
      conditioned strictly on the relevant pool (`y == 1`): testing whether P(screened | g, y=1)
      differs significantly from P(screened | y=1). An oracle screener (100% recall) or a screener
      that merely drops irrelevant short abstracts will produce ZERO false bias flags.
    - Every candidate subgroup is tested via a two-sided Fisher exact test with optional
      Benjamini-Hochberg FDR correction (`q_value <= alpha`), so purely random screening produces
      calibrated false-positive rates rather than always emitting top-k noise.
    """
    s_full = np.asarray(screened_mask, dtype=bool)
    if len(facets_df) != s_full.size:
        raise ValueError("facets_df length must match screened_mask length")

    if y is not None:
        y_arr = np.asarray(y, dtype=int)
        if y_arr.shape != s_full.shape:
            raise ValueError("y length must match screened_mask length")
        eval_mask = y_arr == 1
        s = s_full[eval_mask]
        df_eval = facets_df.loc[eval_mask].reset_index(drop=True)
    else:
        s = s_full
        df_eval = facets_df.reset_index(drop=True)

    cols = [
        "subgroup",
        "support",
        "pool_share",
        "screened_share",
        "selection_rate",
        "lift",
        "wracc",
        "p_value",
        "q_value",
        "direction",
    ]
    n = s.size
    n_screened = int(s.sum())
    n_missed = n - n_screened
    underpowered = (y is not None) and (n < 20 or n_missed < 5)
    power_note = (
        f"Underpowered for subgroup recall bias testing (N_pos={n}, missed={n_missed})."
        if underpowered
        else (
            f"Powered only for large subgroup recall gaps (N_pos={n}, missed={n_missed})."
            if y is not None and n < 80
            else ""
        )
    )

    def _attach_meta(df_out: pd.DataFrame) -> pd.DataFrame:
        df_out.attrs["conditioned_on_relevance"] = y is not None
        df_out.attrs["n_evaluated"] = int(n)
        df_out.attrs["n_screened"] = int(n_screened)
        df_out.attrs["n_missed"] = int(n_missed)
        df_out.attrs["underpowered"] = bool(underpowered)
        df_out.attrs["power_note"] = power_note
        return df_out

    if n == 0 or n_screened == 0 or n_screened == n:
        return _attach_meta(pd.DataFrame(columns=cols))

    base_rate = n_screened / n

    atoms: List[Tuple[str, np.ndarray]] = []
    for col in df_eval.columns:
        series = df_eval[col].astype(str)
        for val in series.unique():
            mask = (series == val).to_numpy()
            sup = int(mask.sum())
            if min_support <= sup < n:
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
                sup = int(pair_mask.sum())
                if min_support <= sup < n:
                    candidates.append((f"{atoms[i][0]} AND {atoms[j][0]}", pair_mask))

    if not candidates:
        return _attach_meta(pd.DataFrame(columns=cols))

    raw_rows = []
    pvals = []
    for desc, mask in candidates:
        support = int(mask.sum())
        a = int((mask & s).sum())
        b = support - a
        c = n_screened - a
        d = (n - support) - c
        _, pval = fisher_exact([[a, b], [c, d]], alternative="two-sided")
        sel_rate = a / support
        wracc = (support / n) * (sel_rate - base_rate)
        lift = sel_rate / base_rate
        pvals.append(float(pval))
        raw_rows.append(
            (
                mask,
                {
                    "subgroup": desc,
                    "support": support,
                    "pool_share": support / n,
                    "screened_share": a / n_screened,
                    "selection_rate": sel_rate,
                    "lift": lift,
                    "wracc": wracc,
                    "p_value": float(pval),
                    "q_value": float(pval),
                    "direction": "over_represented" if wracc >= 0 else "under_represented",
                },
            )
        )

    qvals = _benjamini_hochberg(np.asarray(pvals, dtype=float)) if fdr_control else np.asarray(pvals, dtype=float)
    sig_items = []
    for (mask, row), qv in zip(raw_rows, qvals):
        row["q_value"] = float(qv)
        if qv <= alpha:
            sig_items.append((abs(row["wracc"]), mask, row))

    if not sig_items:
        return _attach_meta(pd.DataFrame(columns=cols))

    sig_items.sort(key=lambda item: item[0], reverse=True)

    def _filter_diverse(items: list, limit: int) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        masks: List[np.ndarray] = []
        for _, mask, row in items:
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

    over_items = [item for item in sig_items if item[2]["wracc"] >= 0]
    under_items = [item for item in sig_items if item[2]["wracc"] < 0]
    half_over = (top_k + 1) // 2
    half_under = top_k - half_over
    over_rows = _filter_diverse(over_items, half_over)
    under_rows = _filter_diverse(under_items, half_under)
    if len(over_rows) < half_over:
        under_rows = _filter_diverse(under_items, top_k - len(over_rows))
    elif len(under_rows) < half_under:
        over_rows = _filter_diverse(over_items, top_k - len(under_rows))

    combined = over_rows + under_rows
    combined.sort(key=lambda r: abs(float(r["wracc"])), reverse=True)
    return _attach_meta(pd.DataFrame(combined, columns=cols))


def audit_external_shortlist(
    selected_mask: Sequence[bool] | np.ndarray,
    y: Sequence[int] | np.ndarray,
    subgroups: Union[np.ndarray, Sequence[object], pd.Series],
    facets_df: pd.DataFrame,
    *,
    subgroup_names: Optional[Sequence[str]] = None,
    min_support: int = 5,
    alpha: float = 0.05,
    top_k: int = 10,
) -> Dict[str, object]:
    """Audit any external shortlist (e.g., papers cited by Claude, Gemini Deep Research, Elicit, or Undermind)
    against a locked reference pool—conditioning the bias audit strictly on relevant studies (`y == 1`).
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
        y=y_arr,
        include_pairs=True,
        min_support=min_support,
        alpha=alpha,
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
