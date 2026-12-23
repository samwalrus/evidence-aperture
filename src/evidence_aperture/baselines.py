"""Active-learning baselines and Evidence Aperture soft-bias subgroup acquisition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize


@dataclass(frozen=True)
class LensConfig:
    """Explicit soft-bias search lens configuration (theta)."""

    name: str = "balanced_coverage"
    mode: Literal["coverage", "calibrated"] = "coverage"
    gamma: float = 0.35
    subgroup_weights: Optional[Dict[str, float]] = None
    target_dist: Optional[Dict[str, float]] = None
    lambda_cal: float = 1.5
    exploration_floor: float = 0.05
    smoothing_eta: float = 0.01


@dataclass
class ScreeningResult:
    """Output of a simulated or live screening run."""

    order: np.ndarray  # (K,) indices in exact screening order
    step_probs: np.ndarray  # (K,) exact conditional draw probability q_t(d_t) at step t
    labels: np.ndarray  # (K,) binary labels revealed during screening
    strategy_name: str
    n_total: int
    has_valid_ipw: bool = False  # True iff q_t(d) > 0 across full unscreened pool at every step

    def completed_order(self, seed: int = 0) -> np.ndarray:
        """Pad a budgeted run (K < N) with remaining unscreened records in random order for full-curve utilities."""
        if self.order.size == self.n_total:
            return self.order
        seen = np.zeros(self.n_total, dtype=bool)
        seen[self.order] = True
        rem = np.flatnonzero(~seen)
        rng = np.random.default_rng(seed)
        rng.shuffle(rem)
        return np.concatenate([self.order, rem])


def _fit_relevance_probs(
    X: Union[np.ndarray, sparse.spmatrix],
    labeled_idx: np.ndarray,
    labeled_y: np.ndarray,
    unlabeled_idx: np.ndarray,
    prior_prevalence: float = 0.05,
) -> np.ndarray:
    """Estimate prior-calibrated P(y=1 | x) for unlabeled items.

    Uses class-balanced logistic regression to remain stable under extreme class imbalance, then
    applies Bayes log-odds prior correction back toward `prior_prevalence` so expected-utility
    acquisition (p_hat * Delta U) does not over-weight low-probability negatives.
    """
    if unlabeled_idx.size == 0:
        return np.empty(0, dtype=float)

    has_pos = np.any(labeled_y == 1)
    has_neg = np.any(labeled_y == 0)

    if has_pos and has_neg:
        clf = LogisticRegression(
            class_weight="balanced",
            max_iter=200,
        )
        clf.fit(X[labeled_idx], labeled_y)
        logits = clf.decision_function(X[unlabeled_idx])
        # Shift balanced log-odds (effective prior 0.5) to sparse review prior
        pi = float(np.clip(prior_prevalence, 1e-3, 0.5))
        cal_logits = logits + np.log(pi / (1.0 - pi))
        return 1.0 / (1.0 + np.exp(-np.clip(cal_logits, -30.0, 30.0)))

    if has_pos:
        pos_idx = labeled_idx[labeled_y == 1]
        X_pos = normalize(X[pos_idx])
        centroid = np.asarray(X_pos.mean(axis=0)).ravel()
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm
        X_u = normalize(X[unlabeled_idx])
        sims = np.asarray(X_u @ centroid).ravel()
        return 1.0 / (1.0 + np.exp(-5.0 * (sims - 0.2)))

    return np.full(unlabeled_idx.size, prior_prevalence, dtype=float)


def _init_screening_state(
    n_total: int,
    y: np.ndarray,
    seed_pos: Optional[Sequence[int]],
    seed_neg: Optional[Sequence[int]],
    rng: np.random.Generator,
) -> Tuple[List[int], List[float], np.ndarray]:
    """Initialize screening order with seed positive/negative items."""
    order: List[int] = []
    probs: List[float] = []
    seen = np.zeros(n_total, dtype=bool)

    if seed_pos is None:
        pos_candidates = np.flatnonzero(y == 1)
        if pos_candidates.size == 0:
            raise ValueError("y contains no positive instances")
        chosen_pos = [int(rng.choice(pos_candidates))]
    else:
        chosen_pos = [int(i) for i in seed_pos]

    if seed_neg is None:
        neg_candidates = np.flatnonzero(y == 0)
        chosen_neg = [int(rng.choice(neg_candidates))] if neg_candidates.size > 0 else []
    else:
        chosen_neg = [int(i) for i in seed_neg]

    for idx in chosen_pos + chosen_neg:
        if not seen[idx]:
            rem = int((~seen).sum())
            seen[idx] = True
            order.append(idx)
            # Treat initial prior seeds as fixed-design draws with uniform reference prob
            probs.append(1.0 / rem)

    return order, probs, seen


def run_random(
    y: Sequence[int] | np.ndarray,
    *,
    budget: Optional[int] = None,
    seed: int = 42,
) -> ScreeningResult:
    """Uniform random screening without replacement."""
    y_arr = np.asarray(y, dtype=int)
    n = y_arr.size
    k = n if budget is None else min(n, int(budget))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)[:k]
    probs = 1.0 / np.arange(n, n - k, -1, dtype=float)
    return ScreeningResult(
        order=perm,
        step_probs=probs,
        labels=y_arr[perm],
        strategy_name="random",
        n_total=n,
        has_valid_ipw=True,
    )


def run_greedy_max(
    X: Union[np.ndarray, sparse.spmatrix],
    y: Sequence[int] | np.ndarray,
    *,
    budget: Optional[int] = None,
    seed_pos: Optional[Sequence[int]] = None,
    seed_neg: Optional[Sequence[int]] = None,
    batch_size: int = 10,
    seed: int = 42,
) -> ScreeningResult:
    """Pure exploitation active learning (ASReview `max` baseline)."""
    return run_max_random(
        X,
        y,
        budget=budget,
        seed_pos=seed_pos,
        seed_neg=seed_neg,
        exploration_floor=0.0,
        batch_size=batch_size,
        seed=seed,
        strategy_name="greedy_max",
    )


def run_max_random(
    X: Union[np.ndarray, sparse.spmatrix],
    y: Sequence[int] | np.ndarray,
    *,
    budget: Optional[int] = None,
    seed_pos: Optional[Sequence[int]] = None,
    seed_neg: Optional[Sequence[int]] = None,
    exploration_floor: float = 0.05,
    batch_size: int = 10,
    seed: int = 42,
    strategy_name: str = "max_random",
) -> ScreeningResult:
    """Mixed exploitation + uniform exploration active learning (ASReview `max_random`)."""
    y_arr = np.asarray(y, dtype=int)
    n = y_arr.size
    k = n if budget is None else min(n, int(budget))
    rng = np.random.default_rng(seed)
    order, probs, seen = _init_screening_state(n, y_arr, seed_pos, seed_neg, rng)

    while len(order) < k:
        unlabeled = np.flatnonzero(~seen)
        labeled = np.array(order, dtype=int)
        p_rel = _fit_relevance_probs(X, labeled, y_arr[labeled], unlabeled)
        # Rank unlabeled descending by predicted relevance
        rank_local = np.argsort(-p_rel, kind="mergesort")
        ordered_unlabeled = unlabeled[rank_local].tolist()

        steps = min(batch_size, k - len(order))
        for _ in range(steps):
            rem_count = len(ordered_unlabeled)
            if rem_count == 0:
                break
            if exploration_floor > 0.0 and rng.random() < exploration_floor:
                pick_pos = int(rng.integers(0, rem_count))
            else:
                pick_pos = 0
            chosen = ordered_unlabeled.pop(pick_pos)
            # Exact probability under (1 - eps) * I[pick == top] + eps / rem_count
            if pick_pos == 0:
                q_t = (1.0 - exploration_floor) + exploration_floor / rem_count
            else:
                q_t = exploration_floor / rem_count
            seen[chosen] = True
            order.append(chosen)
            probs.append(float(q_t))

    order_arr = np.array(order, dtype=int)
    return ScreeningResult(
        order=order_arr,
        step_probs=np.array(probs, dtype=float),
        labels=y_arr[order_arr],
        strategy_name=strategy_name,
        n_total=n,
        has_valid_ipw=exploration_floor > 0.0,
    )


def run_cluster_round_robin(
    X: Union[np.ndarray, sparse.spmatrix],
    y: Sequence[int] | np.ndarray,
    *,
    n_clusters: int = 8,
    budget: Optional[int] = None,
    seed_pos: Optional[Sequence[int]] = None,
    seed_neg: Optional[Sequence[int]] = None,
    batch_size: int = 10,
    seed: int = 42,
) -> ScreeningResult:
    """Cluster-stratified round-robin screening (selects highest-relevance item across clusters)."""
    y_arr = np.asarray(y, dtype=int)
    n = y_arr.size
    k = n if budget is None else min(n, int(budget))
    rng = np.random.default_rng(seed)
    order, probs, seen = _init_screening_state(n, y_arr, seed_pos, seed_neg, rng)

    eff_clusters = min(n_clusters, max(2, n // 20))
    km = MiniBatchKMeans(n_clusters=eff_clusters, random_state=seed, n_init=3)
    cluster_ids = km.fit_predict(normalize(X))
    next_cluster = 0

    while len(order) < k:
        unlabeled = np.flatnonzero(~seen)
        labeled = np.array(order, dtype=int)
        p_rel = _fit_relevance_probs(X, labeled, y_arr[labeled], unlabeled)
        score_map = np.full(n, -np.inf)
        score_map[unlabeled] = p_rel

        steps = min(batch_size, k - len(order))
        for _ in range(steps):
            chosen = -1
            for offset in range(eff_clusters):
                cid = (next_cluster + offset) % eff_clusters
                cand = np.flatnonzero((~seen) & (cluster_ids == cid))
                if cand.size > 0:
                    chosen = int(cand[int(np.argmax(score_map[cand]))])
                    next_cluster = (cid + 1) % eff_clusters
                    break
            if chosen == -1:
                break
            seen[chosen] = True
            order.append(chosen)
            probs.append(1.0)

    order_arr = np.array(order, dtype=int)
    return ScreeningResult(
        order=order_arr,
        step_probs=np.array(probs, dtype=float),
        labels=y_arr[order_arr],
        strategy_name="cluster_rr",
        n_total=n,
    )


def _cosine_sims_to_row(X_norm: Union[np.ndarray, sparse.spmatrix], row_idx: int) -> np.ndarray:
    """Compute 1D cosine similarity vector from every row of L2-normalized X_norm to row_idx."""
    if sparse.issparse(X_norm):
        return (X_norm @ X_norm[row_idx].T).toarray().ravel()
    return np.asarray(X_norm @ X_norm[row_idx], dtype=float).ravel()


def run_embedding_mmr(
    X: Union[np.ndarray, sparse.spmatrix],
    y: Sequence[int] | np.ndarray,
    *,
    mmr_lambda: float = 0.65,
    budget: Optional[int] = None,
    seed_pos: Optional[Sequence[int]] = None,
    seed_neg: Optional[Sequence[int]] = None,
    batch_size: int = 10,
    seed: int = 42,
) -> ScreeningResult:
    """Embedding-based Maximal Marginal Relevance (Carbonell & Goldstein, 1998) over predicted relevance."""
    y_arr = np.asarray(y, dtype=int)
    n = y_arr.size
    k = n if budget is None else min(n, int(budget))
    rng = np.random.default_rng(seed)
    order, probs, seen = _init_screening_state(n, y_arr, seed_pos, seed_neg, rng)

    X_norm = normalize(X)
    # Track max cosine similarity of every item to already-screened relevant items (falls back to all screened)
    max_sim = np.zeros(n, dtype=float)
    pos_so_far = [idx for idx in order if y_arr[idx] == 1]
    ref_init = pos_so_far if pos_so_far else order
    for idx in ref_init:
        sims = _cosine_sims_to_row(X_norm, idx)
        max_sim = np.maximum(max_sim, sims)

    while len(order) < k:
        unlabeled = np.flatnonzero(~seen)
        labeled = np.array(order, dtype=int)
        # Keep MMR relevance scores on balanced [0, 1] scale to match cosine similarity scale
        p_rel = _fit_relevance_probs(X, labeled, y_arr[labeled], unlabeled, prior_prevalence=0.5)
        rel_full = np.full(n, -np.inf)
        rel_full[unlabeled] = p_rel

        steps = min(batch_size, k - len(order))
        for _ in range(steps):
            rem = np.flatnonzero(~seen)
            if rem.size == 0:
                break
            mmr_scores = mmr_lambda * rel_full[rem] - (1.0 - mmr_lambda) * max_sim[rem]
            chosen = int(rem[int(np.argmax(mmr_scores))])
            seen[chosen] = True
            order.append(chosen)
            probs.append(1.0)
            # Update max similarity against newly discovered relevant items (or any item if early)
            if y_arr[chosen] == 1 or len(order) <= 5:
                sims = _cosine_sims_to_row(X_norm, chosen)
                max_sim = np.maximum(max_sim, sims)

    order_arr = np.array(order, dtype=int)
    return ScreeningResult(
        order=order_arr,
        step_probs=np.array(probs, dtype=float),
        labels=y_arr[order_arr],
        strategy_name=f"embedding_mmr({mmr_lambda:.2f})",
        n_total=n,
    )


def run_hard_filter_priority(
    X: Union[np.ndarray, sparse.spmatrix],
    y: Sequence[int] | np.ndarray,
    hard_exclude_mask: Sequence[bool] | np.ndarray,
    *,
    budget: Optional[int] = None,
    seed_pos: Optional[Sequence[int]] = None,
    seed_neg: Optional[Sequence[int]] = None,
    batch_size: int = 10,
    seed: int = 42,
    strategy_name: str = "hard_filter_max",
) -> ScreeningResult:
    """Formal rapid-review shortcut baseline: hard-exclude records (e.g. non-English, date/design cutoff)
    before running greedy priority screening on the remaining pool.

    Excluded records are only visited after the entire unexcluded pool is exhausted, mirroring
    Cochrane rapid-review hard cutoffs and Hard Language Bias (0% surprise override within budget).
    """
    y_arr = np.asarray(y, dtype=int)
    excl = np.asarray(hard_exclude_mask, dtype=bool)
    n = y_arr.size
    if excl.shape != (n,):
        raise ValueError("hard_exclude_mask must match length of y")
    k = n if budget is None else min(n, int(budget))
    rng = np.random.default_rng(seed)

    # Keep seeds inside the unexcluded pool if not explicitly supplied
    if seed_pos is None:
        allowed_pos = np.flatnonzero((y_arr == 1) & (~excl))
        fallback_pos = np.flatnonzero(y_arr == 1)
        pool_pos = allowed_pos if allowed_pos.size > 0 else fallback_pos
        seed_pos = [int(rng.choice(pool_pos))]
    if seed_neg is None:
        allowed_neg = np.flatnonzero((y_arr == 0) & (~excl))
        fallback_neg = np.flatnonzero(y_arr == 0)
        pool_neg = allowed_neg if allowed_neg.size > 0 else fallback_neg
        seed_neg = [int(rng.choice(pool_neg))] if pool_neg.size > 0 else []

    order, probs, seen = _init_screening_state(n, y_arr, seed_pos, seed_neg, rng)

    while len(order) < k:
        # First exhaust all unexcluded records; only fall back to excluded records if budget exceeds allowed pool
        unlabeled_allowed = np.flatnonzero((~seen) & (~excl))
        unlabeled = unlabeled_allowed if unlabeled_allowed.size > 0 else np.flatnonzero(~seen)
        labeled = np.array(order, dtype=int)
        p_rel = _fit_relevance_probs(X, labeled, y_arr[labeled], unlabeled)
        ranked = unlabeled[np.argsort(-p_rel, kind="mergesort")]

        steps = min(batch_size, k - len(order), ranked.size)
        for idx in ranked[:steps]:
            seen[int(idx)] = True
            order.append(int(idx))
            probs.append(1.0)

    order_arr = np.array(order, dtype=int)
    return ScreeningResult(
        order=order_arr,
        step_probs=np.array(probs, dtype=float),
        labels=y_arr[order_arr],
        strategy_name=strategy_name,
        n_total=n,
        has_valid_ipw=False,
    )


def run_popularity_semantic_agent(
    X: Union[np.ndarray, sparse.spmatrix],
    y: Sequence[int] | np.ndarray,
    salience_scores: Sequence[float] | np.ndarray,
    *,
    salience_weight: float = 0.45,
    budget: Optional[int] = None,
    seed_pos: Optional[Sequence[int]] = None,
    seed_neg: Optional[Sequence[int]] = None,
    batch_size: int = 10,
    seed: int = 42,
    strategy_name: str = "llm_popularity_proxy",
) -> ScreeningResult:
    """Offline proxy for informal AI search / Deep Research agents that blend semantic relevance with
    visibility/salience (citations, open-access, abstract verbosity, mainstream reporting).

    Models the empirical tendency of open web/citation-graph LLM agents to surface high-visibility,
    well-reported mainstream literature while silently under-sampling sparse or low-citation studies.
    """
    y_arr = np.asarray(y, dtype=int)
    sal = np.asarray(salience_scores, dtype=float)
    n = y_arr.size
    if sal.shape != (n,):
        raise ValueError("salience_scores must match length of y")
    # Normalize salience into [0, 1]
    s_min, s_max = float(np.min(sal)), float(np.max(sal))
    sal_norm = (sal - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)

    k = n if budget is None else min(n, int(budget))
    rng = np.random.default_rng(seed)
    order, probs, seen = _init_screening_state(n, y_arr, seed_pos, seed_neg, rng)

    while len(order) < k:
        unlabeled = np.flatnonzero(~seen)
        labeled = np.array(order, dtype=int)
        p_rel = _fit_relevance_probs(X, labeled, y_arr[labeled], unlabeled, prior_prevalence=0.5)
        combined = (1.0 - salience_weight) * p_rel + salience_weight * sal_norm[unlabeled]
        ranked = unlabeled[np.argsort(-combined, kind="mergesort")]

        steps = min(batch_size, k - len(order), ranked.size)
        for idx in ranked[:steps]:
            seen[int(idx)] = True
            order.append(int(idx))
            probs.append(1.0)

    order_arr = np.array(order, dtype=int)
    return ScreeningResult(
        order=order_arr,
        step_probs=np.array(probs, dtype=float),
        labels=y_arr[order_arr],
        strategy_name=strategy_name,
        n_total=n,
        has_valid_ipw=False,
    )


def run_aperture_search(
    X: Union[np.ndarray, sparse.spmatrix],
    y: Sequence[int] | np.ndarray,
    propositions: np.ndarray,
    *,
    proposition_names: Optional[Sequence[str]] = None,
    lens: Optional[LensConfig] = None,
    budget: Optional[int] = None,
    seed_pos: Optional[Sequence[int]] = None,
    seed_neg: Optional[Sequence[int]] = None,
    batch_size: int = 10,
    seed: int = 42,
) -> ScreeningResult:
    """Evidence Aperture: anytime expected-gain acquisition under an explicit soft-bias lens.

    At each step, scores every unscreened candidate d by:
        a_t(d) = p_hat(y_d = 1 | H_t) * Delta U_theta(d | S_t)
    and samples from the exact mixture:
        q_t(d) = (1 - eps) * I[d == argmax a_t] + eps / |U_t|
    preserving strictly positive, exact inclusion probabilities for LURE / IPW reweighting.
    """
    y_arr = np.asarray(y, dtype=int)
    n = y_arr.size
    k = n if budget is None else min(n, int(budget))
    cfg = lens if lens is not None else LensConfig()
    rng = np.random.default_rng(seed)

    M = np.asarray(propositions, dtype=float)
    if M.ndim != 2 or M.shape[0] != n:
        raise ValueError("propositions must be a 2D array of shape (N, m)")
    m = M.shape[1]
    names = list(proposition_names) if proposition_names is not None else [f"g_{j}" for j in range(m)]

    # Resolve soft-bias lens weights over observed propositions/subgroups
    if cfg.subgroup_weights is not None:
        w = np.array([float(cfg.subgroup_weights.get(name, 1.0)) for name in names], dtype=float)
    else:
        w = np.ones(m, dtype=float)
    w = w / np.maximum(w.sum(), 1e-12)

    q_target_fixed: Optional[np.ndarray] = None
    if cfg.target_dist is not None:
        q_target_fixed = np.array([float(cfg.target_dist.get(name, 0.0)) for name in names], dtype=float)
        if q_target_fixed.sum() <= 0.0:
            raise ValueError("lens.target_dist must have positive total weight")
        q_target_fixed = q_target_fixed / q_target_fixed.sum()

    order, probs, seen = _init_screening_state(n, y_arr, seed_pos, seed_neg, rng)
    # Track discovered relevant mass c_g across observed subgroups
    cum_rel = np.zeros(m, dtype=float)
    for idx in order:
        if y_arr[idx] == 1:
            cum_rel += M[idx]

    eps = float(cfg.exploration_floor)
    gamma = float(cfg.gamma)

    while len(order) < k:
        unlabeled = np.flatnonzero(~seen)
        labeled = np.array(order, dtype=int)
        p_rel = _fit_relevance_probs(X, labeled, y_arr[labeled], unlabeled)
        p_full = np.zeros(n, dtype=float)
        p_full[unlabeled] = p_rel

        # Online expected total relevant mass per subgroup (no ground-truth leakage!)
        expected_rem = p_rel @ M[unlabeled]
        r_hat = np.maximum(cum_rel + expected_rem, 1e-3)

        steps = min(batch_size, k - len(order))
        for _ in range(steps):
            rem = np.flatnonzero(~seen)
            rem_count = rem.size
            if rem_count == 0:
                break

            M_u = M[rem]
            p_u = p_full[rem]

            if cfg.mode == "coverage":
                # Smooth concave marginal gain (c0=1.0 prevents infinite slope at c_g=0 from chasing noise):
                # sum_g (w_g / (R_hat_g + 1)^gamma) * [(c_g + 1 + M_{dg})^gamma - (c_g + 1)^gamma]
                c0 = 1.0
                scale = w / np.power(r_hat + c0, gamma)
                delta_u = (
                    np.power(cum_rel[None, :] + c0 + M_u, gamma)
                    - np.power(cum_rel[None, :] + c0, gamma)
                ) @ scale
                scores = p_u * np.maximum(delta_u, 1e-12)
            elif cfg.mode == "calibrated":
                q_star = q_target_fixed if q_target_fixed is not None else (r_hat / r_hat.sum())
                eta = cfg.smoothing_eta
                pos = q_star > 0.0
                curr_sum = cum_rel.sum()
                if curr_sum <= 1e-12:
                    # Before any positive mass, reward alignment with target distribution
                    delta_u = M_u @ q_star
                else:
                    q_curr = cum_rel / curr_sum
                    q_curr_tilde = (1.0 - eta) * q_curr + eta * q_star
                    kl_curr = float(np.sum(q_star[pos] * np.log(q_star[pos] / q_curr_tilde[pos])))

                    new_mass = cum_rel[None, :] + M_u
                    new_sum = np.maximum(new_mass.sum(axis=1, keepdims=True), 1e-12)
                    q_new = new_mass / new_sum
                    q_new_tilde = (1.0 - eta) * q_new + eta * q_star[None, :]
                    kl_new = np.sum(
                        q_star[None, pos] * np.log(q_star[None, pos] / q_new_tilde[:, pos]),
                        axis=1,
                    )
                    # Reward relevance * exp(-lambda * post-inclusion KL) improvement
                    delta_u = np.exp(-cfg.lambda_cal * kl_new) * (1.0 + np.maximum(0.0, kl_curr - kl_new))
                scores = p_u * np.maximum(delta_u, 1e-12)
            else:
                raise ValueError(f"Unknown lens mode: {cfg.mode}")

            best_pos = int(np.argmax(scores))
            if eps > 0.0 and rng.random() < eps:
                pick_pos = int(rng.integers(0, rem_count))
            else:
                pick_pos = best_pos

            chosen = int(rem[pick_pos])
            if pick_pos == best_pos:
                q_t = (1.0 - eps) + eps / rem_count
            else:
                q_t = eps / rem_count

            seen[chosen] = True
            order.append(chosen)
            probs.append(float(q_t))
            if y_arr[chosen] == 1:
                cum_rel += M[chosen]

    order_arr = np.array(order, dtype=int)
    return ScreeningResult(
        order=order_arr,
        step_probs=np.array(probs, dtype=float),
        labels=y_arr[order_arr],
        strategy_name=f"aperture:{cfg.name}",
        n_total=n,
        has_valid_ipw=eps > 0.0,
    )


def run_strategy(
    name: str,
    X: Union[np.ndarray, sparse.spmatrix],
    y: Sequence[int] | np.ndarray,
    *,
    propositions: Optional[np.ndarray] = None,
    proposition_names: Optional[Sequence[str]] = None,
    lens: Optional[LensConfig] = None,
    budget: Optional[int] = None,
    seed_pos: Optional[Sequence[int]] = None,
    seed_neg: Optional[Sequence[int]] = None,
    batch_size: int = 10,
    seed: int = 42,
) -> ScreeningResult:
    """Dispatch helper for benchmark loops."""
    if name == "random":
        return run_random(y, budget=budget, seed=seed)
    if name == "greedy_max":
        return run_greedy_max(
            X, y, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed
        )
    if name == "max_random":
        return run_max_random(
            X, y, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed
        )
    if name == "cluster_rr":
        return run_cluster_round_robin(
            X, y, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed
        )
    if name == "embedding_mmr":
        return run_embedding_mmr(
            X, y, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed
        )
    if name == "aperture":
        if propositions is None:
            raise ValueError("propositions matrix is required for strategy='aperture'")
        return run_aperture_search(
            X,
            y,
            propositions,
            proposition_names=proposition_names,
            lens=lens,
            budget=budget,
            seed_pos=seed_pos,
            seed_neg=seed_neg,
            batch_size=batch_size,
            seed=seed,
        )
    raise ValueError(f"Unknown strategy: {name}")
