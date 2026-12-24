"""Active-learning, IR diversification (MMR, xQuAD), practice comparators, and Evidence Aperture search."""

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
    """Explicit target-parameterized lens for bounded, anytime interleaved evidence selection.

    Target distribution q* (normalized independently within each declared facet group, then
    averaged across facet groups so a 5-level facet never outweighs a 2-level facet):
    - target="tempered" (default, target_alpha=0.5): q*_g proportional to p_g^alpha.
    - target="equal" (alpha=0): equal-count breadth within each facet.
    - target="proportional" (alpha=1): mirrors estimated underlying relevant distribution.
    - target={facet: weight}: explicit practitioner-declared weights.

    Bounded interleaving controls (close to xQuAD with concave power + yield novelty):
    - gamma in (0, 1]: concavity of U_{q*, gamma} (1.0 = pure relevance; smaller = stronger rotation).
    - diversity_weight in [0, 1]: bounded bonus blend p * [(1 - w) + w * bonus], where bonus in [0, 1]
      is normalized by the maximum possible unthrottled marginal gain (never by the median, so sparse
      declared facets cannot trigger division-by-zero blowup). Default w = 0.50 (at most 2x boost).
    - use_yield_throttle: enable Empirical-Bayes Beta-Bernoulli turn throttling on cumulative hits/attempts
      so dead or exhausted facets receive fewer turns without an unreachable decay ceiling.
    - yield_prior / yield_floor: prior pseudo-count and minimum throttle multiplier.
    - within_subgroup_explore in [0, 1): optional soft relevance-weighted sampling inside highest-need facet.
    - exploration_floor in [0, 1): optional global uniform exploration (default 0.0).
    """

    name: str = "tempered_diverse"
    target: Union[Literal["tempered", "equal", "proportional"], Dict[str, float]] = "tempered"
    target_alpha: float = 0.50
    gamma: float = 0.45
    diversity_weight: float = 0.50
    use_yield_throttle: bool = True
    yield_prior: float = 5.0
    yield_decay: float = 1.0
    yield_floor: float = 0.10
    smoothing_c0: float = 1.0
    within_subgroup_explore: float = 0.0
    exploration_floor: float = 0.0


@dataclass
class ScreeningResult:
    """Output of a simulated or live screening run."""

    order: np.ndarray  # (K,) indices in exact screening order
    labels: np.ndarray  # (K,) binary labels revealed during screening
    strategy_name: str
    n_total: int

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
    """Estimate prior-calibrated P(y=1 | x) for unlabeled items."""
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
) -> Tuple[List[int], np.ndarray]:
    """Initialize screening order with fixed seed positive/negative records."""
    order: List[int] = []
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
            seen[idx] = True
            order.append(idx)

    return order, seen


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
    return ScreeningResult(
        order=perm,
        labels=y_arr[perm],
        strategy_name="random",
        n_total=n,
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
    order, seen = _init_screening_state(n, y_arr, seed_pos, seed_neg, rng)

    while len(order) < k:
        unlabeled = np.flatnonzero(~seen)
        labeled = np.array(order, dtype=int)
        p_rel = _fit_relevance_probs(X, labeled, y_arr[labeled], unlabeled)
        ordered_unlabeled = unlabeled[np.argsort(-p_rel, kind="mergesort")].tolist()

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
            seen[chosen] = True
            order.append(chosen)

    order_arr = np.array(order, dtype=int)
    return ScreeningResult(
        order=order_arr,
        labels=y_arr[order_arr],
        strategy_name=strategy_name,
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
    """Formal rapid-review shortcut baseline: hard-exclude records before priority screening."""
    y_arr = np.asarray(y, dtype=int)
    excl = np.asarray(hard_exclude_mask, dtype=bool)
    n = y_arr.size
    if excl.shape != (n,):
        raise ValueError("hard_exclude_mask must match length of y")
    k = n if budget is None else min(n, int(budget))
    rng = np.random.default_rng(seed)

    if seed_pos is None:
        allowed_pos = np.flatnonzero((y_arr == 1) & (~excl))
        pool_pos = allowed_pos if allowed_pos.size > 0 else np.flatnonzero(y_arr == 1)
        seed_pos = [int(rng.choice(pool_pos))]
    if seed_neg is None:
        allowed_neg = np.flatnonzero((y_arr == 0) & (~excl))
        pool_neg = allowed_neg if allowed_neg.size > 0 else np.flatnonzero(y_arr == 0)
        seed_neg = [int(rng.choice(pool_neg))] if pool_neg.size > 0 else []

    order, seen = _init_screening_state(n, y_arr, seed_pos, seed_neg, rng)

    while len(order) < k:
        unlabeled_allowed = np.flatnonzero((~seen) & (~excl))
        unlabeled = unlabeled_allowed if unlabeled_allowed.size > 0 else np.flatnonzero(~seen)
        labeled = np.array(order, dtype=int)
        p_rel = _fit_relevance_probs(X, labeled, y_arr[labeled], unlabeled)
        ranked = unlabeled[np.argsort(-p_rel, kind="mergesort")]

        steps = min(batch_size, k - len(order), ranked.size)
        for idx in ranked[:steps]:
            seen[int(idx)] = True
            order.append(int(idx))

    order_arr = np.array(order, dtype=int)
    return ScreeningResult(
        order=order_arr,
        labels=y_arr[order_arr],
        strategy_name=strategy_name,
        n_total=n,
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
    """Offline proxy for AI search / Deep Research agents blending semantic relevance with salience."""
    y_arr = np.asarray(y, dtype=int)
    sal = np.asarray(salience_scores, dtype=float)
    n = y_arr.size
    if sal.shape != (n,):
        raise ValueError("salience_scores must match length of y")
    s_min, s_max = float(np.min(sal)), float(np.max(sal))
    sal_norm = (sal - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)

    k = n if budget is None else min(n, int(budget))
    rng = np.random.default_rng(seed)
    order, seen = _init_screening_state(n, y_arr, seed_pos, seed_neg, rng)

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

    order_arr = np.array(order, dtype=int)
    return ScreeningResult(
        order=order_arr,
        labels=y_arr[order_arr],
        strategy_name=strategy_name,
        n_total=n,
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
    """Cluster-stratified round-robin screening (cf. Dasgupta & Hsu, 2008)."""
    y_arr = np.asarray(y, dtype=int)
    n = y_arr.size
    k = n if budget is None else min(n, int(budget))
    rng = np.random.default_rng(seed)
    order, seen = _init_screening_state(n, y_arr, seed_pos, seed_neg, rng)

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

    order_arr = np.array(order, dtype=int)
    return ScreeningResult(
        order=order_arr,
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
    """Embedding-based Maximal Marginal Relevance (Carbonell & Goldstein, 1998)."""
    y_arr = np.asarray(y, dtype=int)
    n = y_arr.size
    k = n if budget is None else min(n, int(budget))
    rng = np.random.default_rng(seed)
    order, seen = _init_screening_state(n, y_arr, seed_pos, seed_neg, rng)

    X_norm = normalize(X)
    max_sim = np.zeros(n, dtype=float)
    pos_so_far = [idx for idx in order if y_arr[idx] == 1]
    ref_init = pos_so_far if pos_so_far else order
    for idx in ref_init:
        max_sim = np.maximum(max_sim, _cosine_sims_to_row(X_norm, idx))

    while len(order) < k:
        unlabeled = np.flatnonzero(~seen)
        labeled = np.array(order, dtype=int)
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
            if y_arr[chosen] == 1 or len(order) <= 5:
                max_sim = np.maximum(max_sim, _cosine_sims_to_row(X_norm, chosen))

    order_arr = np.array(order, dtype=int)
    return ScreeningResult(
        order=order_arr,
        labels=y_arr[order_arr],
        strategy_name=f"embedding_mmr({mmr_lambda:.2f})",
        n_total=n,
    )


def run_xquad(
    X: Union[np.ndarray, sparse.spmatrix],
    y: Sequence[int] | np.ndarray,
    propositions: np.ndarray,
    *,
    xquad_lambda: float = 0.5,
    budget: Optional[int] = None,
    seed_pos: Optional[Sequence[int]] = None,
    seed_neg: Optional[Sequence[int]] = None,
    batch_size: int = 10,
    seed: int = 42,
    strategy_name: str = "xquad",
) -> ScreeningResult:
    """Explicit facet diversification baseline (Santos, Macdonald, & Ounis, WWW 2010; Agrawal et al., 2009).

    Scores each candidate by:
        (1 - lam) * P(rel | d) + lam * sum_g P(g) * P(rel | d) * M_{dg} * prod_{s in S_rel} (1 - P(rel|s)*M_{sg})
    """
    y_arr = np.asarray(y, dtype=int)
    n = y_arr.size
    k = n if budget is None else min(n, int(budget))
    M = np.asarray(propositions, dtype=float)
    # Normalize each row so M_{dg} lies in [0, 1] and facet prior P(g) reflects pool prevalence
    col_sums = M.sum(axis=0)
    p_g = col_sums / np.maximum(col_sums.sum(), 1e-12)

    rng = np.random.default_rng(seed)
    order, seen = _init_screening_state(n, y_arr, seed_pos, seed_neg, rng)

    # Track probability that facet g is NOT yet covered by discovered relevant records
    # Use soft decay (1 - 0.5 * M_{sg}) per relevant hit so multi-document coverage degrades smoothly
    uncovered = np.ones(M.shape[1], dtype=float)
    for idx in order:
        if y_arr[idx] == 1:
            uncovered *= np.clip(1.0 - 0.5 * M[idx], 0.05, 1.0)

    while len(order) < k:
        unlabeled = np.flatnonzero(~seen)
        labeled = np.array(order, dtype=int)
        p_rel = _fit_relevance_probs(X, labeled, y_arr[labeled], unlabeled)
        p_full = np.zeros(n, dtype=float)
        p_full[unlabeled] = p_rel

        steps = min(batch_size, k - len(order))
        for _ in range(steps):
            rem = np.flatnonzero(~seen)
            if rem.size == 0:
                break
            p_u = p_full[rem]
            div_term = p_u * (M[rem] @ (p_g * uncovered))
            scores = (1.0 - xquad_lambda) * p_u + xquad_lambda * div_term
            chosen = int(rem[int(np.argmax(scores))])
            seen[chosen] = True
            order.append(chosen)
            if y_arr[chosen] == 1:
                uncovered *= np.clip(1.0 - 0.5 * M[chosen], 0.05, 1.0)

    order_arr = np.array(order, dtype=int)
    return ScreeningResult(
        order=order_arr,
        labels=y_arr[order_arr],
        strategy_name=strategy_name,
        n_total=n,
    )


def run_per_facet_greedy(
    X: Union[np.ndarray, sparse.spmatrix],
    y: Sequence[int] | np.ndarray,
    facet_labels: Sequence[object] | np.ndarray,
    *,
    budget: Optional[int] = None,
    batch_size: int = 10,
    seed: int = 42,
    strategy_name: str = "per_facet_greedy",
) -> ScreeningResult:
    """Multi-query / per-stratum greedy baseline: run independent greedy active learners per named stratum
    (seeded with 1 positive from each stratum) and interleave round-robin.

    Serves as the strong practical baseline when subtopics/strata are known and separable upfront.
    """
    y_arr = np.asarray(y, dtype=int)
    f_arr = np.asarray(facet_labels, dtype=object)
    n = y_arr.size
    k = n if budget is None else min(n, int(budget))
    rng = np.random.default_rng(seed)

    strata = [val for val in dict.fromkeys(f_arr.tolist()) if np.any((f_arr == val) & (y_arr == 1))]
    if not strata:
        return run_greedy_max(X, y_arr, budget=k, batch_size=batch_size, seed=seed)

    queues: List[List[int]] = []
    for s_idx, s_val in enumerate(strata):
        idx_s = np.flatnonzero(f_arr == s_val)
        y_s = y_arr[idx_s]
        pos_local = np.flatnonzero(y_s == 1)
        neg_local = np.flatnonzero(y_s == 0)
        sp = [int(rng.choice(pos_local))]
        sn = [int(rng.choice(neg_local))] if neg_local.size > 0 else []
        sub_budget = min(idx_s.size, max(len(sp) + len(sn), int(np.ceil(k / len(strata))) + batch_size))
        res_s = run_greedy_max(
            X[idx_s], y_s, budget=sub_budget, seed_pos=sp, seed_neg=sn, batch_size=batch_size, seed=seed + s_idx
        )
        queues.append(idx_s[res_s.order].tolist())

    order: List[int] = []
    seen = np.zeros(n, dtype=bool)
    pos_ptr = [0] * len(queues)
    while len(order) < k:
        progressed = False
        for q_i, q in enumerate(queues):
            while pos_ptr[q_i] < len(q) and seen[q[pos_ptr[q_i]]]:
                pos_ptr[q_i] += 1
            if pos_ptr[q_i] < len(q):
                chosen = q[pos_ptr[q_i]]
                pos_ptr[q_i] += 1
                seen[chosen] = True
                order.append(chosen)
                progressed = True
                if len(order) >= k:
                    break
        if not progressed:
            rem = np.flatnonzero(~seen)
            for idx in rem[: k - len(order)]:
                seen[int(idx)] = True
                order.append(int(idx))
            break

    order_arr = np.array(order, dtype=int)
    return ScreeningResult(
        order=order_arr,
        labels=y_arr[order_arr],
        strategy_name=strategy_name,
        n_total=n,
    )


def _infer_facet_groups(
    proposition_names: Sequence[str],
    facet_groups: Optional[Sequence[str]] = None,
) -> List[np.ndarray]:
    """Partition proposition columns into facet groups so each facet has equal total weight.

    If `facet_groups` is not supplied, groups columns sharing a `<facet>=<level>` prefix;
    if no column contains `=`, treats all columns as a single facet group.
    """
    m = len(proposition_names)
    if facet_groups is not None:
        if len(facet_groups) != m:
            raise ValueError("facet_groups length must match proposition column count")
        keys = [str(g) for g in facet_groups]
    elif any("=" in nm for nm in proposition_names):
        keys = [nm.split("=", 1)[0] if "=" in nm else nm for nm in proposition_names]
    else:
        return [np.arange(m, dtype=int)]

    grouped: Dict[str, List[int]] = {}
    for j, key in enumerate(keys):
        grouped.setdefault(key, []).append(j)
    return [np.array(idxs, dtype=int) for idxs in grouped.values()]


def run_aperture_search(
    X: Union[np.ndarray, sparse.spmatrix],
    y: Sequence[int] | np.ndarray,
    propositions: np.ndarray,
    *,
    proposition_names: Optional[Sequence[str]] = None,
    facet_groups: Optional[Sequence[str]] = None,
    lens: Optional[LensConfig] = None,
    budget: Optional[int] = None,
    seed_pos: Optional[Sequence[int]] = None,
    seed_neg: Optional[Sequence[int]] = None,
    batch_size: int = 10,
    seed: int = 42,
) -> ScreeningResult:
    """Evidence Aperture: bounded, anytime adaptive-yield interleaved selection under U_{q*, gamma}.

    Structurally close to xQuAD with a concave power + Empirical-Bayes yield novelty term:
        score(d) = P_hat(y_d = 1 | H_t) * [(1 - w) + w * bonus(d)]
    where `bonus(d) = delta_u(d) / gain_cap` lies strictly in [0, 1] (`gain_cap` is the maximum
    unthrottled marginal gain any record in the pool can achieve, preventing division-by-zero blowup
    when declared facets are sparse and preserving genuine decay when facets saturate or throttle).

    Facet normalization: target weights `q*` are normalized independently within each declared facet
    group (inferred from `<facet>=<level>` prefixes or passed via `facet_groups`) and averaged equally
    across facets so a 5-level facet never outweighs a 2-level facet.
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
    groups = _infer_facet_groups(names, facet_groups=facet_groups)
    n_facet_groups = len(groups)

    alpha_t = float(cfg.target_alpha)
    fixed_dict_weights: Optional[np.ndarray] = None
    if cfg.target == "equal":
        alpha_t = 0.0
    elif cfg.target == "proportional":
        alpha_t = 1.0
    elif cfg.target == "tempered":
        if not (0.0 <= alpha_t <= 1.0):
            raise ValueError(f"lens.target_alpha must be in [0, 1], got {alpha_t}")
    elif isinstance(cfg.target, dict):
        fixed_dict_weights = np.array([float(cfg.target.get(name, 0.0)) for name in names], dtype=float)
        if fixed_dict_weights.sum() <= 0.0:
            raise ValueError("lens.target dict must have positive total weight")
    else:
        raise ValueError(f"Unknown lens target: {cfg.target!r}")

    order, seen = _init_screening_state(n, y_arr, seed_pos, seed_neg, rng)
    cum_pos = np.zeros(m, dtype=float)
    ew_pos = np.zeros(m, dtype=float)
    ew_att = np.zeros(m, dtype=float)
    for idx in order:
        m_c = M[idx]
        ew_att += m_c
        if y_arr[idx] == 1:
            cum_pos += m_c
            ew_pos += m_c

    col_totals = M.sum(axis=0)
    gamma = float(cfg.gamma)
    c0 = float(cfg.smoothing_c0)
    div_w = float(np.clip(cfg.diversity_weight, 0.0, 1.0))
    use_throttle = bool(cfg.use_yield_throttle)
    y_prior = float(max(cfg.yield_prior, 1e-6))
    y_decay = float(np.clip(cfg.yield_decay, 0.0, 1.0))
    y_floor = float(np.clip(cfg.yield_floor, 0.0, 1.0))
    within_eps = float(np.clip(cfg.within_subgroup_explore, 0.0, 1.0))
    eps = float(np.clip(cfg.exploration_floor, 0.0, 1.0))

    # Precompute unthrottled base marginal gain matrix at cum_pos=0 for exact [0, 1] bounding
    base_marg_all = np.power(c0 + M, gamma) - np.power(c0, gamma)

    while len(order) < k:
        unlabeled = np.flatnonzero(~seen)
        labeled = np.array(order, dtype=int)
        p_rel = _fit_relevance_probs(X, labeled, y_arr[labeled], unlabeled)
        p_full = np.zeros(n, dtype=float)
        p_full[unlabeled] = p_rel

        # Compute per-facet normalized weights: (1 / L) * (q_g^(f))^{1 - gamma}
        weights = np.zeros(m, dtype=float)
        if fixed_dict_weights is not None:
            q_all = fixed_dict_weights / fixed_dict_weights.sum()
            weights = np.power(np.maximum(q_all, 1e-12), 1.0 - gamma)
        else:
            est_rel_mass = cum_pos + (p_rel @ M[unlabeled])
            for g_idx in groups:
                g_pool = col_totals[g_idx]
                g_pool_share = g_pool / max(float(g_pool.sum()), 1e-12)
                if alpha_t == 0.0:
                    q_g = np.full(g_idx.size, 1.0 / g_idx.size, dtype=float)
                else:
                    g_est = est_rel_mass[g_idx]
                    g_share = (g_est + 2.0 * g_pool_share) / (float(g_est.sum()) + 2.0)
                    q_raw = np.power(np.maximum(g_share, 1e-12), alpha_t)
                    q_g = q_raw / q_raw.sum()
                weights[g_idx] = (1.0 / n_facet_groups) * np.power(np.maximum(q_g, 1e-12), 1.0 - gamma)

        # Exact upper bound on unthrottled marginal gain of any record in the pool (never 0 unless M==0)
        gain_cap = float(np.max(base_marg_all @ weights))

        steps = min(batch_size, k - len(order))
        for _ in range(steps):
            rem = np.flatnonzero(~seen)
            rem_count = rem.size
            if rem_count == 0:
                break

            M_u = M[rem]
            p_u = p_full[rem]

            if use_throttle:
                global_mu = (1.0 + float(y_arr[order].sum())) / (20.0 + float(len(order)))
                theta_g = (y_prior * global_mu + ew_pos) / (y_prior + ew_att)
                yield_mult = np.clip(theta_g / max(global_mu, 1e-6), y_floor, 1.0)
            else:
                yield_mult = np.ones(m, dtype=float)

            marg = np.power(cum_pos[None, :] + c0 + M_u, gamma) - np.power(cum_pos[None, :] + c0, gamma)
            delta_u = marg @ (weights * yield_mult)
            bonus = (delta_u / gain_cap) if gain_cap > 1e-12 else np.zeros_like(delta_u)

            if eps > 0.0 and rng.random() < eps:
                pick_pos = int(rng.integers(0, rem_count))
            elif within_eps > 0.0 and rng.random() < within_eps:
                has_mem = M_u.sum(axis=0) > 0.0
                facet_need = np.where(
                    has_mem,
                    weights * yield_mult * (np.power(cum_pos + c0 + 1.0, gamma) - np.power(cum_pos + c0, gamma)),
                    -1.0,
                )
                top_g = int(np.argmax(facet_need))
                cand_in_g = np.flatnonzero(M_u[:, top_g] > 0.0)
                if cand_in_g.size > 0:
                    w_prob = np.maximum(p_u[cand_in_g], 1e-4)
                    w_prob = w_prob / w_prob.sum()
                    pick_pos = int(rng.choice(cand_in_g, p=w_prob))
                else:
                    scores = p_u * ((1.0 - div_w) + div_w * bonus)
                    pick_pos = int(np.argmax(scores))
            else:
                scores = p_u * ((1.0 - div_w) + div_w * bonus)
                pick_pos = int(np.argmax(scores))

            chosen = int(rem[pick_pos])
            seen[chosen] = True
            order.append(chosen)

            m_c = M[chosen]
            touched = m_c > 0.0
            ew_att[touched] = y_decay * ew_att[touched] + m_c[touched]
            ew_pos[touched] = y_decay * ew_pos[touched] + (float(y_arr[chosen]) * m_c[touched])
            if y_arr[chosen] == 1:
                cum_pos += m_c

    order_arr = np.array(order, dtype=int)
    return ScreeningResult(
        order=order_arr,
        labels=y_arr[order_arr],
        strategy_name=f"aperture:{cfg.name}",
        n_total=n,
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
    if name == "xquad":
        if propositions is None:
            raise ValueError("propositions matrix is required for strategy='xquad'")
        return run_xquad(
            X, y, propositions, budget=budget, seed_pos=seed_pos, seed_neg=seed_neg, batch_size=batch_size, seed=seed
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
