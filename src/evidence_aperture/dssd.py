"""Subgroup Discovery (SD), Diverse Subgroup Set Discovery (DSSD), and Anytime Interleaving.

Implements faithful tabular Subgroup Discovery algorithms alongside document-adapted
variants for fixed-budget rapid evidence reviews:

1. `beam_sd`: Standard top-k beam search Subgroup Discovery (no diversity penalty;
   demonstrates classic redundancy / "20 copies of the same Mona Lisa").
2. `cn2_sd`: Sequential weighted-covering Subgroup Discovery (Lavrac et al., 2004),
   iteratively discovering subgroups while downweighting previously covered positive mass.
3. `dssd_van_leeuwen`: Original Cover-Based Diverse Subgroup Set Discovery
   (van Leeuwen & Knobbe, 2012, Data Mining and Knowledge Discovery):
     - Diverse beam selection at every search depth via cover-based weighting:
         Omega(G, Sel) = (1 / |G|) * sum_{t in G} w(t, Sel)
       with multiplicative tuple weights w(t, Sel) = alpha^{c(t, Sel)} (or additive
       1 / (1 + c(t, Sel))), combined with dominance pruning.
     - Cover-based final subgroup set selection (CBSS) over the candidate pool.
4. `dssd_document_aperture`: Document-adapted DSSD for rapid systematic reviews:
     - Operates over Stage-1 predicted relevance scores p_hat in [0, 1] (no ground-truth
       labels observed before screening), optionally restricted to the plausible candidate
       region, weighting cover novelty by predicted-positive mass p_hat_t * alpha^{c(t, Sel)}
       and using tempered size scaling |G|^beta (e.g. beta=0.5, z-score analog) so rare
       clinical subgroups (4-8 trials) are not drowned out by 20-trial dominant strata.
5. Anytime interleavers turning any discovered set of subgroups {S_1, ..., S_k} into a
   budget-transferable reading queue:
     - `round_robin_interleave` (plain turn-taking with overlap credit)
     - `yield_throttled_interleave` (Empirical-Bayes yield throttling as human labels arrive)
     - `aperture_dssd_interleave` (bounded alpha-nDCG novelty + yield throttle + overlap credit)
6. Non-SD comparison baseline: `embedding_cluster_interleave` (k-means/k-medoids clustering
   on TF-IDF or dense embeddings inside the plausible pool + turn-taking).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Condition:
    """Single atomic attribute=value selector."""

    attribute: str
    value: str

    def __str__(self) -> str:
        return f"{self.attribute}={self.value}"


@dataclass
class Subgroup:
    """An interpretable conjunctive subgroup over tabular document attributes."""

    conditions: Tuple[Condition, ...]
    mask: np.ndarray  # boolean array of length N
    quality: float
    support: int
    mean_target: float
    cover_score: float = 0.0
    metadata: Dict[str, float] = field(default_factory=dict)

    @property
    def description(self) -> str:
        if not self.conditions:
            return "ALL"
        return " AND ".join(str(c) for c in self.conditions)

    @property
    def attributes_used(self) -> frozenset[str]:
        return frozenset(c.attribute for c in self.conditions)


def extract_atomic_selectors(
    df: pd.DataFrame,
    *,
    min_support: int = 3,
    max_support_frac: float = 0.85,
    ignore_values: Sequence[str] = ("unknown", "none", "n/a", "", "0", "false", "False"),
) -> List[Tuple[Condition, np.ndarray]]:
    """Build atomic (attribute=value, bool_mask) selectors from a tabular DataFrame.

    Supports both categorical string columns and binary 0/1 indicator columns (where only
    the positive indicator `1` / `True` becomes a selector to avoid trivial negative rules).
    """
    n = len(df)
    if n == 0:
        return []
    ignore_set = {str(v).strip().lower() for v in ignore_values}
    max_sup = max(min_support, int(np.floor(max_support_frac * n)))
    selectors: List[Tuple[Condition, np.ndarray]] = []

    for col in df.columns:
        series = df[col]
        # Binary numeric/bool column -> only select positive indicator
        if pd.api.types.is_bool_dtype(series) or (
            pd.api.types.is_numeric_dtype(series) and set(series.dropna().unique()).issubset({0, 1, 0.0, 1.0})
        ):
            mask = (series.fillna(0).to_numpy(dtype=float) > 0.5)
            sup = int(mask.sum())
            if min_support <= sup <= max_sup:
                selectors.append((Condition(str(col), "1"), mask))
            continue

        # Categorical / string column -> one selector per informative level
        vals = series.fillna("unknown").astype(str).str.strip().to_numpy()
        unique_vals, counts = np.unique(vals, return_counts=True)
        for v, cnt in zip(unique_vals, counts):
            if str(v).lower() in ignore_set:
                continue
            if min_support <= int(cnt) <= max_sup:
                selectors.append((Condition(str(col), str(v)), vals == v))

    return selectors


def subgroup_quality(
    mask: np.ndarray,
    target: np.ndarray,
    *,
    sample_weights: Optional[np.ndarray] = None,
    metric: str = "wracc",
    size_exponent: float = 1.0,
) -> Tuple[float, int, float]:
    """Compute subgroup quality for binary or continuous numeric target.

    Metrics:
      - `wracc`: Weighted Relative Accuracy = (W(G) / W_all) * (mean_w(G) - mean_w(all))
      - `zscore`: Square-root size scaling = sqrt(W(G) / W_all) * (mean_w(G) - mean_w(all))
      - `tempered`: General (W(G) / W_all)^size_exponent * (mean_w(G) - mean_w(all))
      - `mean_pos`: High-mean target inside plausible sets = (W(G) / W_all)^size_exponent * mean_w(G)
    """
    sup = int(mask.sum())
    if sup == 0:
        return -1e9, 0, 0.0

    y = np.asarray(target, dtype=float)
    if sample_weights is None:
        w = np.ones_like(y, dtype=float)
    else:
        w = np.asarray(sample_weights, dtype=float)

    w_all = float(w.sum())
    w_g = float(w[mask].sum())
    if w_all <= 1e-12 or w_g <= 1e-12:
        return -1e9, sup, float(y[mask].mean())

    mean_all = float(np.dot(w, y) / w_all)
    mean_g = float(np.dot(w[mask], y[mask]) / w_g)
    frac = w_g / w_all

    if metric == "wracc":
        q = frac * (mean_g - mean_all)
    elif metric == "zscore":
        q = float(np.sqrt(frac)) * (mean_g - mean_all)
    elif metric == "tempered":
        q = float(frac ** size_exponent) * (mean_g - mean_all)
    elif metric == "mean_pos":
        q = float(frac ** size_exponent) * mean_g
    elif metric == "balanced_pos":
        # Peaks naturally at frac = beta / (1 + beta) (~25-33% of plausible set), automatically
        # preferring cohesive clinical subgroups over global catch-all inclusion predicates.
        q = float(frac ** size_exponent) * float(max(0.0, 1.0 - frac)) * mean_g
    else:
        raise ValueError(f"Unknown quality metric '{metric}'")

    return float(q), sup, float(y[mask].mean())


def _cover_bonus(
    mask: np.ndarray,
    cover_counts: np.ndarray,
    *,
    scheme: str = "multiplicative",
    alpha: float = 0.5,
    relevance_weights: Optional[np.ndarray] = None,
) -> float:
    """Compute cover-based novelty factor Omega(G, Sel) in (0, 1] (van Leeuwen & Knobbe, 2012).

    - `multiplicative`: w(t, Sel) = alpha^{c(t, Sel)}
    - `additive`:       w(t, Sel) = 1 / (1 + c(t, Sel))
    When `relevance_weights` is provided (document-adapted DSSD), averages w(t, Sel) weighted
    by predicted relevance p_hat_t so novelty focuses on uncovered plausible papers.
    """
    if not mask.any():
        return 0.0
    c = cover_counts[mask]
    if scheme == "multiplicative":
        w_cov = np.power(float(alpha), c)
    elif scheme == "additive":
        w_cov = 1.0 / (1.0 + c)
    else:
        raise ValueError(f"Unknown cover scheme '{scheme}'")

    if relevance_weights is not None:
        rw = np.maximum(1e-6, relevance_weights[mask])
        return float(np.dot(rw, w_cov) / rw.sum())
    return float(w_cov.mean())


def _jaccard(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = int(np.logical_and(m1, m2).sum())
    union = int(np.logical_or(m1, m2).sum())
    return float(inter / union) if union > 0 else 0.0


def _select_cover_diverse(
    candidates: List[Subgroup],
    k: int,
    n_instances: int,
    *,
    cover_scheme: str = "multiplicative",
    alpha: float = 0.5,
    max_jaccard: float = 0.85,
    relevance_weights: Optional[np.ndarray] = None,
    distinct_attributes_bonus: float = 0.0,
) -> List[Subgroup]:
    """Cover-Based Subgroup Selection (CBSS; van Leeuwen & Knobbe, 2012).

    Greedily selects up to `k` subgroups maximizing:
      score(G | Sel) = max(quality(G), 0) * Omega(G, Sel) * attr_bonus
    while skipping near-duplicate extensions (Jaccard >= max_jaccard).
    """
    if not candidates or k <= 0:
        return []

    # Keep only positive-quality candidates if any exist; otherwise fall back to top raw quality
    pos_cands = [g for g in candidates if g.quality > 0.0]
    pool = list(pos_cands) if pos_cands else sorted(candidates, key=lambda g: -g.quality)[: max(k * 4, 20)]

    selected: List[Subgroup] = []
    n_pool = len(pool)
    M = np.vstack([g.mask for g in pool]).astype(np.float64)  # (C, N)
    sup = M.sum(axis=1)  # (C,)
    if relevance_weights is not None:
        rw = np.maximum(1e-6, np.asarray(relevance_weights, dtype=np.float64))
        W = M * rw[None, :]
        denoms = W.sum(axis=1)
    else:
        W = M
        denoms = sup
    safe_denoms = np.where(denoms > 0.0, denoms, 1.0)
    base_q = np.array([g.quality if g.quality > 0.0 else (g.quality - 1e-6) for g in pool], dtype=np.float64)
    attr_sets = [g.attributes_used for g in pool]

    cover_counts = np.zeros(n_instances, dtype=np.float64)
    blocked = np.zeros(n_pool, dtype=bool)
    used_attr_sets: set = set()

    for _ in range(min(k, n_pool)):
        if blocked.all():
            break
        if cover_scheme == "multiplicative":
            w_cov = np.power(float(alpha), cover_counts)
        elif cover_scheme == "additive":
            w_cov = 1.0 / (1.0 + cover_counts)
        else:
            raise ValueError(f"Unknown cover scheme '{cover_scheme}'")

        omegas = np.where(denoms > 0.0, (W @ w_cov) / safe_denoms, 0.0)
        scores = np.where(base_q > 0.0, base_q * omegas, base_q / np.maximum(omegas, 1e-6))
        if distinct_attributes_bonus > 0.0 and used_attr_sets:
            bonus_mult = 1.0 + float(distinct_attributes_bonus)
            for idx in range(n_pool):
                if not blocked[idx] and attr_sets[idx] not in used_attr_sets:
                    scores[idx] *= bonus_mult
        scores[blocked] = -1e18

        best_idx = int(np.argmax(scores))
        if scores[best_idx] <= -1e17:
            break
        chosen = pool[best_idx]
        best_score = float(scores[best_idx])
        best_omega = float(omegas[best_idx])
        chosen_copy = Subgroup(
            conditions=chosen.conditions,
            mask=chosen.mask,
            quality=chosen.quality,
            support=chosen.support,
            mean_target=chosen.mean_target,
            cover_score=best_score,
            metadata={"omega": round(best_omega, 4)},
        )
        selected.append(chosen_copy)
        blocked[best_idx] = True
        used_attr_sets.add(chosen.attributes_used)
        cover_counts[chosen.mask] += 1.0

        # Block remaining candidates whose Jaccard with newly selected subgroup >= max_jaccard
        inter = M @ M[best_idx]
        union = sup + sup[best_idx] - inter
        jacc = np.where(union > 0.0, inter / np.where(union > 0.0, union, 1.0), 0.0)
        blocked |= jacc >= float(max_jaccard)

    return selected


def _deduplicate_by_mask(cands: List[Subgroup]) -> List[Subgroup]:
    """Keep the highest-quality (and shortest) description for identical coverage masks."""
    by_key: Dict[bytes, Subgroup] = {}
    for g in cands:
        key = np.packbits(g.mask).tobytes()
        prev = by_key.get(key)
        if prev is None or (g.quality > prev.quality + 1e-12) or (
            abs(g.quality - prev.quality) <= 1e-12 and len(g.conditions) < len(prev.conditions)
        ):
            by_key[key] = g
    return list(by_key.values())


def beam_sd(
    df: pd.DataFrame,
    target: np.ndarray,
    *,
    k: int = 6,
    beam_width: int = 20,
    max_depth: int = 2,
    min_support: int = 3,
    max_support_frac: float = 0.85,
    metric: str = "wracc",
    size_exponent: float = 1.0,
    sample_weights: Optional[np.ndarray] = None,
) -> List[Subgroup]:
    """Standard top-k Beam Search Subgroup Discovery (no diversity selection)."""
    selectors = extract_atomic_selectors(df, min_support=min_support, max_support_frac=max_support_frac)
    if not selectors:
        return []

    n = len(df)
    all_cands: List[Subgroup] = []
    # Depth 1
    beam: List[Subgroup] = []
    for cond, mask in selectors:
        q, sup, mt = subgroup_quality(
            mask, target, sample_weights=sample_weights, metric=metric, size_exponent=size_exponent
        )
        sg = Subgroup((cond,), mask, q, sup, mt)
        beam.append(sg)
        all_cands.append(sg)

    beam = sorted(_deduplicate_by_mask(beam), key=lambda g: -g.quality)[:beam_width]

    for _depth in range(2, max_depth + 1):
        next_level: List[Subgroup] = []
        seen_conds = set()
        for parent in beam:
            used_attrs = parent.attributes_used
            for cond, sel_mask in selectors:
                if cond.attribute in used_attrs:
                    continue
                new_conds = tuple(sorted(parent.conditions + (cond,), key=lambda c: (c.attribute, c.value)))
                if new_conds in seen_conds:
                    continue
                seen_conds.add(new_conds)
                new_mask = np.logical_and(parent.mask, sel_mask)
                if int(new_mask.sum()) < min_support:
                    continue
                q, sup, mt = subgroup_quality(
                    new_mask, target, sample_weights=sample_weights, metric=metric, size_exponent=size_exponent
                )
                # Dominance pruning: only keep specialization if it improves quality over parent
                if q <= parent.quality + 1e-9:
                    continue
                sg = Subgroup(new_conds, new_mask, q, sup, mt)
                next_level.append(sg)
                all_cands.append(sg)
        if not next_level:
            break
        beam = sorted(_deduplicate_by_mask(next_level), key=lambda g: -g.quality)[:beam_width]

    dedup = sorted(_deduplicate_by_mask(all_cands), key=lambda g: -g.quality)
    return dedup[:k]


def cn2_sd(
    df: pd.DataFrame,
    target: np.ndarray,
    *,
    k: int = 6,
    beam_width: int = 15,
    max_depth: int = 2,
    min_support: int = 3,
    max_support_frac: float = 0.85,
    metric: str = "wracc",
    size_exponent: float = 1.0,
    weight_scheme: str = "additive",
    gamma: float = 0.5,
    max_jaccard: float = 0.85,
) -> List[Subgroup]:
    """CN2-SD sequential weighted covering Subgroup Discovery (Lavrac et al., 2004).

    Repeatedly finds the highest-quality subgroup under current instance weights and
    downweights covered positive-mass instances (y_i > mean(y)) after each selection.
    """
    y = np.asarray(target, dtype=float)
    n = len(df)
    if n == 0 or k <= 0:
        return []
    pos_thresh = float(y.mean())
    cover_counts = np.zeros(n, dtype=float)
    selected: List[Subgroup] = []

    for _ in range(k):
        if weight_scheme == "additive":
            weights = 1.0 / (1.0 + cover_counts)
        elif weight_scheme == "multiplicative":
            weights = np.power(float(gamma), cover_counts)
        else:
            raise ValueError(f"Unknown CN2-SD weight scheme '{weight_scheme}'")

        cands = beam_sd(
            df,
            y,
            k=max(beam_width, 10),
            beam_width=beam_width,
            max_depth=max_depth,
            min_support=min_support,
            max_support_frac=max_support_frac,
            metric=metric,
            size_exponent=size_exponent,
            sample_weights=weights,
        )
        chosen = None
        for g in cands:
            if any(_jaccard(g.mask, s.mask) >= max_jaccard for s in selected):
                continue
            chosen = g
            break
        if chosen is None:
            break
        selected.append(chosen)
        # Reweight covered instances above background prevalence (classic CN2-SD positive covering)
        covered_pos = np.logical_and(chosen.mask, y > pos_thresh)
        if not covered_pos.any():
            covered_pos = chosen.mask
        cover_counts[covered_pos] += 1.0

    return selected


def dssd_van_leeuwen(
    df: pd.DataFrame,
    target: np.ndarray,
    *,
    k: int = 6,
    beam_width: int = 20,
    max_depth: int = 2,
    min_support: int = 3,
    max_support_frac: float = 0.85,
    metric: str = "wracc",
    size_exponent: float = 1.0,
    cover_scheme: str = "multiplicative",
    alpha: float = 0.5,
    max_jaccard: float = 0.80,
    relevance_weighted_cover: bool = False,
    distinct_attributes_bonus: float = 0.0,
) -> List[Subgroup]:
    """Original Cover-Based Diverse Subgroup Set Discovery (van Leeuwen & Knobbe, 2012).

    Uses cover-based selection BOTH inside every beam-search depth (diverse beam) AND for
    selecting the final non-redundant set of `k` subgroups (CBSS).
    """
    selectors = extract_atomic_selectors(df, min_support=min_support, max_support_frac=max_support_frac)
    if not selectors:
        return []

    y = np.asarray(target, dtype=float)
    n = len(df)
    rel_w = np.maximum(0.0, y) if relevance_weighted_cover else None

    # Depth 1 candidates
    depth1: List[Subgroup] = []
    for cond, mask in selectors:
        q, sup, mt = subgroup_quality(mask, y, metric=metric, size_exponent=size_exponent)
        depth1.append(Subgroup((cond,), mask, q, sup, mt))

    all_cands: List[Subgroup] = list(depth1)
    # Diverse cover-based beam selection at Depth 1
    beam = _select_cover_diverse(
        _deduplicate_by_mask(depth1),
        k=beam_width,
        n_instances=n,
        cover_scheme=cover_scheme,
        alpha=alpha,
        max_jaccard=0.92,
        relevance_weights=rel_w,
    )

    for _depth in range(2, max_depth + 1):
        next_level: List[Subgroup] = []
        seen_conds = set()
        for parent in beam:
            used_attrs = parent.attributes_used
            for cond, sel_mask in selectors:
                if cond.attribute in used_attrs:
                    continue
                new_conds = tuple(sorted(parent.conditions + (cond,), key=lambda c: (c.attribute, c.value)))
                if new_conds in seen_conds:
                    continue
                seen_conds.add(new_conds)
                new_mask = np.logical_and(parent.mask, sel_mask)
                if int(new_mask.sum()) < min_support:
                    continue
                q, sup, mt = subgroup_quality(new_mask, y, metric=metric, size_exponent=size_exponent)
                # Dominance pruning: refinement must strictly improve quality over parent
                if q <= parent.quality + 1e-9:
                    continue
                next_level.append(Subgroup(new_conds, new_mask, q, sup, mt))

        if not next_level:
            break
        all_cands.extend(next_level)
        beam = _select_cover_diverse(
            _deduplicate_by_mask(next_level),
            k=beam_width,
            n_instances=n,
            cover_scheme=cover_scheme,
            alpha=alpha,
            max_jaccard=0.92,
            relevance_weights=rel_w,
        )

    # Final Cover-Based Subgroup Set Selection (CBSS) over all discovered depths
    dedup_all = _deduplicate_by_mask(all_cands)
    return _select_cover_diverse(
        dedup_all,
        k=k,
        n_instances=n,
        cover_scheme=cover_scheme,
        alpha=alpha,
        max_jaccard=max_jaccard,
        relevance_weights=rel_w,
        distinct_attributes_bonus=distinct_attributes_bonus,
    )


def dssd_document_aperture(
    df: pd.DataFrame,
    stage1_scores: np.ndarray,
    *,
    k: int = 6,
    plausible_top_m: Optional[int] = None,
    plausible_min_score: Optional[float] = None,
    beam_width: int = 24,
    max_depth: int = 2,
    min_support: int = 3,
    max_support_frac: float = 0.55,
    size_exponent: float = 0.4,
    alpha: float = 0.25,
    max_jaccard: float = 0.75,
) -> List[Subgroup]:
    """Document-adapted DSSD for fixed-budget evidence screening.

    Adapts van Leeuwen & Knobbe (2012) DSSD to document screening pools with Stage-1
    predicted relevance scores `stage1_scores` via a two-scale quality function:

        phi_DocDSSD(G; P, D) = max(0, mean_D(G) - mean_D(D))
                               * (|G cap P| / |P|)^beta * (1 - |G cap P| / |P|)

      1. Full-pool relevance enrichment `mean_D(G) - mean_D(D)` eliminates irrelevant
         background tags that happen to touch a few plausible records.
      2. Plausible-set balanced support `frac^beta * (1 - frac)` with `max_support_frac`
         eliminates global inclusion criteria (e.g. "adult" or the main drug name) that
         lump all plausible papers together instead of isolating distinct clinical strata.
      3. Relevance-weighted multiplicative cover selection (van Leeuwen & Knobbe, 2012)
         over `P` forces each new subgroup to uncover distinct plausible papers.
    """
    scores = np.asarray(stage1_scores, dtype=float)
    n = len(df)
    if n == 0 or k <= 0:
        return []

    s_min, s_max = float(scores.min()), float(scores.max())
    p_hat = (scores - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)
    mean_full = float(p_hat.mean())

    # Identify plausible candidate mask P
    p_mask = np.zeros(n, dtype=bool)
    if plausible_top_m is not None and plausible_top_m < n:
        top_idx = np.argsort(-p_hat)[:plausible_top_m]
        p_mask[top_idx] = True
        if plausible_min_score is not None:
            p_mask |= (scores >= plausible_min_score)
    elif plausible_min_score is not None:
        above = scores >= plausible_min_score
        if int(above.sum()) >= max(min_support * 2, 10):
            p_mask = above
        else:
            p_mask[:] = True
    else:
        p_mask[:] = True

    n_plaus = int(p_mask.sum())
    max_plaus_sup = max(min_support, int(np.floor(max_support_frac * n_plaus)))
    # Extract atomic selectors across full df, keeping only those with valid support inside P
    raw_selectors = extract_atomic_selectors(df, min_support=min_support, max_support_frac=0.95)
    selectors: List[Tuple[Condition, np.ndarray]] = []
    for cond, full_m in raw_selectors:
        psup = int(np.logical_and(full_m, p_mask).sum())
        if min_support <= psup <= max_plaus_sup:
            selectors.append((cond, full_m))
    if not selectors:
        return []

    def _doc_quality(full_m: np.ndarray) -> Tuple[float, int, float, int]:
        sup_full = int(full_m.sum())
        pm = np.logical_and(full_m, p_mask)
        sup_p = int(pm.sum())
        if sup_full == 0 or sup_p < min_support or sup_p > max_plaus_sup:
            return -1e9, sup_full, 0.0, sup_p
        mean_g = float(p_hat[full_m].mean())
        lift = mean_g - mean_full
        if lift <= 0.0:
            return float(lift), sup_full, mean_g, sup_p
        frac_p = sup_p / max(1, n_plaus)
        q = lift * float(frac_p ** size_exponent) * float(max(0.0, 1.0 - frac_p))
        return float(q), sup_full, mean_g, sup_p

    # Relevance weights restricted to plausible set P for cover-based diversity selection
    p_rel_weights = np.where(p_mask, np.maximum(1e-6, p_hat), 0.0)

    depth1: List[Subgroup] = []
    for cond, full_m in selectors:
        q, sup_f, mg, sup_p = _doc_quality(full_m)
        if q > 0.0:
            depth1.append(Subgroup((cond,), full_m, q, sup_f, mg, metadata={"plausible_support": sup_p}))
    if not depth1:
        return []

    all_cands: List[Subgroup] = list(depth1)
    beam = _select_cover_diverse(
        _deduplicate_by_mask(depth1),
        k=beam_width,
        n_instances=n,
        cover_scheme="multiplicative",
        alpha=alpha,
        max_jaccard=0.92,
        relevance_weights=p_rel_weights,
    )

    for _depth in range(2, max_depth + 1):
        next_level: List[Subgroup] = []
        seen_conds = set()
        for parent in beam:
            used_attrs = parent.attributes_used
            for cond, sel_mask in selectors:
                if cond.attribute in used_attrs:
                    continue
                new_conds = tuple(sorted(parent.conditions + (cond,), key=lambda c: (c.attribute, c.value)))
                if new_conds in seen_conds:
                    continue
                seen_conds.add(new_conds)
                new_mask = np.logical_and(parent.mask, sel_mask)
                q, sup_f, mg, sup_p = _doc_quality(new_mask)
                if q <= parent.quality + 1e-9:
                    continue
                next_level.append(Subgroup(new_conds, new_mask, q, sup_f, mg, metadata={"plausible_support": sup_p}))
        if not next_level:
            break
        all_cands.extend(next_level)
        beam = _select_cover_diverse(
            _deduplicate_by_mask(next_level),
            k=beam_width,
            n_instances=n,
            cover_scheme="multiplicative",
            alpha=alpha,
            max_jaccard=0.92,
            relevance_weights=p_rel_weights,
        )

    return _select_cover_diverse(
        _deduplicate_by_mask(all_cands),
        k=k,
        n_instances=n,
        cover_scheme="multiplicative",
        alpha=alpha,
        max_jaccard=max_jaccard,
        relevance_weights=p_rel_weights,
    )


def _pysubgroup_prepare_task(
    df: pd.DataFrame,
    target: np.ndarray,
    *,
    k: int,
    max_depth: int,
    min_support: int,
    max_support_frac: float,
    size_exponent: float,
    ignore_values: Sequence[str] = ("unknown", "none", "n/a", "", "0", "0.0", "false", "False"),
):
    """Build a pysubgroup v2 SubgroupDiscoveryTask over categorical/binary tabular features."""
    import pysubgroup as ps

    ignore_set = {str(v).strip().lower() for v in ignore_values}
    df_clean = pd.DataFrame(index=range(len(df)))
    for col in df.columns:
        ser = df[col]
        if pd.api.types.is_bool_dtype(ser) or (
            pd.api.types.is_numeric_dtype(ser) and set(ser.dropna().unique()).issubset({0, 1, 0.0, 1.0})
        ):
            df_clean[str(col)] = (ser.fillna(0).to_numpy(dtype=float) > 0.5).astype(int)
        else:
            df_clean[str(col)] = ser.fillna("unknown").astype(str).str.strip().to_numpy()

    raw_space = ps.generate_conditions(df_clean, n_bins=None, max_categories=200)
    space = []
    for cond in raw_space:
        val_str = str(getattr(cond, "value", "")).strip().lower()
        if val_str in ignore_set:
            continue
        space.append(cond)

    df_task = df_clean.copy()
    target_col = "__ea_target__"
    df_task[target_col] = np.asarray(target, dtype=float)
    ps_target = ps.NumericTarget()
    ps_target.fit(df_task, target_col)

    n_rows = len(df_task)
    max_sup = max(min_support, int(np.floor(max_support_frac * n_rows)))
    filters = [ps.MinSizeFilter(int(min_support)), ps.MaxSizeFilter(int(max_sup))]
    qf = ps.StandardQFNumeric(a=float(size_exponent))
    task = ps.SubgroupDiscoveryTask(
        data=df_task,
        target=ps_target,
        search_space=space,
        qf=qf,
        result_set_size=int(k),
        depth=int(max_depth),
        filters=filters,
    )
    return task, df_task


def _pysubgroup_rules_to_subgroups(
    ps_result,
    df_full_task: pd.DataFrame,
    y_full: np.ndarray,
    *,
    min_support: int = 1,
) -> List[Subgroup]:
    """Convert pysubgroup v2 `(quality, Rule)` results into Evidence Aperture `Subgroup` objects."""
    import pysubgroup as ps

    if not ps_result:
        return []
    covers = ps.subgroup_covers(ps_result, df_full_task)
    subgroups: List[Subgroup] = []
    for idx, (q, rule) in enumerate(ps_result):
        mask = np.asarray(covers[idx], dtype=bool)
        sup = int(mask.sum())
        if sup < min_support:
            continue
        conds = tuple(
            Condition(str(getattr(c, "attribute", str(c))), str(getattr(c, "value", "")))
            for c in getattr(rule, "conditions", ())
        )
        subgroups.append(
            Subgroup(
                conditions=conds,
                mask=mask,
                quality=float(q),
                support=sup,
                mean_target=float(y_full[mask].mean()) if sup > 0 else 0.0,
            )
        )
    return subgroups


def pysubgroup_beam_sd(
    df: pd.DataFrame,
    target: np.ndarray,
    *,
    k: int = 6,
    beam_width: int = 20,
    max_depth: int = 2,
    min_support: int = 3,
    max_support_frac: float = 0.85,
    size_exponent: float = 1.0,
) -> List[Subgroup]:
    """Official `pysubgroup` v2 BeamSearch baseline (Florian Lemmerich's pysubgroup package)."""
    import pysubgroup as ps

    y = np.asarray(target, dtype=float)
    if len(df) == 0 or k <= 0:
        return []
    task, df_task = _pysubgroup_prepare_task(
        df,
        y,
        k=k,
        max_depth=max_depth,
        min_support=min_support,
        max_support_frac=max_support_frac,
        size_exponent=size_exponent,
    )
    if not task.search_space:
        return []
    res = ps.BeamSearch(beam_width=int(beam_width)).execute(task)
    return _pysubgroup_rules_to_subgroups(res, df_task, y, min_support=min_support)


def pysubgroup_dssd(
    df: pd.DataFrame,
    target: np.ndarray,
    *,
    k: int = 6,
    selection: str = "cover",
    beam_width: int = 25,
    pool_size: int = 500,
    max_depth: int = 2,
    min_support: int = 3,
    max_support_frac: float = 0.85,
    size_exponent: float = 0.5,
    alpha: float = 0.5,
    plausible_top_m: Optional[int] = None,
) -> List[Subgroup]:
    """Official `pysubgroup` v2 DSSD implementation (van Leeuwen & Knobbe, 2012, Algorithm 1).

    When `plausible_top_m` is None, runs standard out-of-the-box `pysubgroup.DSSD` over the
    entire dataset. When `plausible_top_m` is set, runs `pysubgroup.DSSD` inside the top-M
    Stage-1 plausible slice and projects the discovered rules back onto full-pool masks.
    """
    import pysubgroup as ps

    y = np.asarray(target, dtype=float)
    n = len(df)
    if n == 0 or k <= 0:
        return []

    # Build full cleaned frame once so rules discovered on a plausible slice evaluate cleanly on full pool
    full_task, df_full_task = _pysubgroup_prepare_task(
        df,
        y,
        k=k,
        max_depth=max_depth,
        min_support=min_support,
        max_support_frac=max_support_frac,
        size_exponent=size_exponent,
    )
    if plausible_top_m is not None and plausible_top_m < n:
        top_idx = np.argsort(-y)[: int(plausible_top_m)]
        sub_df = df.iloc[top_idx].reset_index(drop=True)
        sub_y = y[top_idx]
        task, _ = _pysubgroup_prepare_task(
            sub_df,
            sub_y,
            k=k,
            max_depth=max_depth,
            min_support=min_support,
            max_support_frac=max_support_frac,
            size_exponent=size_exponent,
        )
    else:
        task = full_task

    if not task.search_space:
        return []

    alg = ps.DSSD(
        selection=selection,
        beam_width=int(beam_width),
        pool_size=max(int(pool_size), int(k) * 10),
        alpha=float(alpha),
        n_bins=None,
        dominance_pruning=True,
    )
    res = alg.execute(task)
    return _pysubgroup_rules_to_subgroups(res, df_full_task, y, min_support=min_support)


def interleave_subgroups(
    subgroups: Sequence[Subgroup],
    base_scores: np.ndarray,
    *,
    mode: str = "round_robin",
    labels: Optional[np.ndarray] = None,
    seed_indices: Sequence[int] = (),
    budget_limit: Optional[int] = None,
    min_score_ratio: float = 0.0,
    yield_prior: float = 2.0,
    alpha_ndcg: float = 0.5,
    holder_gamma: float = 0.5,
    concavity: str = "alpha_ndcg",
    diversity_weight: float = 0.5,
) -> List[int]:
    """Turn discovered subgroups + Stage-1 relevance scores into an anytime reading order.

    Modes:
      - `round_robin`: Plain turn-taking over discovered subgroups (highest-scoring unread
        paper from each subgroup in turn, with overlap credit so a paper belonging to
        multiple subgroups advances all of them). When subgroups exhaust or drop below
        `min_score_ratio`, falls back cleanly to remaining base_scores order.
      - `yield_throttled`: Round-robin turn-taking where each subgroup's selection priority
        is multiplied by an Empirical-Bayes relevance yield factor computed strictly from
        already-read papers (`labels`), protecting against false-positive subgroups.
      - `aperture_bounded`: Scores every remaining record by
            p_norm(d) * [(1 - w) + w * (marginal_alpha_ndcg_gain(d) / gain_cap)]
        with optional online Empirical-Bayes yield throttling over the discovered subgroups.
    """
    scores = np.asarray(base_scores, dtype=float)
    n = scores.size
    s_min, s_max = float(scores.min()), float(scores.max())
    p_norm = (scores - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)

    limit = n if budget_limit is None else min(n, int(budget_limit))
    seen = np.zeros(n, dtype=bool)
    order: List[int] = []
    for idx in seed_indices:
        if 0 <= idx < n and not seen[idx]:
            seen[idx] = True
            order.append(int(idx))

    if not subgroups:
        rem = [i for i in np.argsort(-scores) if not seen[i]]
        return (order + rem)[:limit]

    k = len(subgroups)
    masks = np.vstack([np.asarray(sg.mask, dtype=bool) for sg in subgroups])  # (k, n)
    # Track reads and (if labels provided) positive hits per subgroup
    reads = np.zeros(k, dtype=float)
    hits = np.zeros(k, dtype=float)
    if order:
        for idx in order:
            in_g = masks[:, idx]
            reads[in_g] += 1.0
            if labels is not None and labels[idx] > 0:
                hits[in_g] += 1.0

    # Pre-sort member indices by Stage-1 score descending for fast round-robin lookup
    sorted_members = [
        [int(i) for i in np.where(masks[g])[0][np.argsort(-scores[masks[g]])]]
        for g in range(k)
    ]
    ptrs = [0] * k
    global_order = [int(i) for i in np.argsort(-scores)]
    global_ptr = 0

    def _pop_best_in_group(g: int) -> Optional[int]:
        lst = sorted_members[g]
        while ptrs[g] < len(lst):
            cand = lst[ptrs[g]]
            ptrs[g] += 1
            if not seen[cand]:
                if min_score_ratio > 0.0 and p_norm[cand] < min_score_ratio:
                    return None
                return cand
        return None

    def _pop_global() -> Optional[int]:
        nonlocal global_ptr
        while global_ptr < n:
            cand = global_order[global_ptr]
            global_ptr += 1
            if not seen[cand]:
                return cand
        return None

    def _yield_mult() -> np.ndarray:
        if labels is None:
            return np.ones(k, dtype=float)
        # Empirical-Bayes shrinkage toward overall observed positive rate (prior pseudo-count)
        tot_r = float(reads.sum())
        tot_h = float(hits.sum())
        base_rate = (tot_h + 1.0) / (tot_r + 4.0)
        g_rate = (hits + yield_prior * base_rate) / (reads + yield_prior)
        return np.clip(g_rate / max(base_rate, 1e-4), 0.15, 1.5)

    if mode in {"round_robin", "yield_throttled"}:
        # Turn counter advances smoothly with overlap credit: always pick the subgroup with
        # minimum effective reads (reads / yield_multiplier) that still has unread members!
        while len(order) < limit:
            ym = _yield_mult() if mode == "yield_throttled" else np.ones(k, dtype=float)
            # Effective quota deficit: fewest reads adjusted by yield multiplier
            best_g = -1
            best_key = (1e18, 1e18)
            for g in range(k):
                # Peek next unread member without consuming
                while ptrs[g] < len(sorted_members[g]) and seen[sorted_members[g][ptrs[g]]]:
                    ptrs[g] += 1
                if ptrs[g] >= len(sorted_members[g]):
                    continue
                top_cand = sorted_members[g][ptrs[g]]
                if min_score_ratio > 0.0 and p_norm[top_cand] < min_score_ratio:
                    continue
                eff_reads = reads[g] / max(ym[g], 1e-4)
                key = (eff_reads, -float(scores[top_cand]))
                if key < best_key:
                    best_key = key
                    best_g = g

            if best_g >= 0:
                pick = _pop_best_in_group(best_g)
            else:
                pick = _pop_global()

            if pick is None:
                break
            seen[pick] = True
            order.append(pick)
            in_g = masks[:, pick]
            reads[in_g] += 1.0
            if labels is not None and labels[pick] > 0:
                hits[in_g] += 1.0
        return order

    if mode == "aperture_bounded":
        w = float(diversity_weight)
        # Equal target q* across discovered non-redundant subgroups (1/k each)
        q_star = np.full(k, 1.0 / k, dtype=float)
        # Precompute plausibility gate so aperture_bounded never drags irrelevant records above plausible ones
        while len(order) < limit:
            rem_idx = np.where(~seen)[0]
            if rem_idx.size == 0:
                break
            if min_score_ratio > 0.0:
                plaus_rem = rem_idx[p_norm[rem_idx] >= min_score_ratio]
                cand_idx = plaus_rem if plaus_rem.size > 0 else rem_idx
            else:
                cand_idx = rem_idx

            ym = _yield_mult()
            counts = hits if labels is not None else reads
            if concavity == "alpha_ndcg":
                # Direct marginal alpha-nDCG gain: q*_g * (1 - alpha)^{c_g} * yield_mult
                marg_g = q_star * np.power(1.0 - float(alpha_ndcg), counts) * ym
            elif concavity == "holder":
                # Direct marginal Holder rU_{q*, gamma} gain: (q*_g)^{1-gamma} * [(c_g+1)^gamma - c_g^gamma] * ym
                g_exp = float(holder_gamma)
                marg_g = (
                    np.power(q_star, 1.0 - g_exp)
                    * (np.power(counts + 1.0, g_exp) - np.power(counts, g_exp))
                    * ym
                )
            else:
                raise ValueError(f"Unknown concavity '{concavity}' (expected 'alpha_ndcg' or 'holder')")

            # Record gain = sum over subgroups containing record d (automatic overlap credit!)
            gains = masks[:, cand_idx].T.astype(float) @ marg_g
            gain_cap = float(marg_g.sum())
            bonus = (gains / gain_cap) if gain_cap > 1e-12 else np.zeros_like(gains)
            comb = p_norm[cand_idx] * ((1.0 - w) + w * np.clip(bonus, 0.0, 1.0))
            pick = int(cand_idx[int(np.argmax(comb))])
            seen[pick] = True
            order.append(pick)
            in_g = masks[:, pick]
            reads[in_g] += 1.0
            if labels is not None and labels[pick] > 0:
                hits[in_g] += 1.0
        return order

    raise ValueError(f"Unknown interleave mode '{mode}'")


def embedding_cluster_subgroups(
    feature_matrix: np.ndarray,
    stage1_scores: np.ndarray,
    *,
    k: int = 6,
    plausible_top_m: int = 120,
    seed: int = 42,
) -> List[Subgroup]:
    """Non-SD unsupervised baseline: spherical k-means clusters inside the Stage-1 plausible set."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import normalize

    scores = np.asarray(stage1_scores, dtype=float)
    n = scores.size
    m = min(n, max(k * 2, plausible_top_m))
    top_idx = np.sort(np.argsort(-scores)[:m])
    X_sub = normalize(np.asarray(feature_matrix[top_idx], dtype=float))
    n_clusters = min(k, len(top_idx))
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    c_labels = km.fit_predict(X_sub)

    subgroups: List[Subgroup] = []
    for cid in range(n_clusters):
        full_mask = np.zeros(n, dtype=bool)
        members = top_idx[c_labels == cid]
        if members.size == 0:
            continue
        full_mask[members] = True
        mt = float(scores[full_mask].mean())
        subgroups.append(
            Subgroup(
                conditions=(Condition("embed_cluster", str(cid)),),
                mask=full_mask,
                quality=mt,
                support=int(full_mask.sum()),
                mean_target=mt,
            )
        )
    subgroups.sort(key=lambda g: -g.mean_target)
    return subgroups


def active_dssd_screen(
    df_attr: pd.DataFrame,
    X_features: np.ndarray,
    stage1_scores: np.ndarray,
    labels: np.ndarray,
    *,
    strategy: str = "dssd_doc_aperture",
    k_subgroups: int = 6,
    refresh_every: int = 10,
    plausible_top_m: int = 120,
    min_support: int = 3,
    budget_limit: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[int], List[Subgroup]]:
    """Equalized online active screening comparing greedy vs Active-SD / Active-DSSD.

    Every strategy shares the EXACT same online relevance estimator p_t(d) — blending
    normalized Stage-1 LLM scores with an L2 logistic regression trained on human labels
    read so far (`X_features`). This isolates strictly what discovering & interleaving
    diverse subgroups adds ON TOP of feedback-denoised relevance ranking!

    Strategies:
      - `active_greedy`: pure greedy ranking by p_t(d) (equalized active comparator).
      - `active_beam_sd`: refreshes `beam_sd` on p_t(d) + yield-throttled interleaving.
      - `active_cn2_sd`: refreshes `cn2_sd` on p_t(d) + yield-throttled interleaving.
      - `active_dssd_van_leeuwen`: refreshes original van Leeuwen DSSD on p_t(d) + interleaving.
      - `active_dssd_doc_aperture`: refreshes two-scale Document-DSSD on p_t(d) + yield-throttled interleaving.
    """
    from sklearn.linear_model import LogisticRegression

    scores = np.asarray(stage1_scores, dtype=float)
    y_true = np.asarray(labels, dtype=int)
    n = scores.size
    limit = n if budget_limit is None else min(n, int(budget_limit))

    rng = np.random.default_rng(seed)
    s_min, s_max = float(scores.min()), float(scores.max())
    p0 = (scores - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)
    p0_j = p0 + rng.uniform(0.0, 1e-6, size=n)

    seen = np.zeros(n, dtype=bool)
    order: List[int] = []
    p_cur = p0_j.copy()
    last_subgroups: List[Subgroup] = []

    def _update_relevance() -> np.ndarray:
        if len(order) < 8:
            return p0_j.copy()
        y_obs = y_true[order]
        if int(y_obs.sum()) < 2 or int((1 - y_obs).sum()) < 2:
            return p0_j.copy()
        clf = LogisticRegression(solver="liblinear", max_iter=200, class_weight="balanced")
        clf.fit(X_features[order], y_obs)
        p_fb = clf.predict_proba(X_features)[:, 1]
        # Smoothly ramp feedback weight eta from 0.25 at t=10 up to 0.55 as evidence accumulates
        eta = min(0.55, 0.20 + 0.35 * (len(order) / 60.0))
        p_blend = (1.0 - eta) * p0 + eta * p_fb
        # Clamp already-known labels to exact 0/1 so DSSD sees true labels on read records!
        p_blend[order] = y_true[order].astype(float)
        return p_blend + rng.uniform(0.0, 1e-6, size=n)

    def _discover(p_vec: np.ndarray) -> List[Subgroup]:
        m_eff = min(n, max(40, plausible_top_m))
        if strategy == "active_beam_sd":
            return beam_sd(df_attr, p_vec, k=k_subgroups, max_depth=2, min_support=min_support, metric="wracc")
        if strategy == "active_cn2_sd":
            return cn2_sd(
                df_attr, p_vec, k=k_subgroups, max_depth=2, min_support=min_support,
                metric="zscore", weight_scheme="multiplicative", gamma=0.3,
            )
        if strategy == "active_dssd_van_leeuwen":
            return dssd_van_leeuwen(
                df_attr, p_vec, k=k_subgroups, max_depth=2, min_support=min_support,
                metric="zscore", alpha=0.3,
            )
        if strategy == "active_pysubgroup_dssd":
            return pysubgroup_dssd(
                df_attr, p_vec, k=k_subgroups, selection="cover", max_depth=2,
                min_support=min_support, size_exponent=0.5, alpha=0.5,
            )
        if strategy in {
            "active_dssd_doc_aperture",
            "active_ea_direct_andcg",
            "active_ea_direct_holder",
        }:
            # Restrict plausible pool to unread+read high-p_vec records
            top_cut = float(np.sort(p_vec)[::-1][min(n - 1, m_eff - 1)])
            n_ab = int(np.sum(p_vec >= max(0.55, top_cut)))
            eff_m = max(30, min(m_eff, n_ab))
            return dssd_document_aperture(
                df_attr, p_vec, k=k_subgroups, plausible_top_m=eff_m,
                max_depth=2, min_support=min_support, max_support_frac=0.55,
                size_exponent=0.4, alpha=0.25,
            )
        return []

    while len(order) < limit:
        p_cur = _update_relevance()
        step_size = min(refresh_every, limit - len(order))
        rem_idx = np.where(~seen)[0]
        if rem_idx.size == 0:
            break

        if strategy == "active_greedy":
            # Equalized per-paper update: refresh logistic regression after EVERY paper once >= 8 read
            # so greedy has the exact same per-paper label cadence as Aperture's subgroup credit updates!
            picks = rem_idx[np.argsort(-p_cur[rem_idx])[:1]]
            for idx in picks:
                seen[int(idx)] = True
                order.append(int(idx))
            continue

        if strategy == "active_greedy_batch10":
            picks = rem_idx[np.argsort(-p_cur[rem_idx])[:step_size]]
            for idx in picks:
                seen[int(idx)] = True
                order.append(int(idx))
            continue

        if strategy == "active_pysubgroup_dssd_direct_ru":
            sgs_ps = pysubgroup_dssd(
                df_attr, p_cur, k=k_subgroups, selection="cover", max_depth=2,
                min_support=min_support, size_exponent=0.5, alpha=0.5,
            )
            last_subgroups = sgs_ps
            if not sgs_ps:
                picks = rem_idx[np.argsort(-p_cur[rem_idx])[:step_size]]
                for idx in picks:
                    seen[int(idx)] = True
                    order.append(int(idx))
                continue
            soft_ps = [
                SoftSubgroup(
                    conditions=g.conditions,
                    membership=g.mask.astype(float),
                    quality=g.quality,
                    soft_support=float(g.support),
                    plausible_mass=float(np.dot(g.mask.astype(float), p_cur)),
                    mean_target=g.mean_target,
                )
                for g in sgs_ps
            ]
            rem_sorted = np.sort(p_cur[rem_idx])[::-1]
            p_floor = max(0.45, float(rem_sorted[min(rem_sorted.size - 1, max(step_size * 4, 30))]))
            p_min, p_max = float(p_cur.min()), float(p_cur.max())
            msr = (p_floor - p_min) / max(p_max - p_min, 1e-9)
            next_order = rank_direct_expected_ru(
                soft_ps,
                p_cur,
                concavity="holder",
                target_mode="tempered",
                labels=y_true,
                seed_indices=order,
                budget_limit=len(order) + step_size,
                min_score_ratio=msr,
            )
            for idx in next_order[len(order) :]:
                if not seen[int(idx)]:
                    seen[int(idx)] = True
                    order.append(int(idx))
            continue

        # Discover subgroups on current feedback-refined relevance p_cur
        sgs = _discover(p_cur)
        last_subgroups = sgs
        if not sgs:
            picks = rem_idx[np.argsort(-p_cur[rem_idx])[:step_size]]
            for idx in picks:
                seen[int(idx)] = True
                order.append(int(idx))
            continue

        # Take next `step_size` reads via yield-throttled interleaving starting from current `order`
        # with an adaptive plausibility floor so irrelevant papers are never dragged above plausible ones
        rem_sorted = np.sort(p_cur[rem_idx])[::-1]
        p_floor = max(0.45, float(rem_sorted[min(rem_sorted.size - 1, max(step_size * 4, 30))]))
        p_min, p_max = float(p_cur.min()), float(p_cur.max())
        msr = (p_floor - p_min) / max(p_max - p_min, 1e-9)

        if strategy == "active_ea_direct_andcg":
            imode, iconc = "aperture_bounded", "alpha_ndcg"
        elif strategy == "active_ea_direct_holder":
            imode, iconc = "aperture_bounded", "holder"
        else:
            imode, iconc = "yield_throttled", "alpha_ndcg"

        next_order = interleave_subgroups(
            sgs,
            p_cur,
            mode=imode,
            concavity=iconc,
            diversity_weight=0.55,
            labels=y_true,
            seed_indices=order,
            budget_limit=len(order) + step_size,
            min_score_ratio=msr,
        )
        for idx in next_order[len(order) :]:
            if not seen[int(idx)]:
                seen[int(idx)] = True
                order.append(int(idx))

    return order, last_subgroups


# ---------------------------------------------------------------------------
# Evidence Aperture: Scale-Normalized Soft Language Bias + Soft-Membership
# Direct Expected-rU Discovery & Anytime Ranking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SoftBiasLens:
    """Scale-normalized Soft Language Bias lens (prevalence-invariant analog of soft-bias-sd).

    Applies a multiplicative prior in (0, 1]:
        BiasFactor(g | S) = exp(-lambda_facet * cost(g)
                                -lambda_repeat * max(0, repeat_count(attr, S) - repeat_free_slots)
                                -lambda_depth * (len(g) - 1))

    Unlike raw additive penalties on WRAcc (which silently become hard filters at low
    prevalence because max(WRAcc) <= p(1-p)), a multiplicative log-prior is strictly
    prevalence-invariant and yields an exact, inspectable override ratio:
        Q(g2) / Q(g1) > exp(lambda_facet * (cost(g2) - cost(g1)))
    """

    name: str
    facet_costs: Dict[str, float]
    default_cost: float = 0.25
    tfidf_term_cost: float = 0.45
    lambda_facet: float = 0.65
    lambda_repeat: float = 0.45
    repeat_free_slots: int = 1
    lambda_depth: float = 0.12

    def attribute_cost(self, attribute: str) -> float:
        if attribute in self.facet_costs:
            return float(self.facet_costs[attribute])
        if attribute.startswith("term_"):
            return float(self.tfidf_term_cost)
        return float(self.default_cost)

    def override_ratio(self, attr_high_cost: str, attr_low_cost: str) -> float:
        """Exact quality multiplier required for `attr_high_cost` to override `attr_low_cost`."""
        diff = self.attribute_cost(attr_high_cost) - self.attribute_cost(attr_low_cost)
        return float(np.exp(self.lambda_facet * diff))

    def bias_factor(
        self,
        attributes: Sequence[str],
        selected_attr_counts: Dict[str, int],
    ) -> float:
        if not attributes:
            return 1.0
        c_max = max(self.attribute_cost(a) for a in attributes)
        # Repeat count tracks the most-repeated attribute used by this candidate
        rep_excess = max(
            max(0, int(selected_attr_counts.get(a, 0)) - int(self.repeat_free_slots))
            for a in attributes
        )
        depth_excess = max(0, len(attributes) - 1)
        exponent = (
            -float(self.lambda_facet) * c_max
            - float(self.lambda_repeat) * rep_excess
            - float(self.lambda_depth) * depth_excess
        )
        return float(np.exp(exponent))


def default_clinical_lens() -> SoftBiasLens:
    """Default clinical rapid-review soft bias lens: prefers PICO-S evidence axes over metadata."""
    return SoftBiasLens(
        name="clinical_default",
        facet_costs={
            "intervention_substance": 0.0,
            "population_group": 0.0,
            "comparator_type": 0.05,
            "care_setting": 0.0,
            "region_income": 0.0,
            "study_design": 0.05,
            "reported_direction": 0.15,
            "sample_size_bin": 0.65,
            "reporting_quality": 0.65,
            "struct_headings": 0.70,
            "abstract_len_bin": 0.70,
            "pub_year_bin": 0.65,
        },
        tfidf_term_cost=0.45,
        lambda_facet=0.65,
        lambda_repeat=0.45,
        repeat_free_slots=1,
        lambda_depth=0.12,
    )


def equity_setting_lens() -> SoftBiasLens:
    """Equity & reporting-context lens: zero penalty on setting, region, population, and reporting."""
    return SoftBiasLens(
        name="equity_setting",
        facet_costs={
            "region_income": 0.0,
            "care_setting": 0.0,
            "population_group": 0.0,
            "reporting_quality": 0.0,
            "intervention_substance": 0.25,
            "comparator_type": 0.35,
            "study_design": 0.25,
            "reported_direction": 0.10,
            "sample_size_bin": 0.60,
        },
        tfidf_term_cost=0.45,
        lambda_facet=0.80,
        lambda_repeat=0.45,
        repeat_free_slots=1,
        lambda_depth=0.12,
    )


def intervention_focus_lens() -> SoftBiasLens:
    """Intervention-arm lens: prioritizes treatments & comparators while keeping other axes overridable."""
    return SoftBiasLens(
        name="intervention_focus",
        facet_costs={
            "intervention_substance": 0.0,
            "comparator_type": 0.0,
            "population_group": 0.25,
            "study_design": 0.25,
            "care_setting": 0.30,
            "region_income": 0.30,
            "reported_direction": 0.25,
            "sample_size_bin": 0.70,
            "reporting_quality": 0.70,
        },
        tfidf_term_cost=0.45,
        lambda_facet=0.80,
        lambda_repeat=0.35,
        repeat_free_slots=2,
        lambda_depth=0.12,
    )


def flat_unbiased_lens() -> SoftBiasLens:
    """Flat ablation lens (all soft-bias penalties zeroed out)."""
    return SoftBiasLens(
        name="flat_unbiased",
        facet_costs={},
        default_cost=0.0,
        tfidf_term_cost=0.0,
        lambda_facet=0.0,
        lambda_repeat=0.0,
        repeat_free_slots=999,
        lambda_depth=0.0,
    )


@dataclass
class SoftSubgroup:
    """A soft-membership subgroup discovered over Soft Transformer Wordification witems."""

    conditions: Tuple[Condition, ...]
    membership: np.ndarray  # continuous float array in [0, 1] of length N
    quality: float
    soft_support: float
    plausible_mass: float
    mean_target: float
    bias_factor: float = 1.0
    aliases: Tuple[str, ...] = ()

    @property
    def description(self) -> str:
        return " AND ".join(str(c) for c in self.conditions) if self.conditions else "ALL"

    @property
    def attributes_used(self) -> Tuple[str, ...]:
        return tuple(c.attribute for c in self.conditions)


def discover_soft_aperture_subgroups(
    soft_table,  # SoftWordificationTable
    relevance_scores: np.ndarray,
    *,
    lens: Optional[SoftBiasLens] = None,
    k: int = 6,
    plausible_top_m: Optional[int] = 120,
    max_depth: int = 2,
    min_plaus_mass: float = 2.5,
    max_plaus_frac: float = 0.58,
    size_exponent: float = 0.45,
    alpha_cover: float = 0.25,
    max_cos_redundancy: float = 0.80,
    beam_width: int = 24,
) -> List[SoftSubgroup]:
    """Discover a diverse, soft-bias-guided set of soft-membership clinical subgroups.

    Generalizes Two-Scale Document-DSSD to:
      1. Continuous soft memberships m_c(d) in [0, 1] from Soft Transformer Wordification
         (using product t-norm m_{A & B}(d) = m_A(d) * m_B(d) for depth-2 conjunctions).
      2. Scale-normalized Soft Language Bias (`SoftBiasLens`) governing clinical facet
         priorities and cross-facet spread with an inspectable prevalence-invariant override ratio.
      3. Continuous relevance-weighted cover novelty over the plausible set P.
    """
    active_lens = lens if lens is not None else default_clinical_lens()
    scores = np.asarray(relevance_scores, dtype=float)
    n = scores.size
    witems = soft_table.witems
    M = np.asarray(soft_table.memberships, dtype=float)  # (N, C)
    if n == 0 or len(witems) == 0 or k <= 0:
        return []

    s_min, s_max = float(scores.min()), float(scores.max())
    p_hat = (scores - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)
    mean_full = float(p_hat.mean())

    # Identify plausible mask P
    p_mask = np.zeros(n, dtype=bool)
    if plausible_top_m is not None and plausible_top_m < n:
        p_mask[np.argsort(-p_hat)[: int(plausible_top_m)]] = True
    else:
        p_mask[:] = True

    p_weights = np.where(p_mask, np.maximum(1e-6, p_hat), 0.0)
    tot_p_mass = float(p_weights.sum())
    if tot_p_mass <= 1e-9:
        return []

    p_idx = np.where(p_mask)[0]
    pw_p = p_weights[p_idx]

    def _soft_quality(m_vec: np.ndarray) -> Tuple[float, float, float, float]:
        p_mass = float(np.dot(m_vec[p_idx], pw_p))
        if p_mass < min_plaus_mass:
            return -1e9, 0.0, p_mass, 0.0
        frac_p = p_mass / tot_p_mass
        if frac_p > max_plaus_frac:
            return -1e9, 0.0, p_mass, 0.0
        s_full = float(m_vec.sum())
        if s_full < 1.5:
            return -1e9, s_full, p_mass, 0.0
        mean_g = float(np.dot(m_vec, p_hat) / s_full)
        lift = mean_g - mean_full
        if lift <= 0.0:
            return float(lift), s_full, p_mass, mean_g
        q = lift * float(frac_p ** size_exponent) * float(max(0.0, 1.0 - frac_p))
        return float(q), s_full, p_mass, mean_g

    def _select_soft_set(cands: List[SoftSubgroup], target_k: int, cos_limit: float) -> List[SoftSubgroup]:
        if not cands:
            return []
        n_cands = len(cands)
        M_p = np.vstack([c.membership[p_idx] for c in cands]).astype(np.float64)  # (C, M_plaus)
        W_p = M_p * pw_p[None, :]
        denoms = W_p.sum(axis=1)
        safe_denoms = np.where(denoms > 1e-12, denoms, 1.0)
        norms = np.linalg.norm(M_p, axis=1)
        M_p_unit = M_p / np.where(norms > 1e-12, norms, 1.0)[:, None]
        qualities = np.array([c.quality for c in cands], dtype=np.float64)
        cand_attrs = [c.attributes_used for c in cands]

        selected: List[SoftSubgroup] = []
        cover_counts_p = np.zeros(p_idx.size, dtype=np.float64)
        attr_counts: Dict[str, int] = {}
        blocked = denoms <= 1e-12

        for _ in range(min(target_k, n_cands)):
            if blocked.all():
                break
            alpha_vec = np.power(float(alpha_cover), cover_counts_p)
            novs = (W_p @ alpha_vec) / safe_denoms
            bf_cache: Dict[Tuple[str, ...], float] = {}
            bfs = np.ones(n_cands, dtype=np.float64)
            for idx in np.where(~blocked)[0]:
                au = cand_attrs[idx]
                bf_val = bf_cache.get(au)
                if bf_val is None:
                    bf_val = float(active_lens.bias_factor(au, attr_counts))
                    bf_cache[au] = bf_val
                bfs[idx] = bf_val

            scores = qualities * novs * bfs
            scores[blocked] = -1e18
            best_i = int(np.argmax(scores))
            if scores[best_i] <= -1e17:
                break
            chosen = cands[best_i]
            chosen.bias_factor = float(bfs[best_i])
            selected.append(chosen)
            blocked[best_i] = True
            cover_counts_p += M_p[best_i]
            for a in chosen.attributes_used:
                attr_counts[a] = attr_counts.get(a, 0) + 1
            if norms[best_i] > 1e-12:
                cos_sims = M_p_unit @ M_p_unit[best_i]
                blocked |= (norms > 1e-12) & (cos_sims >= float(cos_limit))
        return selected

    # Depth 1 candidates
    depth1: List[SoftSubgroup] = []
    valid_atomics: List[Tuple[int, SoftSubgroup]] = []
    for j, w in enumerate(witems):
        m_j = M[:, j]
        q, sf, pm, mg = _soft_quality(m_j)
        if q > 0.0:
            sg = SoftSubgroup(
                conditions=(Condition(w.attribute, w.value),),
                membership=m_j,
                quality=q,
                soft_support=sf,
                plausible_mass=pm,
                mean_target=mg,
                aliases=w.aliases,
            )
            depth1.append(sg)
            valid_atomics.append((j, sg))

    if not depth1:
        return []

    all_cands: List[SoftSubgroup] = list(depth1)
    if max_depth >= 2:
        beam = _select_soft_set(depth1, target_k=beam_width, cos_limit=0.92)
        seen_keys = {tuple(sorted((c.attribute, c.value) for c in g.conditions)) for g in depth1}
        for _d in range(2, max_depth + 1):
            next_lvl: List[SoftSubgroup] = []
            for parent in beam:
                used = set(parent.attributes_used)
                for j, atom in valid_atomics:
                    attr_j = atom.conditions[0].attribute
                    if attr_j in used:
                        continue
                    key = tuple(sorted((c.attribute, c.value) for c in (parent.conditions + atom.conditions)))
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    # Smooth fuzzy conjunction (equals exact AND on binary {0, 1})
                    m_conj = parent.membership * atom.membership
                    q, sf, pm, mg = _soft_quality(m_conj)
                    if q <= parent.quality * 1.03:
                        continue
                    next_lvl.append(
                        SoftSubgroup(
                            conditions=tuple(sorted(parent.conditions + atom.conditions, key=lambda c: (c.attribute, c.value))),
                            membership=m_conj,
                            quality=q,
                            soft_support=sf,
                            plausible_mass=pm,
                            mean_target=mg,
                        )
                    )
            if not next_lvl:
                break
            all_cands.extend(next_lvl)
            beam = _select_soft_set(next_lvl, target_k=beam_width, cos_limit=0.92)

    return _select_soft_set(all_cands, target_k=k, cos_limit=max_cos_redundancy)


def rank_direct_expected_ru(
    subgroups: Sequence[SoftSubgroup],
    relevance_scores: np.ndarray,
    *,
    concavity: str = "alpha_ndcg",
    target_mode: str = "equal",
    alpha_ndcg: float = 0.5,
    holder_gamma: float = 0.5,
    labels: Optional[np.ndarray] = None,
    seed_indices: Sequence[int] = (),
    budget_limit: Optional[int] = None,
    min_score_ratio: float = 0.0,
    yield_prior: float = 2.0,
    base_floor: float = 0.04,
) -> List[int]:
    """Direct expected-marginal-rU anytime ranking over soft-membership subgroups.

    At every budget step t, selects the next plausible paper d* maximizing exact
    row-normalized expected marginal utility gain under our continuous curve metric:
        score(d | S_t) = p_norm(d) * [ sum_g m_tilde(d, g) * Delta_u_g(x_g(t)) * yield_g(t)
                                       + base_floor * max_g(Delta_u_g * yield_g) ]

    where:
      - `m_tilde(d, g) = m(d, g) / max(1, sum_h m(d, h))` prevents multi-tag dominant papers
        from double-counting utility over rare single-subgroup papers.
      - `Delta_u_g` is the exact discrete marginal derivative of our metric:
          * `alpha_ndcg`: q*_g * (1 - alpha)^{x_g}
          * `holder`:     (q*_g)^{1 - gamma} * [(x_g + 1)^gamma - x_g^gamma]
      - No broken `gain_cap = sum(marg_g)` dilution: an uncovered rare subgroup naturally
        commands full marginal derivative against a saturated dominant subgroup!
    """
    scores = np.asarray(relevance_scores, dtype=float)
    n = scores.size
    s_min, s_max = float(scores.min()), float(scores.max())
    p_norm = (scores - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)

    limit = n if budget_limit is None else min(n, int(budget_limit))
    seen = np.zeros(n, dtype=bool)
    order: List[int] = []
    for idx in seed_indices:
        if 0 <= idx < n and not seen[idx]:
            seen[idx] = True
            order.append(int(idx))

    if not subgroups:
        rem = [int(i) for i in np.argsort(-scores) if not seen[i]]
        return (order + rem)[:limit]

    k = len(subgroups)
    M_s = np.vstack([np.asarray(g.membership, dtype=float) for g in subgroups])  # (k, n)
    # Row-normalized soft membership per document so overlapping tags cannot double-count
    col_sums = M_s.sum(axis=0)  # (n,)
    M_tilde = M_s / np.maximum(1.0, col_sums)[None, :]  # (k, n)

    # Target distribution q* over discovered subgroups
    if target_mode == "tempered":
        masses = np.array([max(1e-6, float(g.plausible_mass)) for g in subgroups], dtype=float)
        q_star = np.sqrt(masses)
        q_star = q_star / q_star.sum()
    else:
        q_star = np.full(k, 1.0 / k, dtype=float)

    # Track soft credit x_g (hits if labels observed else expected relevance p_norm) & attempts a_g
    x_credit = np.zeros(k, dtype=float)
    a_attempts = np.zeros(k, dtype=float)
    for idx in order:
        m_d = M_s[:, idx]
        a_attempts += m_d
        if labels is not None:
            x_credit += m_d * float(labels[idx] > 0)
        else:
            x_credit += m_d * float(p_norm[idx])

    def _yield_mult() -> np.ndarray:
        if labels is None:
            return np.ones(k, dtype=float)
        tot_a = float(a_attempts.sum())
        tot_x = float(x_credit.sum())
        base_r = (tot_x + 1.0) / (tot_a + 4.0)
        g_r = (x_credit + yield_prior * base_r) / (a_attempts + yield_prior)
        return np.clip(g_r / max(base_r, 1e-4), 0.02, 1.5)

    while len(order) < limit:
        rem_idx = np.where(~seen)[0]
        if rem_idx.size == 0:
            break
        if min_score_ratio > 0.0:
            plaus_rem = rem_idx[p_norm[rem_idx] >= min_score_ratio]
            cand_idx = plaus_rem if plaus_rem.size > 0 else rem_idx
        else:
            cand_idx = rem_idx

        ym = _yield_mult()
        # Account for failed reads (misses) in effective exploration budget so dead false-positive
        # subgroups cannot stay pinned at x_credit = 0 forever while real subgroups saturate.
        x_eff = x_credit + 0.30 * np.maximum(0.0, a_attempts - x_credit) if labels is not None else x_credit
        if concavity == "alpha_ndcg":
            delta_u = q_star * np.power(1.0 - float(alpha_ndcg), x_eff) * ym
        elif concavity == "holder":
            g_exp = float(holder_gamma)
            delta_u = (
                np.power(q_star, 1.0 - g_exp)
                * (np.power(x_eff + 1.0, g_exp) - np.power(x_eff, g_exp))
                * ym
            )
        else:
            raise ValueError(f"Unknown concavity '{concavity}'")

        max_du = float(delta_u.max()) if delta_u.size else 0.0
        marg_gain = M_tilde[:, cand_idx].T @ delta_u + float(base_floor) * max_du
        expected_gain = p_norm[cand_idx] * marg_gain
        pick = int(cand_idx[int(np.argmax(expected_gain))])
        seen[pick] = True
        order.append(pick)

        m_d = M_s[:, pick]
        a_attempts += m_d
        if labels is not None:
            x_credit += m_d * float(labels[pick] > 0)
        else:
            x_credit += m_d * float(p_norm[pick])

    return order


def active_evidence_aperture_screen(
    soft_table,  # SoftWordificationTable
    X_features: np.ndarray,
    stage1_scores: np.ndarray,
    labels: np.ndarray,
    *,
    lens: Optional[SoftBiasLens] = None,
    concavity: str = "alpha_ndcg",
    target_mode: str = "equal",
    ranking_mode: str = "direct_ru",
    k_subgroups: int = 6,
    refresh_every: int = 10,
    plausible_top_m: int = 120,
    budget_limit: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[int], List[SoftSubgroup]]:
    """Equalized online Evidence Aperture screening loop.

    Uses the EXACT same online relevance model p_t(d) as `active_dssd_screen` / `active_greedy`
    (blending Stage-1 scores with an L2 logistic regression trained on human labels read so far
    over the exact same `X_features`), isolating strictly the gain of:
      1. Soft Transformer Wordification (`soft_table`),
      2. Scale-Normalized Soft Language Bias (`lens`), and
      3. Direct Expected-`rU` Discovery & Anytime Ranking (`discover_soft_aperture_subgroups` + `rank_direct_expected_ru`).
    """
    from sklearn.linear_model import LogisticRegression

    scores = np.asarray(stage1_scores, dtype=float)
    y_true = np.asarray(labels, dtype=int)
    n = scores.size
    limit = n if budget_limit is None else min(n, int(budget_limit))

    rng = np.random.default_rng(seed)
    s_min, s_max = float(scores.min()), float(scores.max())
    p0 = (scores - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)
    p0_j = p0 + rng.uniform(0.0, 1e-6, size=n)

    seen = np.zeros(n, dtype=bool)
    order: List[int] = []
    last_subgroups: List[SoftSubgroup] = []

    def _update_relevance() -> np.ndarray:
        if len(order) < 8:
            return p0_j.copy()
        y_obs = y_true[order]
        if int(y_obs.sum()) < 2 or int((1 - y_obs).sum()) < 2:
            return p0_j.copy()
        clf = LogisticRegression(solver="liblinear", max_iter=200, class_weight="balanced")
        clf.fit(X_features[order], y_obs)
        p_fb = clf.predict_proba(X_features)[:, 1]
        eta = min(0.55, 0.20 + 0.35 * (len(order) / 60.0))
        p_blend = (1.0 - eta) * p0 + eta * p_fb
        p_blend[order] = y_true[order].astype(float)
        return p_blend + rng.uniform(0.0, 1e-6, size=n)

    while len(order) < limit:
        p_cur = _update_relevance()
        step_size = min(refresh_every, limit - len(order))
        rem_idx = np.where(~seen)[0]
        if rem_idx.size == 0:
            break

        m_eff = min(n, max(40, plausible_top_m))
        top_cut = float(np.sort(p_cur)[::-1][min(n - 1, m_eff - 1)])
        n_ab = int(np.sum(p_cur >= max(0.55, top_cut)))
        eff_m = max(30, min(m_eff, n_ab))

        sgs = discover_soft_aperture_subgroups(
            soft_table,
            p_cur,
            lens=lens,
            k=k_subgroups,
            plausible_top_m=eff_m,
            max_depth=2,
            min_plaus_mass=2.5,
            max_plaus_frac=0.58,
            size_exponent=0.45,
            alpha_cover=0.25,
        )
        last_subgroups = sgs
        if not sgs:
            picks = rem_idx[np.argsort(-p_cur[rem_idx])[:step_size]]
            for idx in picks:
                seen[int(idx)] = True
                order.append(int(idx))
            continue

        rem_sorted = np.sort(p_cur[rem_idx])[::-1]
        p_floor = max(0.45, float(rem_sorted[min(rem_sorted.size - 1, max(step_size * 4, 30))]))
        p_min, p_max = float(p_cur.min()), float(p_cur.max())
        msr = (p_floor - p_min) / max(p_max - p_min, 1e-9)

        if ranking_mode == "round_robin":
            hard_sgs = [
                Subgroup(
                    conditions=g.conditions,
                    mask=(g.membership >= 0.5),
                    quality=g.quality,
                    support=int((g.membership >= 0.5).sum()),
                    mean_target=g.mean_target,
                )
                for g in sgs
                if int((g.membership >= 0.5).sum()) >= 1
            ]
            next_order = interleave_subgroups(
                hard_sgs,
                p_cur,
                mode="yield_throttled",
                labels=y_true,
                seed_indices=order,
                budget_limit=len(order) + step_size,
                min_score_ratio=msr,
            )
        else:
            next_order = rank_direct_expected_ru(
                sgs,
                p_cur,
                concavity=concavity,
                target_mode=target_mode,
                labels=y_true,
                seed_indices=order,
                budget_limit=len(order) + step_size,
                min_score_ratio=msr,
            )
        for idx in next_order[len(order) :]:
            if not seen[int(idx)]:
                seen[int(idx)] = True
                order.append(int(idx))

    return order, last_subgroups


# ---------------------------------------------------------------------------
# Zero-Feedback Declared-Facet Interleaving & Baselines (Confirmatory Step-4 Arm)
# ---------------------------------------------------------------------------


def declared_turn_taking(
    facet_masks: np.ndarray,
    stage1_scores: np.ndarray,
    *,
    include_general_turn: bool = True,
    min_score_ratio: float = 0.0,
    budget_limit: Optional[int] = None,
    seed: int = 42,
) -> List[int]:
    """Zero-feedback plain turn-taking over declared facets (with optional general Stage-1 turn).

    Args:
        facet_masks: shape (F, N) binary/continuous relevance membership for F declared facets.
        stage1_scores: shape (N,) frozen Stage-1 relevance scores.
        include_general_turn: if True, adds one general Stage-1 turn per round so untagged
            relevant papers still enter smoothly (per Round-5 peer-review comparator).
    """
    scores = np.asarray(stage1_scores, dtype=float)
    n = scores.size
    rng = np.random.default_rng(seed)
    scores_j = scores + rng.uniform(0.0, 1e-6, size=n)
    s_min, s_max = float(scores.min()), float(scores.max())
    p_norm = (scores - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)
    limit = n if budget_limit is None else min(n, int(budget_limit))

    M = np.asarray(facet_masks, dtype=float)
    if M.ndim != 2 or M.shape[0] == 0:
        return [int(i) for i in np.argsort(-scores_j)][:limit]
    f_cnt = M.shape[0]

    # Build ordered queues: one per active facet (+ optional general queue)
    queues: List[List[int]] = []
    for f in range(f_cnt):
        idx = np.where(M[f] >= 0.5)[0]
        if idx.size > 0:
            queues.append([int(i) for i in idx[np.argsort(-scores_j[idx])]])
    general_q = [int(i) for i in np.argsort(-scores_j)]
    if include_general_turn:
        queues.append(general_q)

    if not queues:
        return general_q[:limit]

    ptrs = [0] * len(queues)
    gen_ptr = 0
    seen = np.zeros(n, dtype=bool)
    order: List[int] = []
    q_idx = 0
    stalled = 0

    while len(order) < limit:
        q = queues[q_idx]
        picked = None
        while ptrs[q_idx] < len(q):
            cand = q[ptrs[q_idx]]
            ptrs[q_idx] += 1
            if seen[cand]:
                continue
            if min_score_ratio > 0.0 and p_norm[cand] < min_score_ratio:
                # Reached below plausibility floor in this queue -> treat as exhausted for floor phase
                ptrs[q_idx] = len(q)
                break
            picked = cand
            break

        if picked is not None:
            seen[picked] = True
            order.append(picked)
            stalled = 0
        else:
            stalled += 1
            if stalled >= len(queues):
                # All queues exhausted above floor -> drain remaining pool by Stage-1 score
                while gen_ptr < n and len(order) < limit:
                    cand = general_q[gen_ptr]
                    gen_ptr += 1
                    if not seen[cand]:
                        seen[cand] = True
                        order.append(cand)
                break
        q_idx = (q_idx + 1) % len(queues)

    return order


def declared_xquad(
    facet_masks: np.ndarray,
    stage1_scores: np.ndarray,
    *,
    lam: float = 0.5,
    coverage_decay: float = 0.5,
    budget_limit: Optional[int] = None,
    seed: int = 42,
) -> List[int]:
    """Zero-feedback xQuAD diversification (Santos et al., WWW 2010) over declared facets.

    Uses a calibrated coverage decay `coverage_decay` (default 0.5, matching standard
    alpha-nDCG/xQuAD saturation) and row-normalized facet membership so high LLM scores
    (~0.95) do not instantaneously exhaust a facet after a single pick. Setting
    `coverage_decay=1.0` reproduces uncalibrated raw-probability decay.
    """
    scores = np.asarray(stage1_scores, dtype=float)
    n = scores.size
    rng = np.random.default_rng(seed)
    s_min, s_max = float(scores.min()), float(scores.max())
    p_norm = (scores - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)
    p_norm = np.clip(p_norm + rng.uniform(0.0, 1e-6, size=n), 0.0, 1.0 + 1e-6)
    limit = n if budget_limit is None else min(n, int(budget_limit))

    M = np.asarray(facet_masks, dtype=float)
    if M.ndim != 2 or M.shape[0] == 0:
        return [int(i) for i in np.argsort(-p_norm)][:limit]
    f_cnt = M.shape[0]
    # Row-normalize per-document membership so diversity term lies cleanly in [0, p_norm]
    col_sums = M.sum(axis=0)
    M_tilde = M / np.maximum(1.0, col_sums)[None, :]
    uncovered = np.ones(f_cnt, dtype=float)
    seen = np.zeros(n, dtype=bool)
    order: List[int] = []

    while len(order) < limit:
        rem = np.where(~seen)[0]
        if rem.size == 0:
            break
        # Calibrated xQuAD: (1 - lam) * P(d) + lam * P(d) * sum_f m_tilde(d, f) * prod_{s in S}(1 - c * P(s|f))
        div = (M_tilde[:, rem].T @ uncovered) * p_norm[rem]
        sc = (1.0 - float(lam)) * p_norm[rem] + float(lam) * div
        pick = int(rem[int(np.argmax(sc))])
        seen[pick] = True
        order.append(pick)
        uncovered *= np.clip(1.0 - float(coverage_decay) * M[:, pick] * min(1.0, float(p_norm[pick])), 0.0, 1.0)

    return order


def shuffle_facet_identity_within_bands(
    facet_masks: np.ndarray,
    stage1_scores: np.ndarray,
    *,
    band_width: float = 5.0,
    seed: int = 42,
) -> np.ndarray:
    """Negative control: preserve the EXACT set of tagged papers & score bands, swap ONLY facet identity.

    Within each `band_width`-point Stage-1 score band (e.g., [90, 95), [95, 100]), randomly
    permutes the facet-membership column vectors strictly among papers that have at least one tag.
    Separates true facet-identity gains from a mere "prefer tagged papers" effect.
    """
    M = np.asarray(facet_masks, dtype=float)
    out = M.copy()
    if M.ndim != 2 or M.shape[0] <= 1:
        return out
    scores = np.asarray(stage1_scores, dtype=float)
    rng = np.random.default_rng(seed)
    tagged_cols = np.where(M.sum(axis=0) > 0.0)[0]
    if tagged_cols.size <= 1:
        return out
    eff_bw = float(band_width) if float(scores.max()) > 1.5 else float(band_width) / 100.0
    bands = np.floor(scores[tagged_cols] / max(eff_bw, 1e-6)).astype(int)
    for b in np.unique(bands):
        cols_b = tagged_cols[bands == b]
        if cols_b.size > 1:
            perm = rng.permutation(cols_b)
            out[:, cols_b] = M[:, perm]
    return out


def build_any_tag_mask(facet_masks: np.ndarray) -> np.ndarray:
    """Negative control: collapse all declared facets into a single binary 'has any tag' facet (1, N)."""
    M = np.asarray(facet_masks, dtype=float)
    if M.ndim != 2 or M.shape[1] == 0:
        return np.zeros((1, 0), dtype=float)
    return (M.sum(axis=0, keepdims=True) > 0.0).astype(float)


def build_correct_tags_mask(
    review: Dict[str, object],
    pool_pmids: Sequence[str],
    llm_published_masks: np.ndarray,
    published_facet_ids: Sequence[str],
) -> np.ndarray:
    """True upper-bound tag matrix: exact ground-truth strata on relevant papers, LLM tags on irrelevant papers."""
    M = np.asarray(llm_published_masks, dtype=float).copy()
    axis = str(review["primary_subgroup_axis"])
    fid_to_row = {str(fid): i for i, fid in enumerate(published_facet_ids)}
    pmid_to_col = {str(p): i for i, p in enumerate(pool_pmids)}
    rel_cols: Dict[int, set[int]] = {}
    for tr in review["trials"]:  # type: ignore[index]
        if not tr.get("in_pubmed_pool"):
            continue
        g = str(tr["subgroups"][axis])
        if g not in fid_to_row:
            continue
        row = fid_to_row[g]
        for p in tr.get("in_pool_pmids", []):
            col = pmid_to_col.get(str(p))
            if col is not None:
                rel_cols.setdefault(col, set()).add(row)
    for col, rows in rel_cols.items():
        M[:, col] = 0.0
        for row in rows:
            M[row, col] = 1.0
    return M


def declared_aperture_direct_ru(
    facet_masks: np.ndarray,
    stage1_scores: np.ndarray,
    *,
    concavity: str = "alpha_ndcg",
    target_mode: str = "equal",
    alpha_ndcg: float = 0.5,
    holder_gamma: float = 0.5,
    min_score_ratio: float = 0.0,
    base_floor: float = 0.08,
    budget_limit: Optional[int] = None,
    seed: int = 42,
) -> List[int]:
    """Zero-feedback Declared Evidence Aperture: direct expected-rU ranking over declared facets."""
    scores = np.asarray(stage1_scores, dtype=float)
    n = scores.size
    rng = np.random.default_rng(seed)
    scores_j = scores + rng.uniform(0.0, 1e-6, size=n)
    M = np.asarray(facet_masks, dtype=float)
    if M.ndim != 2 or M.shape[0] == 0:
        return [int(i) for i in np.argsort(-scores_j)][: (budget_limit or n)]

    s_min, s_max = float(scores.min()), float(scores.max())
    p_norm = (scores - s_min) / (s_max - s_min) if s_max > s_min else np.full(n, 0.5)
    sgs: List[SoftSubgroup] = []
    for f in range(M.shape[0]):
        mf = np.clip(M[f], 0.0, 1.0)
        if float(mf.sum()) < 1e-6:
            continue
        sgs.append(
            SoftSubgroup(
                conditions=(Condition("declared_facet", str(f)),),
                membership=mf,
                quality=1.0,
                soft_support=float(mf.sum()),
                plausible_mass=float(np.dot(mf, p_norm)),
                mean_target=float(np.dot(mf, p_norm) / max(1e-9, float(mf.sum()))),
            )
        )
    return rank_direct_expected_ru(
        sgs,
        scores_j,
        concavity=concavity,
        target_mode=target_mode,
        alpha_ndcg=alpha_ndcg,
        holder_gamma=holder_gamma,
        labels=None,
        min_score_ratio=min_score_ratio,
        base_floor=base_floor,
        budget_limit=budget_limit,
    )



