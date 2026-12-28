"""CC-BY-4.0 clinical-subgroup rapid-review benchmark schema, validator, and evaluator.

Design principles (grounded in peer review and copyright hygiene):
1. Strictly CC-BY-4.0 source reviews only (verified in JATS XML license metadata).
2. Zero redistribution of copyrighted PubMed titles/abstracts: committed benchmark
   manifests store only factual identifiers (PMIDs, PMCIDs, DOIs), CC-BY protocol
   criteria, CC-BY published subgroup structures, and CC-BY study-level meta-analysis
   data. Abstracts are fetched on demand via NCBI E-utilities into gitignored `data/`.
3. Trial-level deduplication: multiple PubMed reports from the same clinical trial map
   to one canonical `trial_id`; discovering any report discovers the trial.
4. Primary vs small subgroup separation: primary endpoint is post-seed trial-level mean
   recall over published clinical subgroups with >= 3 trials; small subgroups (1-2 trials)
   are tracked separately via a missed-subgroup count.
5. Meta-analysis precision weights belong in synthesis & post-screening reporting, NOT
   in screening rank scores: we compute DerSimonian-Laird random-effects estimates and
   report "share of information found" (overall and per subgroup) plus pooled-effect shift.
"""

from __future__ import annotations

import collections
import gzip
import json
import math
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


ALLOWED_LICENSES = {"CC-BY-4.0", "CC-BY-3.0", "CC-BY"}
ALLOWED_EFFECT_MEASURES = {"log_or", "log_rr", "smd", "md", "log_hr", "rd"}
FORBIDDEN_TEXT_KEYS = {"abstract", "abstract_text", "full_text"}


@dataclass(frozen=True)
class MetaAnalysisResult:
    """DerSimonian-Laird random-effects and fixed-effect inverse-variance summary."""

    n_studies: int
    pooled_re: float
    se_re: float
    ci_low_re: float
    ci_high_re: float
    pooled_fe: float
    se_fe: float
    q_stat: float
    tau2: float
    i2: float
    weights_re: np.ndarray
    weights_fe: np.ndarray


def dersimonian_laird(
    effects: Sequence[float],
    ses: Sequence[float],
) -> MetaAnalysisResult:
    """Compute fixed-effect and DerSimonian-Laird random-effects inverse-variance synthesis.

    Parameters
    ----------
    effects:
        Study-level point estimates on the analysis scale (e.g., log OR, log RR, SMD, MD).
    ses:
        Positive within-study standard errors on the same scale.
    """
    y = np.asarray(effects, dtype=float)
    se = np.asarray(ses, dtype=float)
    if y.ndim != 1 or se.ndim != 1 or y.size != se.size:
        raise ValueError("effects and ses must be 1D arrays of equal length.")
    if y.size == 0:
        raise ValueError("At least one study is required for meta-analysis.")
    if np.any(se <= 0) or np.any(~np.isfinite(se)) or np.any(~np.isfinite(y)):
        raise ValueError("All effects must be finite and all ses must be finite and > 0.")

    v = se ** 2
    w_fe = 1.0 / v
    sum_w_fe = float(np.sum(w_fe))
    pooled_fe = float(np.sum(w_fe * y) / sum_w_fe)
    se_fe = float(math.sqrt(1.0 / sum_w_fe))

    k = int(y.size)
    if k == 1:
        q_stat = 0.0
        tau2 = 0.0
        i2 = 0.0
    else:
        q_stat = float(np.sum(w_fe * (y - pooled_fe) ** 2))
        c_denom = sum_w_fe - float(np.sum(w_fe ** 2)) / sum_w_fe
        tau2 = max(0.0, (q_stat - (k - 1)) / c_denom) if c_denom > 0 else 0.0
        i2 = max(0.0, (q_stat - (k - 1)) / q_stat) * 100.0 if q_stat > 0 else 0.0

    w_re = 1.0 / (v + tau2)
    sum_w_re = float(np.sum(w_re))
    pooled_re = float(np.sum(w_re * y) / sum_w_re)
    se_re = float(math.sqrt(1.0 / sum_w_re))
    ci_low = pooled_re - 1.96 * se_re
    ci_high = pooled_re + 1.96 * se_re

    return MetaAnalysisResult(
        n_studies=k,
        pooled_re=pooled_re,
        se_re=se_re,
        ci_low_re=ci_low,
        ci_high_re=ci_high,
        pooled_fe=pooled_fe,
        se_fe=se_fe,
        q_stat=q_stat,
        tau2=tau2,
        i2=i2,
        weights_re=w_re,
        weights_fe=w_fe,
    )


def se_from_ci(ci_low: float, ci_high: float, *, log_scale: bool = False) -> Tuple[float, float]:
    """Return `(effect_mid, se)` from a 95% confidence interval.

    If `log_scale=True`, transforms positive ratio bounds `(ci_low, ci_high)` onto
    the natural-log scale before computing the midpoint and SE.
    """
    if log_scale:
        if ci_low <= 0 or ci_high <= 0:
            raise ValueError("Ratio CI bounds must be strictly positive for log_scale=True.")
        lo, hi = math.log(ci_low), math.log(ci_high)
    else:
        lo, hi = float(ci_low), float(ci_high)
    if hi <= lo:
        raise ValueError(f"Upper CI bound ({hi}) must exceed lower CI bound ({lo}).")
    return 0.5 * (lo + hi), (hi - lo) / (2.0 * 1.96)


def load_pool_pmids(path: pathlib.Path) -> List[str]:
    """Load a locked PubMed candidate pool PMID list from `.txt` or `.txt.gz`."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            lines = f.read().splitlines()
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


def save_pool_pmids(path: pathlib.Path, pmids: Iterable[str], *, preserve_order: bool = False) -> int:
    """Write deduplicated PMIDs to `.txt` or `.txt.gz` (sorted by default, or preserving order)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if preserve_order:
        seen: set[str] = set()
        clean: List[str] = []
        for p in pmids:
            s = str(p).strip()
            if s and s not in seen:
                seen.add(s)
                clean.append(s)
    else:
        clean = sorted({str(p).strip() for p in pmids if str(p).strip()}, key=lambda s: (len(s), s))
    payload = "\n".join(clean) + "\n"
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(payload)
    else:
        path.write_text(payload, encoding="utf-8")
    return len(clean)


def validate_review_record(
    review: Dict[str, Any],
    *,
    pool_pmids: Optional[Sequence[str]] = None,
    min_pool_size: int = 300,
    min_recovery_rate: float = 0.80,
) -> List[str]:
    """Validate a single benchmark review manifest entry. Returns list of error strings (empty = valid)."""
    errors: List[str] = []

    def _walk_forbidden(obj: Any, prefix: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k.lower() in FORBIDDEN_TEXT_KEYS:
                    errors.append(f"Forbidden redistributed text field '{prefix}{k}'.")
                _walk_forbidden(v, f"{prefix}{k}.")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk_forbidden(item, f"{prefix}[{idx}].")

    _walk_forbidden(review)

    for req in ("review_id", "pmcid", "title", "journal", "pub_date", "license", "temporal_split", "protocol", "pubmed_query", "subgroup_axes", "trials"):
        if req not in review:
            errors.append(f"Missing required field '{req}'.")

    lic = str(review.get("license", ""))
    if lic not in ALLOWED_LICENSES:
        errors.append(f"License '{lic}' is not strictly CC-BY ({sorted(ALLOWED_LICENSES)}).")

    if review.get("temporal_split") not in {"pre_cutoff", "post_cutoff"}:
        errors.append(f"Invalid temporal_split '{review.get('temporal_split')}'.")

    pq = review.get("pubmed_query", {})
    if not isinstance(pq.get("query_chunks"), list) or not pq.get("query_chunks"):
        errors.append("pubmed_query.query_chunks must be a non-empty list of query strings.")

    axes = review.get("subgroup_axes", {})
    if not isinstance(axes, dict) or not axes:
        errors.append("subgroup_axes must declare at least one clinical subgroup axis.")

    trials = review.get("trials", [])
    if not isinstance(trials, list) or not trials:
        errors.append("trials must be a non-empty list.")

    seen_trial_ids = set()
    pool_set = set(str(p) for p in pool_pmids) if pool_pmids is not None else None
    if pool_set is not None and len(pool_set) < min_pool_size:
        errors.append(f"Locked pool size {len(pool_set)} < min_pool_size {min_pool_size}.")

    n_pubmed_indexed = 0
    n_in_pool = 0

    for tr in trials:
        tid = str(tr.get("trial_id", ""))
        if not tid:
            errors.append("Trial missing trial_id.")
        elif tid in seen_trial_ids:
            errors.append(f"Duplicate trial_id '{tid}'.")
        seen_trial_ids.add(tid)

        pmids = [str(p) for p in tr.get("pmids", []) if str(p).strip()]
        if pmids:
            n_pubmed_indexed += 1
        in_pool_flag = bool(tr.get("in_pubmed_pool", False))
        if pool_set is not None:
            actual_in_pool = any(p in pool_set for p in pmids)
            if in_pool_flag != actual_in_pool:
                errors.append(
                    f"Trial '{tid}' has in_pubmed_pool={in_pool_flag} but pool match is {actual_in_pool}."
                )
            if actual_in_pool:
                n_in_pool += 1
        elif in_pool_flag:
            n_in_pool += 1

        subgs = tr.get("subgroups", {})
        for ax_name in subgs:
            if ax_name not in axes:
                errors.append(f"Trial '{tid}' uses undeclared subgroup axis '{ax_name}'.")

        po = tr.get("primary_outcome")
        if po is not None:
            meas = po.get("effect_measure")
            if meas not in ALLOWED_EFFECT_MEASURES:
                errors.append(f"Trial '{tid}' has unsupported effect_measure '{meas}'.")
            se_val = po.get("se")
            eff_val = po.get("effect")
            if eff_val is None or not math.isfinite(float(eff_val)):
                errors.append(f"Trial '{tid}' has non-finite primary_outcome.effect.")
            if se_val is None or float(se_val) <= 0 or not math.isfinite(float(se_val)):
                errors.append(f"Trial '{tid}' has invalid primary_outcome.se ({se_val}).")

    if n_pubmed_indexed > 0:
        rec = n_in_pool / n_pubmed_indexed
        if rec < min_recovery_rate:
            errors.append(
                f"PubMed pool recovery {n_in_pool}/{n_pubmed_indexed} ({rec:.1%}) < min_recovery_rate ({min_recovery_rate:.0%})."
            )

    return errors


def evaluate_benchmark_order(
    review: Dict[str, Any],
    pool_pmids: Sequence[str],
    order: Sequence[int],
    seed_pmids: Sequence[str],
    *,
    rate: float,
    axis: str,
    min_trials_primary: int = 3,
) -> Dict[str, Any]:
    """Evaluate a screening order on one CC-BY benchmark review.

    Strictly computes:
    - Post-seed trial-level recall (overall, mean over subgroups with >= min_trials_primary
      trials, per-subgroup dict, and pooled count of small 1-2 trial subgroups missed).
    - Post-seed paper-level recall over in-pool included PMIDs.
    - Secondary synthesis diagnostics (when study-level `primary_outcome` effect & SE exist):
      random-effects Fisher information share recovered (overall & per subgroup),
      pooled random-effects estimate vs full-pool truth, absolute error, direction flip,
      and I^2 shift.
    """
    n_pool = len(pool_pmids)
    if n_pool == 0:
        raise ValueError("pool_pmids cannot be empty.")
    k = max(1, int(math.floor(rate * n_pool)))
    order_arr = np.asarray(order, dtype=int)
    screened_pmids = {str(pool_pmids[i]) for i in order_arr[:k].tolist()}
    seed_pmid_set = {str(p) for p in seed_pmids}
    pool_set = {str(p) for p in pool_pmids}

    # Build canonical in-pool trial records for this subgroup axis
    in_pool_trials: List[Dict[str, Any]] = []
    seed_trial_ids = set()
    all_in_pool_pos_pmids = set()

    for tr in review["trials"]:
        tr_pmids = [str(p) for p in tr.get("pmids", []) if str(p) in pool_set]
        if not tr_pmids:
            continue
        all_in_pool_pos_pmids.update(tr_pmids)
        tid = str(tr["trial_id"])
        if any(p in seed_pmid_set for p in tr_pmids):
            seed_trial_ids.add(tid)
        in_pool_trials.append(
            {
                "trial_id": tid,
                "pmids": tr_pmids,
                "subgroup": tr.get("subgroups", {}).get(axis),
                "found": any(p in screened_pmids for p in tr_pmids),
                "primary_outcome": tr.get("primary_outcome"),
            }
        )

    # Paper-level post-seed recall
    non_seed_pos_pmids = sorted(all_in_pool_pos_pmids - seed_pmid_set)
    paper_rec = (
        sum(1 for p in non_seed_pos_pmids if p in screened_pmids) / len(non_seed_pos_pmids)
        if non_seed_pos_pmids
        else float("nan")
    )

    # Trial-level post-seed recall overall & by subgroup
    non_seed_trials = [t for t in in_pool_trials if t["trial_id"] not in seed_trial_ids]
    trial_overall_rec = (
        sum(1 for t in non_seed_trials if t["found"]) / len(non_seed_trials)
        if non_seed_trials
        else float("nan")
    )

    group_all_trials: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for t in in_pool_trials:
        if t["subgroup"] is not None:
            group_all_trials[str(t["subgroup"])].append(t)

    trial_sub_recs_all: Dict[str, float] = {}
    trial_sub_recs_primary: Dict[str, float] = {}
    small_groups_total = 0
    small_groups_missed = 0

    for g, grp_trials in sorted(group_all_trials.items()):
        non_seed_g = [t for t in grp_trials if t["trial_id"] not in seed_trial_ids]
        if not non_seed_g:
            continue
        rec_g = sum(1 for t in non_seed_g if t["found"]) / len(non_seed_g)
        trial_sub_recs_all[g] = rec_g
        if len(grp_trials) >= min_trials_primary:
            trial_sub_recs_primary[g] = rec_g
        else:
            small_groups_total += 1
            if rec_g == 0.0:
                small_groups_missed += 1

    # Secondary synthesis & share-of-information diagnostics (all screened trials incl. seeds,
    # since a real rapid synthesis pools every included study that the reviewer read)
    quant_trials = [t for t in in_pool_trials if t["primary_outcome"] is not None]
    synthesis: Dict[str, Any] = {"available": False}
    if len(quant_trials) >= 2:
        full_effects = [float(t["primary_outcome"]["effect"]) for t in quant_trials]
        full_ses = [float(t["primary_outcome"]["se"]) for t in quant_trials]
        full_ma = dersimonian_laird(full_effects, full_ses)
        total_info_re = float(np.sum(full_ma.weights_re))

        found_mask = [bool(t["found"] or (t["trial_id"] in seed_trial_ids)) for t in quant_trials]
        found_info_re = float(np.sum(full_ma.weights_re[np.asarray(found_mask, dtype=bool)]))
        info_share_overall = found_info_re / total_info_re if total_info_re > 0 else float("nan")

        info_share_by_sub: Dict[str, float] = {}
        for g in sorted(group_all_trials):
            g_indices = [idx for idx, t in enumerate(quant_trials) if str(t["subgroup"]) == g]
            if g_indices:
                g_tot = float(np.sum(full_ma.weights_re[g_indices]))
                g_fnd = float(
                    np.sum([full_ma.weights_re[idx] for idx in g_indices if found_mask[idx]])
                )
                info_share_by_sub[g] = g_fnd / g_tot if g_tot > 0 else float("nan")

        found_quant = [t for t, m in zip(quant_trials, found_mask) if m]
        if found_quant:
            fnd_ma = dersimonian_laird(
                [float(t["primary_outcome"]["effect"]) for t in found_quant],
                [float(t["primary_outcome"]["se"]) for t in found_quant],
            )
            abs_err = abs(fnd_ma.pooled_re - full_ma.pooled_re)
            dir_flip = (fnd_ma.pooled_re * full_ma.pooled_re) < 0.0
            pooled_found = fnd_ma.pooled_re
            i2_found = fnd_ma.i2
        else:
            abs_err = float("nan")
            dir_flip = False
            pooled_found = float("nan")
            i2_found = float("nan")

        synthesis = {
            "available": True,
            "n_quant_trials_full": len(quant_trials),
            "n_quant_trials_found": len(found_quant),
            "pooled_re_full": full_ma.pooled_re,
            "pooled_re_found": pooled_found,
            "abs_effect_error": abs_err,
            "direction_flipped": bool(dir_flip),
            "tau2_full": full_ma.tau2,
            "i2_full": full_ma.i2,
            "i2_found": i2_found,
            "info_share_re_overall": info_share_overall,
            "info_share_re_by_subgroup": info_share_by_sub,
        }

    return {
        "review_id": review["review_id"],
        "axis": axis,
        "rate": float(rate),
        "k_screened": int(k),
        "n_pool": int(n_pool),
        "paper_rec": float(paper_rec),
        "trial_rec": float(trial_overall_rec),
        "trial_mean_sub_all": float(np.mean(list(trial_sub_recs_all.values()))) if trial_sub_recs_all else float("nan"),
        "trial_mean_sub_ge3": float(np.mean(list(trial_sub_recs_primary.values()))) if trial_sub_recs_primary else float("nan"),
        "trial_sub_recs": trial_sub_recs_all,
        "small_groups_total": int(small_groups_total),
        "small_groups_missed": int(small_groups_missed),
        "synthesis": synthesis,
    }


def evaluate_trial_utility_curves(
    review: Dict[str, Any],
    pool_pmids: Sequence[str],
    order: Sequence[int],
    seed_pmids: Sequence[str] = (),
    *,
    axis: str,
    k_max: int = 100,
    gamma: float = 0.5,
    alpha_ndcg: float = 0.5,
) -> Dict[str, float]:
    """Compute exact trial-deduplicated continuous rate-weighted curve metrics on [0, k_max].

    Generalizes Millard, Flach, & Higgins (2014) rAUC to unknown-budget paper screening
    evaluated on deduplicated clinical trials grouped by `axis`.
    Note: divides by full-pool achievable utility (coverage curve rather than budget-K
    ideal nDCG), and reports both all-strata and qualifying (>= min_trials_primary) curves:
      - `rAUC_trial`:          Uniform[0, k_max/N] integral of trial-level recall curve.
      - `rU_aNDCG_trial`:      Uniform[0, k_max/N] integral of trial-level alpha-nDCG (all strata, equal q*).
      - `rU_aNDCG_ge3_trial`:  Uniform[0, k_max/N] integral of trial-level alpha-nDCG (strata >= 3 trials).
      - `rU_aNDCG_k25_trial`:  Uniform[0, min(25, k_max)/N] integral of all-strata alpha-nDCG (K=1..25).
      - `rU_aNDCG_k25_100`:    Mean all-strata alpha-nDCG across steps K=25..k_max.
      - `rU_temp_trial`:       Uniform[0, k_max/N] integral of trial-level Holder rU_{q*, gamma}
                               with tempered target q*_g proportional to n_g^{0.5}.
      - `rU_eq_trial`:         Uniform[0, k_max/N] integral of trial-level Holder rU_{q*, gamma}
                               with equal-breadth target q*_g = 1 / m.
    """
    from evidence_aperture.metrics import RateDistribution

    n_pool = len(pool_pmids)
    if n_pool == 0:
        raise ValueError("pool_pmids cannot be empty.")

    order_arr = np.asarray(order, dtype=int)
    pmid_to_rank = {str(pool_pmids[int(idx)]): pos + 1 for pos, idx in enumerate(order_arr.tolist())}
    seed_pmid_set = {str(p) for p in seed_pmids}
    pool_set = {str(p) for p in pool_pmids}

    # Map each non-seed in-pool trial to its subgroup and earliest discovery paper step (1..N)
    groups: List[str] = []
    group_to_col: Dict[str, int] = {}
    trial_entries: List[Tuple[int, int]] = []  # (first_rank_1based, group_col)

    for tr in review["trials"]:
        tr_pmids = [str(p) for p in tr.get("pmids", []) if str(p) in pool_set]
        if not tr_pmids:
            continue
        if any(p in seed_pmid_set for p in tr_pmids):
            continue
        g = tr.get("subgroups", {}).get(axis)
        if g is None:
            continue
        g_str = str(g)
        if g_str not in group_to_col:
            group_to_col[g_str] = len(groups)
            groups.append(g_str)
        ranks = [pmid_to_rank[p] for p in tr_pmids if p in pmid_to_rank]
        # Always include every non-seed in-pool trial in n_g (even if absent from a truncated order prefix)
        first_rank = min(ranks) if ranks else (n_pool + 1)
        trial_entries.append((first_rank, group_to_col[g_str]))

    if not trial_entries or not groups:
        return {
            "k_max": float(min(n_pool, k_max)),
            "rAUC_trial": float("nan"),
            "rU_aNDCG_trial": float("nan"),
            "rU_aNDCG_ge3_trial": float("nan"),
            "rU_aNDCG_k25_trial": float("nan"),
            "rU_aNDCG_k25_100": float("nan"),
            "rU_temp_trial": float("nan"),
            "rU_eq_trial": float("nan"),
        }

    m_groups = len(groups)
    # Increment matrix at paper steps 0..N
    deltas = np.zeros((n_pool + 1, m_groups), dtype=float)
    n_g = np.zeros(m_groups, dtype=float)
    for first_rank, col in trial_entries:
        if 1 <= first_rank <= n_pool:
            deltas[first_rank, col] += 1.0
        n_g[col] += 1.0

    cum_x = np.cumsum(deltas, axis=0)  # shape (N+1, m_groups)
    tot_trials = float(n_g.sum())
    tpr_curve_tr = cum_x.sum(axis=1) / tot_trials

    # Equal target q* = 1/m
    q_eq = np.full(m_groups, 1.0 / m_groups, dtype=float)
    # Tempered target q*_g proportional to n_g^0.5
    q_temp = np.sqrt(n_g)
    q_temp = q_temp / q_temp.sum()

    # Alpha-nDCG trial curve (all strata, equal q*)
    ideal_andcg = 1.0 - np.power(1.0 - float(alpha_ndcg), n_g)
    gain_andcg = 1.0 - np.power(1.0 - float(alpha_ndcg), cum_x)
    andcg_per_g = gain_andcg / np.maximum(ideal_andcg, 1e-12)
    andcg_curve = andcg_per_g @ q_eq

    # Alpha-nDCG trial curve restricted to qualifying strata (>= 3 trials)
    ge3_mask = n_g >= 3.0
    if np.any(ge3_mask):
        q_ge3 = np.where(ge3_mask, 1.0 / float(ge3_mask.sum()), 0.0)
        andcg_ge3_curve = andcg_per_g @ q_ge3
    else:
        andcg_ge3_curve = andcg_curve

    # Holder rU_{q*, gamma} trial curves (tempered & equal)
    w_temp = np.power(q_temp, 1.0 - float(gamma))
    denom_temp = float(np.sum(w_temp * np.power(n_g, float(gamma))))
    u_temp_curve = (np.power(cum_x, float(gamma)) @ w_temp) / max(denom_temp, 1e-12)

    w_eq = np.power(q_eq, 1.0 - float(gamma))
    denom_eq = float(np.sum(w_eq * np.power(n_g, float(gamma))))
    u_eq_curve = (np.power(cum_x, float(gamma)) @ w_eq) / max(denom_eq, 1e-12)

    eff_k_max = min(n_pool, max(1, int(k_max)))
    r_max = eff_k_max / float(n_pool)
    dist = RateDistribution.uniform(r_max)

    eff_k25 = min(eff_k_max, 25)
    dist_k25 = RateDistribution.uniform(eff_k25 / float(n_pool))
    ru_k25 = float(dist_k25.integrate_curve(andcg_curve))
    ru_full = float(dist.integrate_curve(andcg_curve))
    if eff_k_max > eff_k25:
        ru_late = (ru_full * eff_k_max - ru_k25 * eff_k25) / float(eff_k_max - eff_k25)
    else:
        ru_late = ru_full

    return {
        "k_max": float(eff_k_max),
        "rAUC_trial": float(dist.integrate_curve(tpr_curve_tr)),
        "rU_aNDCG_trial": ru_full,
        "rU_aNDCG_ge3_trial": float(dist.integrate_curve(andcg_ge3_curve)),
        "rU_aNDCG_k25_trial": ru_k25,
        "rU_aNDCG_k25_100": float(ru_late),
        "rU_temp_trial": float(dist.integrate_curve(u_temp_curve)),
        "rU_eq_trial": float(dist.integrate_curve(u_eq_curve)),
    }


def evaluate_early_breadth(
    review: Dict[str, Any],
    pool_pmids: Sequence[str],
    order: Sequence[int],
    seed_pmids: Sequence[str] = (),
    *,
    axis: str,
    ks: Sequence[int] = (5, 10, 15, 20),
) -> Dict[str, Any]:
    """Compute Early Breadth: share of ALL published in-pool strata with >= 1 trial found.

    Averaged across tight cutoffs `ks` (default K = 5, 10, 15, 20), directly measuring
    whether a tight rapid-review cutoff or ~20-paper AI Deep Research context window sees
    at least one trial from every distinct clinical stratum (including 1-2 trial rare strata).
    """
    n_pool = len(pool_pmids)
    if n_pool == 0:
        raise ValueError("pool_pmids cannot be empty.")

    order_arr = np.asarray(order, dtype=int)
    pmid_to_rank = {str(pool_pmids[int(idx)]): pos + 1 for pos, idx in enumerate(order_arr.tolist())}
    seed_pmid_set = {str(p) for p in seed_pmids}
    pool_set = {str(p) for p in pool_pmids}

    strata_first_rank: Dict[str, int] = {}
    for tr in review["trials"]:
        tr_pmids = [str(p) for p in tr.get("pmids", []) if str(p) in pool_set]
        if not tr_pmids or any(p in seed_pmid_set for p in tr_pmids):
            continue
        g = tr.get("subgroups", {}).get(axis)
        if g is None:
            continue
        g_str = str(g)
        if g_str not in strata_first_rank:
            strata_first_rank[g_str] = n_pool + 1
        ranks = [pmid_to_rank[p] for p in tr_pmids if p in pmid_to_rank]
        if ranks:
            r_min = min(ranks)
            if r_min < strata_first_rank[g_str]:
                strata_first_rank[g_str] = r_min

    n_strata = len(strata_first_rank)
    by_k: Dict[int, float] = {}
    if n_strata == 0:
        for k in ks:
            by_k[int(k)] = float("nan")
        return {"early_breadth_mean": float("nan"), "by_k": by_k, "n_strata": 0}

    for k in ks:
        eff_k = min(n_pool, int(k))
        hit_cnt = sum(1 for r_min in strata_first_rank.values() if r_min <= eff_k)
        by_k[int(k)] = float(hit_cnt / n_strata)

    return {
        "early_breadth_mean": float(np.mean(list(by_k.values()))),
        "by_k": by_k,
        "n_strata": int(n_strata),
    }


def evaluate_protocol_decision(
    primary_diffs: Sequence[float],
    trial_recall_diffs: Sequence[float],
    *,
    vs_tt_gen_primary: Optional[Sequence[float]] = None,
    vs_tt_facets_primary: Optional[Sequence[float]] = None,
    vs_tt_gen_eb: Optional[Sequence[float]] = None,
    vs_tt_facets_eb: Optional[Sequence[float]] = None,
    go_min_gain: float = 0.05,
    recall_safeguard_floor: float = -0.05,
) -> Dict[str, Any]:
    """Evaluate the locked 3-outcome Go/No-Go rule and Turn-Taking recommendation clause.

    Three-outcome Primary rule (paired 95% t-CI across reviews, Aperture minus Stage-1):
      - `go`:                CI_lo > 0, mean >= +0.05 (+5 pts), and trial-recall CI_lo > -0.05.
      - `no_worthwhile_gain`: CI_hi < +0.05 (rules out a 5-point gain).
      - `inconclusive`:      anything else.

    Turn-Taking clause: recommend Aperture over plain turn-taking ONLY if Aperture beats
    BOTH `turn_taking_plus_gen` and `turn_taking_facets_only` with 95% CI_lo > 0 on either
    Primary (`AvgK Sub`) or Lead Secondary (`Early Breadth`); otherwise recommend turn-taking.
    """
    from scipy.stats import t as student_t

    def _ci(arr_in: Sequence[float]) -> Tuple[float, float, float]:
        arr = np.asarray(arr_in, dtype=float)
        mean = float(arr.mean()) if arr.size else float("nan")
        if arr.size < 2:
            return mean, mean, mean
        se = float(arr.std(ddof=1)) / np.sqrt(arr.size)
        tc = float(student_t.ppf(0.975, df=arr.size - 1))
        return mean, mean - tc * se, mean + tc * se

    p_m, p_lo, p_hi = _ci(primary_diffs)
    t_m, t_lo, t_hi = _ci(trial_recall_diffs)

    if p_lo > 0.0 and p_m >= float(go_min_gain) and t_lo > float(recall_safeguard_floor):
        outcome = "go"
    elif p_hi < float(go_min_gain):
        outcome = "no_worthwhile_gain"
    else:
        outcome = "inconclusive"

    beats_tt_primary = False
    if vs_tt_gen_primary is not None and vs_tt_facets_primary is not None:
        _, g_lo, _ = _ci(vs_tt_gen_primary)
        _, f_lo, _ = _ci(vs_tt_facets_primary)
        beats_tt_primary = bool(g_lo > 0.0 and f_lo > 0.0)

    beats_tt_eb = False
    if vs_tt_gen_eb is not None and vs_tt_facets_eb is not None:
        _, g_lo, _ = _ci(vs_tt_gen_eb)
        _, f_lo, _ = _ci(vs_tt_facets_eb)
        beats_tt_eb = bool(g_lo > 0.0 and f_lo > 0.0)

    recommend_over_turn_taking = bool(beats_tt_primary or beats_tt_eb)
    return {
        "outcome": outcome,
        "primary_ci": [round(p_m, 4), round(p_lo, 4), round(p_hi, 4)],
        "trial_recall_ci": [round(t_m, 4), round(t_lo, 4), round(t_hi, 4)],
        "beats_both_turn_taking_primary": beats_tt_primary,
        "beats_both_turn_taking_early_breadth": beats_tt_eb,
        "recommend_aperture_over_turn_taking": recommend_over_turn_taking,
    }


def load_benchmark_manifest(path: pathlib.Path) -> Dict[str, Any]:
    """Load a CC-BY benchmark manifest JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))
