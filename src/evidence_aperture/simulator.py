"""Synthetic 'Mona Lisa' rapid review corpus simulator with unbalanced subgroups and selection bias."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SubgroupSpec:
    """Configuration for one ground-truth relevant evidence subgroup."""

    name: str
    proportion: float  # Share of relevant studies belonging to this subgroup
    signal_strength: float  # Separability from irrelevant background (models reporting clarity)
    effect_mean: float  # True mean study effect size (e.g., log-OR or SMD)
    effect_std: float = 0.15
    rob_low_prob: float = 0.7  # Probability of Low Risk of Bias
    setting: str = "HIC"
    design: str = "RCT"
    outcome_polarity: str = "positive"  # Held-out / clinical outcome direction


@dataclass
class SyntheticCorpus:
    """Container for a simulated rapid-review pool with ground-truth subgroups and propositions."""

    embeddings: np.ndarray  # (N, d) dense feature representation
    y: np.ndarray  # (N,) binary relevance labels (0/1)
    subgroup_labels: np.ndarray  # (N,) ground-truth subgroup name ("irrelevant" for y=0)
    subgroup_names: List[str]  # Ordered names of relevant subgroups
    subgroup_matrix: np.ndarray  # (N, m) one-hot ground-truth relevant subgroup membership
    observed_propositions: pd.DataFrame  # Interpretable facets visible to search/audit
    observed_prop_matrix: np.ndarray  # (N, p) one-hot encoded observed propositions
    observed_prop_names: List[str]
    held_out_facets: pd.DataFrame  # Ground-truth attributes hidden from the search algorithm
    effect_sizes: np.ndarray  # (N,) study-level effect size (NaN for irrelevant studies)
    true_pooled_effect: float
    true_subgroup_effects: Dict[str, float]


def default_mona_lisa_specs() -> List[SubgroupSpec]:
    """Four unbalanced evidence subgroups capturing dominant, secondary, conflicting, and elusive evidence."""
    return [
        SubgroupSpec(
            name="dominant_hic_rct",
            proportion=0.60,
            signal_strength=2.6,
            effect_mean=0.45,
            effect_std=0.12,
            rob_low_prob=0.85,
            setting="HIC",
            design="RCT",
            outcome_polarity="positive",
        ),
        SubgroupSpec(
            name="secondary_cohort",
            proportion=0.22,
            signal_strength=1.9,
            effect_mean=0.25,
            effect_std=0.18,
            rob_low_prob=0.45,
            setting="HIC",
            design="Observational",
            outcome_polarity="positive",
        ),
        SubgroupSpec(
            name="minority_lmic_conflicting",
            proportion=0.12,
            signal_strength=1.4,
            effect_mean=-0.10,
            effect_std=0.20,
            rob_low_prob=0.55,
            setting="LMIC",
            design="RCT",
            outcome_polarity="null_or_harm",
        ),
        SubgroupSpec(
            name="elusive_poorly_reported",
            proportion=0.06,
            signal_strength=0.95,
            effect_mean=-0.25,
            effect_std=0.22,
            rob_low_prob=0.20,
            setting="LMIC",
            design="CaseSeries",
            outcome_polarity="null_or_harm",
        ),
    ]


def generate_mona_lisa_corpus(
    n_total: int = 3000,
    prevalence: float = 0.04,
    n_dims: int = 24,
    specs: Optional[Sequence[SubgroupSpec]] = None,
    proposition_noise: float = 0.08,
    seed: int = 42,
) -> SyntheticCorpus:
    """Generate a synthetic rapid-review screening pool with unbalanced, multi-cluster relevant evidence.

    Models three real-world phenomena:
    1. Extreme class imbalance (~2-5% relevant).
    2. Semantic cluster separation: distinct subgroups occupy distinct directions in embedding space,
       so greedy relevance models seeded in the dominant cluster starve minority/elusive subgroups.
    3. Reporting-quality / collider selection bias (Spiero et al., 2025; Millard et al., 2023):
       well-reported dominant positive studies have stronger textual signal than conflicting/elusive ones.
    """
    rng = np.random.default_rng(seed)
    group_specs = list(specs) if specs is not None else default_mona_lisa_specs()
    props = np.array([g.proportion for g in group_specs], dtype=float)
    props = props / props.sum()
    n_groups = len(group_specs)
    if n_dims < n_groups + 4:
        raise ValueError(f"n_dims ({n_dims}) must be at least n_groups + 4 ({n_groups + 4})")

    n_rel = max(n_groups * 2, int(round(n_total * prevalence)))
    # Allocate exact positive counts across subgroups (guarantee >= 1 per subgroup)
    raw_counts = np.maximum(1, np.round(props * n_rel).astype(int))
    diff = n_rel - int(raw_counts.sum())
    raw_counts[0] = max(1, raw_counts[0] + diff)
    n_rel = int(raw_counts.sum())
    n_irrel = n_total - n_rel

    # Construct orthogonal semantic axes: 1 shared topic axis + 1 distinct axis per subgroup
    basis, _ = np.linalg.qr(rng.normal(size=(n_dims, n_groups + 1)))
    shared_axis = basis[:, 0]
    group_axes = basis[:, 1 : n_groups + 1]

    # Background irrelevant documents occupy multiple topical distractors (some near the dominant cluster!)
    n_distractors = 6
    distractor_centers = rng.normal(scale=0.6, size=(n_distractors, n_dims))
    distractor_ids = rng.integers(0, n_distractors, size=n_irrel)
    X_irrel = distractor_centers[distractor_ids] + rng.normal(scale=1.0, size=(n_irrel, n_dims))

    X_rel_parts: List[np.ndarray] = []
    rel_group_names: List[str] = []
    rel_effects: List[np.ndarray] = []
    rel_obs_rows: List[Dict[str, str]] = []
    rel_hidden_rows: List[Dict[str, str]] = []

    all_settings = sorted({g.setting for g in group_specs})
    all_designs = sorted({g.design for g in group_specs})
    rob_levels = ["Low", "High_Unclear"]

    for idx, (spec, count) in enumerate(zip(group_specs, raw_counts)):
        # Dominant subgroup aligns well with shared axis + its own axis; elusive subgroup is weaker/noisier
        direction = 0.55 * shared_axis + 0.83 * group_axes[:, idx]
        direction = direction / np.linalg.norm(direction)
        center = spec.signal_strength * direction
        X_g = center[None, :] + rng.normal(scale=1.0, size=(int(count), n_dims))
        X_rel_parts.append(X_g)
        rel_group_names.extend([spec.name] * int(count))

        eff = rng.normal(loc=spec.effect_mean, scale=spec.effect_std, size=int(count))
        rel_effects.append(eff)

        for _ in range(int(count)):
            # Noisy extracted propositions (simulating imperfect transformer propositionalization)
            setting = (
                spec.setting
                if rng.random() > proposition_noise
                else str(rng.choice(all_settings))
            )
            design = (
                spec.design
                if rng.random() > proposition_noise
                else str(rng.choice(all_designs))
            )
            rob = "Low" if rng.random() < spec.rob_low_prob else "High_Unclear"
            reporting = "Structured" if spec.signal_strength >= 1.8 else "Sparse"
            rel_obs_rows.append(
                {
                    "setting": setting,
                    "design": design,
                    "rob": rob,
                    "reporting": reporting,
                }
            )
            rel_hidden_rows.append(
                {
                    "ground_truth_subgroup": spec.name,
                    "outcome_polarity": spec.outcome_polarity,
                }
            )

    # Irrelevant records also have observed metadata propositions (mostly noisy background mix)
    irrel_obs_rows = [
        {
            "setting": str(rng.choice(all_settings, p=[0.75, 0.25] if len(all_settings) == 2 else None)),
            "design": str(rng.choice(all_designs)),
            "rob": str(rng.choice(rob_levels)),
            "reporting": str(rng.choice(["Structured", "Sparse"], p=[0.65, 0.35])),
        }
        for _ in range(n_irrel)
    ]
    irrel_hidden_rows = [
        {"ground_truth_subgroup": "irrelevant", "outcome_polarity": "irrelevant"}
        for _ in range(n_irrel)
    ]

    X_all = np.vstack([np.vstack(X_rel_parts), X_irrel])
    # L2-normalize embeddings so cosine geometry behaves like text embeddings
    norms = np.linalg.norm(X_all, axis=1, keepdims=True)
    X_all = X_all / np.maximum(norms, 1e-12)

    y_all = np.concatenate([np.ones(n_rel, dtype=int), np.zeros(n_irrel, dtype=int)])
    subgroup_all = np.array(rel_group_names + ["irrelevant"] * n_irrel, dtype=object)
    effects_all = np.concatenate([np.concatenate(rel_effects), np.full(n_irrel, np.nan)])
    obs_df_all = pd.DataFrame(rel_obs_rows + irrel_obs_rows)
    hidden_df_all = pd.DataFrame(rel_hidden_rows + irrel_hidden_rows)

    # Shuffle corpus deterministically
    perm = rng.permutation(n_total)
    X_all = X_all[perm]
    y_all = y_all[perm]
    subgroup_all = subgroup_all[perm]
    effects_all = effects_all[perm]
    obs_df_all = obs_df_all.iloc[perm].reset_index(drop=True)
    hidden_df_all = hidden_df_all.iloc[perm].reset_index(drop=True)

    # Ground-truth relevant subgroup matrix (N, m) — zeros for irrelevant items
    ordered_names = [g.name for g in group_specs]
    name_to_idx = {name: i for i, name in enumerate(ordered_names)}
    sub_mat = np.zeros((n_total, n_groups), dtype=float)
    for row_idx, g_name in enumerate(subgroup_all):
        if g_name in name_to_idx:
            sub_mat[row_idx, name_to_idx[g_name]] = 1.0

    # Observed proposition matrix (one-hot across all observed facet values)
    prop_dummies = pd.get_dummies(obs_df_all, prefix_sep="=", dtype=float)
    obs_prop_mat = prop_dummies.to_numpy(dtype=float)
    obs_prop_names = list(prop_dummies.columns)

    rel_mask = y_all == 1
    true_pooled = float(np.mean(effects_all[rel_mask]))
    true_sub_effects = {
        name: float(np.mean(effects_all[subgroup_all == name]))
        for name in ordered_names
    }

    return SyntheticCorpus(
        embeddings=X_all,
        y=y_all,
        subgroup_labels=subgroup_all,
        subgroup_names=ordered_names,
        subgroup_matrix=sub_mat,
        observed_propositions=obs_df_all,
        observed_prop_matrix=obs_prop_mat,
        observed_prop_names=obs_prop_names,
        held_out_facets=hidden_df_all,
        effect_sizes=effects_all,
        true_pooled_effect=true_pooled,
        true_subgroup_effects=true_sub_effects,
    )
