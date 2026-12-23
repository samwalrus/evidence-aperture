"""Tier 1 benchmark loader for ASReview SYNERGY datasets with OpenAlex metadata facets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class SynergyReviewDataset:
    """Preprocessed SYNERGY dataset (or umbrella union) ready for screening & bias auditing."""

    name: str
    X_tfidf: sparse.csr_matrix
    y: np.ndarray
    facets_df: pd.DataFrame
    facet_matrix: np.ndarray
    facet_names: List[str]
    primary_subgroups: np.ndarray  # Ground-truth subgroup labels for evaluation
    primary_subgroup_name: str
    raw_df: pd.DataFrame


def _bucket_year(year_series: pd.Series) -> pd.Series:
    years = pd.to_numeric(year_series, errors="coerce")
    valid = years.dropna()
    if valid.size < 10 or valid.nunique() < 3:
        return pd.Series(["unknown"] * len(year_series), index=year_series.index)
    q1, q2 = np.quantile(valid, [0.33, 0.67])
    q1_i, q2_i = int(round(q1)), int(round(q2))
    if q1_i >= q2_i:
        q2_i = q1_i + 1

    def label(v: float) -> str:
        if pd.isna(v):
            return "unknown"
        if v <= q1_i:
            return f"<= {q1_i}"
        if v <= q2_i:
            return f"{q1_i + 1}-{q2_i}"
        return f"> {q2_i}"

    return years.apply(label)


def _bucket_abstract_length(abstracts: pd.Series) -> pd.Series:
    lengths = abstracts.fillna("").astype(str).str.split().str.len()

    def label(n_words: int) -> str:
        if n_words == 0:
            return "missing"
        if n_words < 150:
            return "short(<150w)"
        if n_words < 280:
            return "medium(150-279w)"
        return "long(>=280w)"

    return lengths.apply(label)


def _bucket_citations(cit_series: pd.Series) -> pd.Series:
    cits = pd.to_numeric(cit_series, errors="coerce").fillna(-1)

    def label(c: float) -> str:
        if c < 0:
            return "unknown"
        if c < 10:
            return "low(<10)"
        if c < 50:
            return "mid(10-49)"
        return "high(>=50)"

    return cits.apply(label)


def _extract_primary_concept(concepts_col: pd.Series, top_n: int = 5) -> pd.Series:
    """Extract top OpenAlex concept display name if present, collapsing rare ones into 'other'."""

    def first_concept(entry: object) -> str:
        if isinstance(entry, list) and len(entry) > 0:
            first = entry[0]
            if isinstance(first, dict) and "display_name" in first:
                return str(first["display_name"])
            return str(first)
        if isinstance(entry, str) and entry.strip():
            return entry.split("|")[0].strip()
        return "unknown"

    extracted = concepts_col.apply(first_concept)
    top_vals = set(extracted.value_counts().head(top_n).index.tolist())
    return extracted.apply(lambda v: v if v in top_vals else "other")


def _extract_country_group(authorships_col: pd.Series) -> pd.Series:
    """Coarse geographic bucket from OpenAlex authorships (US/UK/EU/Other/Unknown)."""
    europe = {
        "DE", "FR", "NL", "IT", "ES", "SE", "CH", "BE", "DK", "NO", "FI", "AT", "IE", "PT", "PL",
    }

    def first_region(entry: object) -> str:
        if not isinstance(entry, list):
            return "unknown"
        for auth in entry:
            if not isinstance(auth, dict):
                continue
            countries = auth.get("countries") or []
            if not countries:
                for inst in auth.get("institutions") or []:
                    if isinstance(inst, dict) and inst.get("country_code"):
                        countries = [inst["country_code"]]
                        break
            if countries:
                code = str(countries[0]).upper()
                if code == "US":
                    return "US"
                if code == "GB":
                    return "UK"
                if code in europe:
                    return "Europe_Other"
                return "Rest_of_World"
        return "unknown"

    return authorships_col.apply(first_region)


def extract_openalex_facets(df: pd.DataFrame) -> pd.DataFrame:
    """Build clean, external, non-circular bibliographic facets from a SYNERGY/OpenAlex DataFrame."""
    facets: Dict[str, pd.Series] = {}
    if "abstract" in df.columns:
        facets["abstract_len"] = _bucket_abstract_length(df["abstract"])
    if "publication_year" in df.columns:
        facets["pub_era"] = _bucket_year(df["publication_year"])
    if "cited_by_count" in df.columns:
        facets["citations"] = _bucket_citations(df["cited_by_count"])
    if "type" in df.columns:
        top_types = set(df["type"].fillna("unknown").astype(str).value_counts().head(3).index)
        facets["work_type"] = df["type"].fillna("unknown").astype(str).apply(
            lambda v: v if v in top_types else "other"
        )
    if "is_oa" in df.columns:
        facets["open_access"] = df["is_oa"].apply(
            lambda x: "OA" if x is True else ("closed" if x is False else "unknown")
        )
    elif "open_access" in df.columns:
        facets["open_access"] = df["open_access"].apply(
            lambda x: "OA" if (isinstance(x, dict) and x.get("is_oa")) else "closed_or_unknown"
        )
    if "language" in df.columns:
        lang = df["language"].fillna("unknown").astype(str).str.lower()
        facets["language"] = lang.apply(lambda v: "en" if v == "en" else ("unknown" if v == "unknown" else "non_en"))
    if "primary_topic_name" in df.columns:
        raw_topic = df["primary_topic_name"].fillna("unknown").astype(str)
        top_topics = set(raw_topic.value_counts().head(5).index.tolist())
        facets["primary_topic"] = raw_topic.apply(lambda v: v if v in top_topics else "other")
    elif "concepts" in df.columns:
        facets["primary_concept"] = _extract_primary_concept(df["concepts"], top_n=5)
    elif "primary_topic" in df.columns:
        facets["primary_topic"] = df["primary_topic"].apply(
            lambda x: str(x.get("display_name", "unknown")) if isinstance(x, dict) else "unknown"
        )
    if "primary_topic_field" in df.columns:
        raw_field = df["primary_topic_field"].fillna("unknown").astype(str)
        top_fields = set(raw_field.value_counts().head(4).index.tolist())
        facets["topic_field"] = raw_field.apply(lambda v: v if v in top_fields else "other")
    if "authorships" in df.columns:
        facets["region"] = _extract_country_group(df["authorships"])

    if not facets:
        facets["abstract_len"] = pd.Series(["unknown"] * len(df), index=df.index)
    return pd.DataFrame(facets, index=df.index)


def build_tfidf_features(df: pd.DataFrame, max_features: int = 10000) -> sparse.csr_matrix:
    """Standard title + abstract TF-IDF features matching ASReview baselines."""
    titles = df["title"].fillna("").astype(str) if "title" in df.columns else ""
    abstracts = df["abstract"].fillna("").astype(str) if "abstract" in df.columns else ""
    texts = (titles + " " + abstracts).tolist()
    vec = TfidfVectorizer(
        max_features=max_features,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    return vec.fit_transform(texts)


def _load_raw_synergy_df(
    dataset_name: str,
    data_dir: Optional[str] = None,
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load one SYNERGY dataset with extended OpenAlex metadata via `synergy-dataset`."""
    from pathlib import Path

    try:
        from synergy_dataset import Dataset, download_raw_subset
    except ImportError as exc:
        raise ImportError(
            "synergy-dataset is required for SYNERGY experiments. "
            "Install with: pip install -e '.[synergy]'"
        ) from exc

    resolved_path = Path(data_dir) if data_dir is not None else Path("data/synergy")
    resolved_path.mkdir(parents=True, exist_ok=True)
    # Locate dataset directory inside resolved_path (synergy-dataset puts datasets under synergy-dataset-v1.0/<name>)
    ds_candidates = list(resolved_path.glob(f"*/{dataset_name}")) + [resolved_path / dataset_name]
    existing_dir = next((p for p in ds_candidates if (p / "labels.csv").exists()), None)
    if existing_dir is None and auto_download:
        download_raw_subset(dataset_name, path=resolved_path)
        ds_candidates = list(resolved_path.glob(f"*/{dataset_name}")) + [resolved_path / dataset_name]
        existing_dir = next((p for p in ds_candidates if (p / "labels.csv").exists()), None)

    ds = Dataset(dataset_name, path=existing_dir) if existing_dir is not None else Dataset(dataset_name)
    # Request extended OpenAlex fields matching synergy-dataset v2.x WORK_EXTRACTORS
    extended_vars = [
        "title",
        "abstract",
        "publication_year",
        "cited_by_count",
        "type",
        "language",
        "is_oa",
        "primary_topic_name",
        "primary_topic_field",
        "authorships",
    ]
    try:
        df = ds.to_frame(vars=extended_vars)
    except Exception:
        try:
            df = ds.to_frame(vars="extended")
        except Exception:
            df = ds.to_frame()
    df = df.reset_index(drop=False)
    return df


def load_synergy_review(
    dataset_name: str,
    *,
    primary_facet: Optional[str] = None,
    max_features: int = 10000,
    data_dir: Optional[str] = None,
) -> SynergyReviewDataset:
    """Load a single SYNERGY dataset and construct TF-IDF features + external OpenAlex facets."""
    df = _load_raw_synergy_df(dataset_name, data_dir=data_dir)
    y = df["label_included"].fillna(0).astype(int).to_numpy()
    facets_df = extract_openalex_facets(df)
    X = build_tfidf_features(df, max_features=max_features)

    # Pick an informative non-degenerate primary subgroup facet for evaluation
    if primary_facet is not None and primary_facet in facets_df.columns:
        chosen_facet = primary_facet
    else:
        preferred = ["primary_topic", "primary_concept", "region", "pub_era", "abstract_len"]
        chosen_facet = next(
            (c for c in preferred if c in facets_df.columns and facets_df.loc[y == 1, c].nunique() >= 2),
            facets_df.columns[0],
        )

    dummies = pd.get_dummies(facets_df, prefix_sep="=", dtype=float)
    return SynergyReviewDataset(
        name=dataset_name,
        X_tfidf=X,
        y=y,
        facets_df=facets_df,
        facet_matrix=dummies.to_numpy(dtype=float),
        facet_names=list(dummies.columns),
        primary_subgroups=facets_df[chosen_facet].astype(str).to_numpy(),
        primary_subgroup_name=chosen_facet,
        raw_df=df,
    )


def build_umbrella_synergy_review(
    dataset_names: Sequence[str],
    *,
    max_records_per_review: Optional[int] = 1500,
    max_features: int = 10000,
    data_dir: Optional[str] = None,
    seed: int = 42,
) -> SynergyReviewDataset:
    """Construct an 'Umbrella Rapid Review' by merging multiple SYNERGY reviews.

    The original review identity acts as an exact, human-verified, non-circular ground-truth
    subtopic label—allowing blind-spot evaluation where review IDs are hidden from search.
    """
    rng = np.random.default_rng(seed)
    frames: List[pd.DataFrame] = []
    for ds_name in dataset_names:
        sub_df = _load_raw_synergy_df(ds_name, data_dir=data_dir)
        sub_df["source_review"] = ds_name
        if max_records_per_review is not None and len(sub_df) > max_records_per_review:
            # Stratified subsample preserving prevalence while keeping all positives if small
            pos = sub_df[sub_df["label_included"] == 1]
            neg = sub_df[sub_df["label_included"] == 0]
            n_neg_keep = max(1, max_records_per_review - len(pos))
            if len(neg) > n_neg_keep:
                neg_idx = rng.choice(neg.index.to_numpy(), size=n_neg_keep, replace=False)
                neg = neg.loc[neg_idx]
            sub_df = pd.concat([pos, neg], axis=0)
        frames.append(sub_df)

    combined = pd.concat(frames, axis=0, ignore_index=True)
    # Drop duplicate OpenAlex IDs if two reviews overlapped, keeping positive label if any
    id_col = "openalex_id" if "openalex_id" in combined.columns else None
    if id_col is not None:
        combined = (
            combined.sort_values("label_included", ascending=False)
            .drop_duplicates(subset=[id_col], keep="first")
            .reset_index(drop=True)
        )

    perm = rng.permutation(len(combined))
    combined = combined.iloc[perm].reset_index(drop=True)

    y = combined["label_included"].fillna(0).astype(int).to_numpy()
    facets_df = extract_openalex_facets(combined)
    X = build_tfidf_features(combined, max_features=max_features)
    dummies = pd.get_dummies(facets_df, prefix_sep="=", dtype=float)

    return SynergyReviewDataset(
        name="umbrella:" + "+".join(dataset_names),
        X_tfidf=X,
        y=y,
        facets_df=facets_df,
        facet_matrix=dummies.to_numpy(dtype=float),
        facet_names=list(dummies.columns),
        primary_subgroups=combined["source_review"].astype(str).to_numpy(),
        primary_subgroup_name="source_review",
        raw_df=combined,
    )
