"""Unit tests for the non-leaky synthetic Mona Lisa simulator and OpenAlex facet extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from evidence_aperture.simulator import generate_mona_lisa_corpus
from evidence_aperture.synergy import extract_openalex_facets


def test_mona_lisa_corpus_reproducible_and_non_leaky() -> None:
    c1 = generate_mona_lisa_corpus(n_total=1500, prevalence=0.08, seed=7)
    c2 = generate_mona_lisa_corpus(n_total=1500, prevalence=0.08, seed=7)

    assert np.allclose(c1.embeddings, c2.embeddings)
    assert np.array_equal(c1.y, c2.y)
    assert c1.embeddings.shape == (1500, 24)
    assert c1.subgroup_matrix.shape == (1500, 4)
    assert np.allclose(c1.subgroup_matrix.sum(axis=1), c1.y)
    assert np.all(~np.isnan(c1.effect_sizes[c1.y == 1]))
    assert np.all(np.isnan(c1.effect_sizes[c1.y == 0]))
    assert "outcome_polarity" not in c1.observed_propositions.columns
    assert "outcome_polarity" in c1.held_out_facets.columns

    # Anti-leakage check: reporting structure must NOT deterministically predict held-out outcome_polarity
    rel = c1.y == 1
    ct = pd.crosstab(
        c1.observed_propositions.loc[rel, "reporting"],
        c1.held_out_facets.loc[rel, "outcome_polarity"],
    )
    assert (ct > 0).all().all(), f"Deterministic reporting/polarity leak detected:\n{ct}"


def test_extract_openalex_facets_handles_nested_and_missing_fields() -> None:
    df = pd.DataFrame(
        {
            "title": ["Study A", "Study B", "Study C", "Study D"] * 3,
            "abstract": ["word " * 50, "word " * 200, "word " * 320, None] * 3,
            "publication_year": [2010, 2016, 2022, np.nan] * 3,
            "cited_by_count": [2, 25, 120, None] * 3,
            "is_oa": [True, False, None, True] * 3,
            "language": ["en", "de", "en", None] * 3,
            "primary_topic_name": ["Medicine", "Epidemiology", None, "Medicine"] * 3,
            "authorships": [
                [{"countries": ["US"]}],
                [{"countries": ["GB"]}],
                [{"institutions": [{"country_code": "BR"}]}],
                [],
            ]
            * 3,
        }
    )
    facets = extract_openalex_facets(df)
    expected_cols = {"abstract_len", "pub_era", "citations", "open_access", "language", "primary_topic", "region"}
    assert expected_cols.issubset(set(facets.columns))
    assert set(facets["region"].unique()) == {"US", "UK", "Rest_of_World", "unknown"}
    assert "missing" in set(facets["abstract_len"].unique())
