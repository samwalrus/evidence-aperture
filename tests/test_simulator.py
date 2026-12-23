"""Unit tests for the synthetic Mona Lisa rapid review simulator and OpenAlex facet extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from evidence_aperture.simulator import generate_mona_lisa_corpus
from evidence_aperture.synergy import extract_openalex_facets


def test_mona_lisa_corpus_reproducible_and_well_formed() -> None:
    c1 = generate_mona_lisa_corpus(n_total=600, prevalence=0.05, seed=7)
    c2 = generate_mona_lisa_corpus(n_total=600, prevalence=0.05, seed=7)

    assert np.allclose(c1.embeddings, c2.embeddings)
    assert np.array_equal(c1.y, c2.y)
    assert c1.embeddings.shape == (600, 24)
    assert c1.subgroup_matrix.shape == (600, 4)
    # Every relevant study belongs to exactly 1 ground-truth subgroup; irrelevant to 0
    assert np.allclose(c1.subgroup_matrix.sum(axis=1), c1.y)
    # Effect sizes defined iff relevant
    assert np.all(~np.isnan(c1.effect_sizes[c1.y == 1]))
    assert np.all(np.isnan(c1.effect_sizes[c1.y == 0]))
    # Held-out clinical outcome polarity is NOT in observed propositions
    assert "outcome_polarity" not in c1.observed_propositions.columns
    assert "outcome_polarity" in c1.held_out_facets.columns


def test_extract_openalex_facets_handles_nested_and_missing_fields() -> None:
    df = pd.DataFrame(
        {
            "title": ["Study A", "Study B", "Study C", "Study D"] * 3,
            "abstract": ["word " * 50, "word " * 200, "word " * 320, None] * 3,
            "publication_year": [2010, 2016, 2022, np.nan] * 3,
            "cited_by_count": [2, 25, 120, None] * 3,
            "open_access": [{"is_oa": True}, {"is_oa": False}, None, {"is_oa": True}] * 3,
            "concepts": [
                [{"display_name": "Medicine"}],
                [{"display_name": "Epidemiology"}],
                [],
                None,
            ]
            * 3,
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
    expected_cols = {"abstract_len", "pub_era", "citations", "open_access", "primary_concept", "region"}
    assert expected_cols.issubset(set(facets.columns))
    assert set(facets["region"].unique()) == {"US", "UK", "Rest_of_World", "unknown"}
    assert "missing" in set(facets["abstract_len"].unique())
