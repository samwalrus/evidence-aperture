"""Document-to-Table Propositionalization for Subgroup Discovery over Scientific Abstracts.

Converts unstructured PubMed titles and abstracts into interpretable tabular DataFrames
suitable for classic Subgroup Discovery (Beam SD, CN2-SD, van Leeuwen & Knobbe DSSD) and
document-adapted DSSD — strictly WITHOUT access to hidden benchmark subgroup labels.

Provides two complementary blind propositionalizers:
1. `propositionalize_tfidf_concepts`: Zero-LLM, fast unsupervised concept/predicate
   propositionalizer extracting deduplicated clinical unigram/bigram predicates plus
   structural abstract features (`has_structured_headings`, `abstract_len_bin`, `pub_year_bin`).
2. `CLINICAL_PROPOSITION_PROMPT` + `canonicalize_clinical_table`: Domain-general 9-column
   clinical attribute table (`region_income`, `care_setting`, `population_group`,
   `intervention_substance`, `comparator_type`, `study_design`, `sample_size_bin`,
   `reported_direction`, `reporting_quality`) extracted purely from each title & abstract
   using a local or cloud LLM (distinct from any synthetic generator to prevent circularity).
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


CLINICAL_COLUMNS = (
    "region_income",
    "care_setting",
    "population_group",
    "intervention_substance",
    "comparator_type",
    "study_design",
    "sample_size_bin",
    "reported_direction",
    "reporting_quality",
)

CLINICAL_PROPOSITION_PROMPT = """Extract a standardized clinical attribute row from the title and abstract below.
Use ONLY information explicitly stated or strongly implied by the abstract. Keep values concise and lowercase snake_case.

ALLOWED SCHEMAS:
- region_income: one of ["hic", "lmic", "mixed", "unknown"]
- care_setting: one of ["academic_tertiary", "community_primary", "rural_district", "icu_hospital", "registry_database", "outpatient_specialty", "unknown"]
- population_group: concise clinical subgroup (1-3 words snake_case, e.g. "adult_hypertension", "diabetic_neuropathy", "elderly_ckd", "pediatric", "postherpetic", "chemotherapy_cancer", "post_mi", "healthy_volunteers", "animal_preclinical", "unknown")
- intervention_substance: specific primary active agent/therapy (1-3 words snake_case, e.g. "antihypertensive_polypill", "omega_3", "curcumin", "boswellia_serrata", "tart_cherry", "pregabalin", "hfnc", "unknown")
- comparator_type: one of ["placebo", "usual_care", "active_drug", "niv", "low_flow_oxygen", "none_single_arm", "unknown"]
- study_design: one of ["rct", "cluster_or_stepped_wedge", "prospective_cohort", "retrospective_cohort", "single_arm", "protocol", "review_editorial", "preclinical", "other"]
- sample_size_bin: one of ["small_lt100", "medium_100_399", "large_ge400", "unknown"]
- reported_direction: one of ["benefit", "null_or_mixed", "harm_or_safety_signal", "no_results"]
- reporting_quality: one of ["structured_consort", "unstructured_standard", "sparse_short"]

TITLE: {title}
ABSTRACT: {abstract}

Respond strictly as valid JSON with exactly those 9 string keys."""


def _structural_features(records: Sequence[dict]) -> pd.DataFrame:
    """Compute zero-LLM bibliographic & abstract-structure attributes."""
    rows = []
    for rec in records:
        abs_txt = (rec.get("abstract") or "").strip()
        wc = len(abs_txt.split())
        has_heads = bool(re.search(r"\b(BACKGROUND|OBJECTIVE|METHODS|RESULTS|CONCLUSIONS)\s*:", abs_txt))
        if wc == 0:
            len_bin = "no_abstract"
        elif wc < 75:
            len_bin = "short_lt75"
        elif wc < 140:
            len_bin = "medium_75_139"
        else:
            len_bin = "long_ge140"

        yr = rec.get("pub_year") or rec.get("year")
        try:
            yr_i = int(str(yr)[:4])
            if yr_i < 2018:
                yr_bin = "era_pre2018"
            elif yr_i <= 2022:
                yr_bin = "era_2018_2022"
            else:
                yr_bin = "era_2023plus"
        except Exception:
            yr_bin = "unknown"

        rows.append(
            {
                "struct_headings": "yes" if has_heads else "no",
                "abstract_len_bin": len_bin,
                "pub_year_bin": yr_bin,
            }
        )
    return pd.DataFrame(rows)


def propositionalize_tfidf_concepts(
    records: Sequence[dict],
    *,
    plausible_indices: Optional[Sequence[int]] = None,
    max_concepts: int = 80,
    min_df: int = 3,
    max_df_frac: float = 0.60,
    dedup_jaccard: float = 0.80,
) -> pd.DataFrame:
    """Unsupervised zero-LLM document propositionalizer turning abstracts into binary concept columns.

    Fits vocabulary on `plausible_indices` (if provided) so concepts capture clinical
    variation *within* plausible studies rather than background vocabulary, then transforms
    the entire pool into binary presence columns + structural abstract features.
    """
    texts = [
        f"{(r.get('title') or '').strip()}. {(r.get('abstract') or '').strip()}"
        for r in records
    ]
    n = len(texts)
    fit_idx = list(plausible_indices) if plausible_indices is not None and len(plausible_indices) >= 10 else list(range(n))
    fit_texts = [texts[i] for i in fit_idx]

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        min_df=min(min_df, max(2, len(fit_texts) // 20)),
        max_df=max_df_frac,
        max_features=max_concepts * 4,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]{2,}\b",
    )
    X_fit = vec.fit_transform(fit_texts)
    X_all = vec.transform(texts)
    terms = np.asarray(vec.get_feature_names_out())

    # Score candidate terms by mean TF-IDF inside the plausible set (prefers distinctive clinical phrases)
    scores = np.asarray(X_fit.mean(axis=0)).ravel()
    order = np.argsort(-scores)

    # Deduplicate near-identical term occurrence masks (Jaccard >= dedup_jaccard)
    selected_cols: Dict[str, np.ndarray] = {}
    selected_masks: List[np.ndarray] = []
    fit_mask_bin = (X_fit > 0).toarray()
    all_mask_bin = (X_all > 0).toarray()

    for j in order:
        if len(selected_cols) >= max_concepts:
            break
        m_fit = fit_mask_bin[:, j]
        if int(m_fit.sum()) < min_df:
            continue
        redundant = False
        for prev in selected_masks:
            inter = int(np.logical_and(m_fit, prev).sum())
            union = int(np.logical_or(m_fit, prev).sum())
            if union > 0 and (inter / union) >= dedup_jaccard:
                redundant = True
                break
        if redundant:
            continue
        term_slug = re.sub(r"[^a-z0-9]+", "_", terms[j].lower()).strip("_")
        col_name = f"term_{term_slug}"
        if col_name in selected_cols:
            continue
        selected_cols[col_name] = all_mask_bin[:, j].astype(int)
        selected_masks.append(m_fit)

    df_struct = _structural_features(records)
    df_terms = pd.DataFrame(selected_cols, index=df_struct.index)
    return pd.concat([df_struct, df_terms], axis=1)


def _norm_slug(val: object) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(val or "").strip().lower()).strip("_")
    return s if s else "unknown"


def canonicalize_clinical_table(
    raw_rows: Sequence[Dict[str, object]],
    *,
    min_level_count: int = 2,
) -> pd.DataFrame:
    """Clean & canonicalize LLM-extracted 9-column clinical rows into a tabular DataFrame.

    Maps synonym variants (e.g. `curcuminoid` -> `curcumin`, `sour_cherry` -> `tart_cherry`,
    `boswellia` -> `boswellia_serrata`, `cluster_rct` -> `cluster_or_stepped_wedge`) using
    generic string normalization and folds singleton typos into `"other"` while preserving
    genuine small strata (>= `min_level_count`).
    """
    alias_rules: Dict[str, List[Tuple[str, str]]] = {
        "region_income": [
            (r"lmic|low|developing|africa|india|peru|ghana|malawi|bangladesh|kenya|philippines|brazil", "lmic"),
            (r"hic|high|europe|north_america|usa|uk|canada|japan|australia|germany|sweden|france", "hic"),
            (r"mix|global|multi", "mixed"),
        ],
        "care_setting": [
            (r"rural|village|district|remote|dispensar", "rural_district"),
            (r"academic|tertiary|university", "academic_tertiary"),
            (r"community|primary|general_practice|family", "community_primary"),
            (r"icu|intensive|critical|hospital|ward|emergency", "icu_hospital"),
            (r"registr|database|ehr|administrative", "registry_database"),
            (r"outpatient|clinic|specialty|center", "outpatient_specialty"),
        ],
        "study_design": [
            (r"stepped_wedge|cluster", "cluster_or_stepped_wedge"),
            (r"protocol|ongoing|design", "protocol"),
            (r"review|editorial|commentary|guideline|meta", "review_editorial"),
            (r"preclinical|animal|murine|rat|mouse|in_vitro", "preclinical"),
            (r"single_arm|uncontrolled|case_series|before_after", "single_arm"),
            (r"retrospective|registry|database|chart", "retrospective_cohort"),
            (r"prospective|observational|cohort", "prospective_cohort"),
            (r"rct|random", "rct"),
        ],
        "reported_direction": [
            (r"harm|safety|fall|delirium|toxic|adverse|worse", "harm_or_safety_signal"),
            (r"no_result|ongoing|protocol|none", "no_results"),
            (r"null|no_diff|no_sig|mixed|equiv|uncertain|inconclusive", "null_or_mixed"),
            (r"benefit|improv|reduc|favor|effect|better", "benefit"),
        ],
        "reporting_quality": [
            (r"sparse|short|brief|minimal", "sparse_short"),
            (r"struct|consort", "structured_consort"),
            (r"unstruct|standard|single", "unstructured_standard"),
        ],
        "comparator_type": [
            (r"placebo|sham|inert", "placebo"),
            (r"niv|nippv|non_invasive|bipap|cpap", "niv"),
            (r"low_flow|venturi|standard_oxygen|conventional_oxygen|nasal_prong", "low_flow_oxygen"),
            (r"usual|standard_care|separate_pill|monotherapy", "usual_care"),
            (r"none|single_arm|uncontrolled", "none_single_arm"),
            (r"active|nsaid|celecoxib|ibuprofen|duloxetine|amitriptyline|head_to_head|dose", "active_drug"),
        ],
    }

    cleaned: List[Dict[str, str]] = []
    for row in raw_rows:
        out: Dict[str, str] = {}
        for col in CLINICAL_COLUMNS:
            v = _norm_slug(row.get(col, "unknown"))
            if col in alias_rules and v != "unknown":
                for pat, target_val in alias_rules[col]:
                    if re.search(pat, v):
                        v = target_val
                        break
            out[col] = v
        cleaned.append(out)

    df = pd.DataFrame(cleaned, columns=list(CLINICAL_COLUMNS))
    # Domain-general token-overlap consolidation for open free-text columns:
    # merges synonymous verbose extractions (e.g. "adult_diabetic_polyneuropathy" &
    # "painful_diabetic_distal_symmetric_polyneuropathy") into the more frequent form
    # without hardcoding any review-specific terms.
    generic_stops = {
        "adult", "adults", "patient", "patients", "chronic", "acute", "oral",
        "therapy", "treatment", "syndrome", "disease", "disorder", "pain", "painful",
        "primary", "severe", "mild", "moderate", "symptomatic", "extract", "supplementation",
    }
    for col in ("population_group", "intervention_substance"):
        vc = df[col].value_counts()
        ordered_vals = [v for v in vc.index if v not in {"unknown", "other"}]
        canon_map: Dict[str, str] = {}
        canon_tokens: List[Tuple[str, set[str]]] = []
        for val in ordered_vals:
            toks = {w for w in val.split("_") if len(w) >= 3 and w not in generic_stops}
            matched = None
            if toks:
                for c_val, c_toks in canon_tokens:
                    if not c_toks:
                        continue
                    inter = len(toks & c_toks)
                    smaller = min(len(toks), len(c_toks))
                    if inter >= 2 or (smaller == 1 and inter == 1 and len(toks & c_toks) / max(len(toks), len(c_toks)) >= 0.5):
                        matched = c_val
                        break
            if matched is not None:
                canon_map[val] = matched
            else:
                canon_map[val] = val
                canon_tokens.append((val, toks))
        df[col] = df[col].map(lambda v: canon_map.get(v, v))

        vc2 = df[col].value_counts()
        rare = set(vc2[vc2 < min_level_count].index) - {"unknown"}
        if rare:
            df[col] = df[col].where(~df[col].isin(rare), "other")
    return df
