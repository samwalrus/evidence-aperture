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

from dataclasses import dataclass
import hashlib
import pathlib
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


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


# ---------------------------------------------------------------------------
# Soft Transformer Wordification (inspired by Wordification & transformer_propositionalization)
# ---------------------------------------------------------------------------

_FACET_VERBALIZERS: Dict[str, str] = {
    "intervention_substance": "clinical intervention or drug therapy: {val}",
    "population_group": "patient population or clinical condition: {val}",
    "comparator_type": "control or comparator intervention: {val}",
    "care_setting": "healthcare setting or clinical facility: {val}",
    "region_income": "geographic region or economic setting: {val}",
    "study_design": "clinical study design: {val}",
    "reported_direction": "reported clinical outcome finding: {val}",
    "sample_size_bin": "clinical study sample size: {val}",
    "reporting_quality": "abstract reporting structure: {val}",
}

_VALUE_EXPANSIONS: Dict[str, str] = {
    "hic": "high income country developed healthcare system",
    "lmic": "low and middle income country developing resource limited setting",
    "mixed": "multinational mixed income countries",
    "rct": "randomized controlled clinical trial",
    "cluster_or_stepped_wedge": "cluster randomized or stepped wedge pragmatic trial",
    "prospective_cohort": "prospective observational cohort study",
    "retrospective_cohort": "retrospective observational cohort or registry study",
    "single_arm": "single arm uncontrolled observational study or case series",
    "protocol": "clinical trial study protocol ongoing",
    "review_editorial": "systematic review meta-analysis or editorial commentary",
    "preclinical": "preclinical animal murine or in vitro experiment",
    "niv": "noninvasive positive pressure ventilation BiPAP CPAP",
    "hfnc": "high flow nasal cannula oxygen therapy",
    "low_flow_oxygen": "conventional low flow nasal oxygen or Venturi mask",
    "usual_care": "usual standard clinical care",
    "none_single_arm": "no comparator single arm study",
    "active_drug": "active drug comparator head to head trial",
    "academic_tertiary": "academic university tertiary hospital medical center",
    "community_primary": "community primary care clinic general practice",
    "rural_district": "rural village district remote clinic dispensary",
    "icu_hospital": "intensive care unit critical care hospital ward",
    "registry_database": "administrative database or clinical registry",
    "outpatient_specialty": "outpatient specialty clinic",
    "small_lt100": "small trial fewer than 100 participants",
    "medium_100_399": "moderate trial 100 to 399 participants",
    "large_ge400": "large multicenter trial more than 400 participants",
    "benefit": "statistically significant clinical benefit and improvement",
    "null_or_mixed": "no significant difference null or mixed efficacy",
    "harm_or_safety_signal": "adverse events harm safety risk toxicity signal",
    "no_results": "no outcome results reported protocol only",
    "structured_consort": "structured CONSORT clinical trial abstract",
    "unstructured_standard": "standard narrative abstract",
    "sparse_short": "brief sparse short report abstract",
}


def verbalize_witem(attribute: str, value: str) -> str:
    """Turn an (attribute, value) witem into a concise PubMed-style biomedical query phrase.

    Intentionally avoids long shared facet prefixes (e.g. 'clinical intervention or drug: ...')
    which inflate pairwise Transformer cosine similarity between distinct drugs/populations.
    """
    if attribute.startswith("term_"):
        return attribute[len("term_") :].replace("_", " ")
    return _VALUE_EXPANSIONS.get(value, value.replace("_", " "))


@dataclass(frozen=True)
class SoftWitem:
    """A semantically consolidated Wordification item (`attribute::value`)."""

    witem_id: str
    attribute: str
    value: str
    aliases: Tuple[str, ...]
    phrase: str
    hard_support: int
    semantic_reliability: float  # in [0, 1], self-calibrated separation between hard hits & non-hits


@dataclass
class SoftWordificationTable:
    """Continuous Soft-Wordification representation of a document pool.

    Bridges unstructured abstracts, biomedical Transformer representations, and
    Subgroup Discovery / Evidence Aperture:
      - `memberships`: shape (N, C) float in [0, 1] soft membership of each paper in each witem.
      - `hard_df`: semantically consolidated & softly imputed categorical DataFrame so
        classical tabular tools (`pysubgroup.DSSD`, `BeamSearch`) can also consume it.
      - `doc_embeddings` / `witem_embeddings`: L2-normalized dense embeddings.
    """

    witems: List[SoftWitem]
    memberships: np.ndarray  # (N, C) in [0, 1]
    hard_df: pd.DataFrame
    doc_embeddings: np.ndarray  # (N, D)
    witem_embeddings: np.ndarray  # (C, D)
    encoder_name: str = "unknown"


class TfidfSvdEncoder:
    """Fast zero-download local TF-IDF + SVD encoder for offline unit tests and fast fallbacks."""

    name = "tfidf_svd"

    def __init__(self, n_components: int = 96, max_features: int = 5000):
        self.n_components = int(n_components)
        self.max_features = int(max_features)
        self._vec: Optional[TfidfVectorizer] = None
        self._svd: Optional[TruncatedSVD] = None

    def encode_documents(self, records: Sequence[dict], cache_key: Optional[str] = None) -> np.ndarray:
        texts = [
            f"{(r.get('title') or '').strip()}. {(r.get('abstract') or '').strip()}"
            for r in records
        ]
        self._vec = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_features=self.max_features,
            sublinear_tf=True,
        )
        X = self._vec.fit_transform(texts)
        dim = min(self.n_components, max(2, min(X.shape) - 1))
        if dim >= 2 and X.shape[1] > dim:
            self._svd = TruncatedSVD(n_components=dim, random_state=42)
            emb = self._svd.fit_transform(X)
        else:
            self._svd = None
            emb = X.toarray()
        return normalize(np.asarray(emb, dtype=np.float32))

    def encode_witems(self, phrases: Sequence[str]) -> np.ndarray:
        assert self._vec is not None, "Call encode_documents before encode_witems."
        X = self._vec.transform(list(phrases))
        emb = self._svd.transform(X) if self._svd is not None else X.toarray()
        return normalize(np.asarray(emb, dtype=np.float32))


class MedCPTBiEncoder:
    """NCBI MedCPT dual-encoder (Query-Encoder + Article-Encoder) for biomedical Soft Wordification.

    Uses `ncbi/MedCPT-Article-Encoder` for PubMed `[title, abstract]` pairs and
    `ncbi/MedCPT-Query-Encoder` for clinical witem verbalizations (CLS pooling per Jin et al., 2023),
    with optional local `.npz` disk caching so each review corpus is only embedded once.
    """

    name = "ncbi/MedCPT-BiEncoder"

    def __init__(
        self,
        *,
        hf_cache_dir: Optional[pathlib.Path] = None,
        embed_cache_dir: Optional[pathlib.Path] = None,
        device: str = "auto",
        batch_size: int = 64,
        local_files_only: bool = True,
    ):
        self.hf_cache_dir = pathlib.Path(hf_cache_dir) if hf_cache_dir is not None else None
        self.embed_cache_dir = pathlib.Path(embed_cache_dir) if embed_cache_dir is not None else None
        self.device_pref = device
        self.batch_size = int(batch_size)
        self.local_files_only = bool(local_files_only)
        self._art_tok = None
        self._art_mod = None
        self._qry_tok = None
        self._qry_mod = None
        self._device = None

    def _resolve_device(self):
        import torch

        if self._device is not None:
            return self._device
        if self.device_pref != "auto":
            self._device = torch.device(self.device_pref)
        elif torch.backends.mps.is_available():
            self._device = torch.device("mps")
        elif torch.cuda.is_available():
            self._device = torch.device("cuda")
        else:
            self._device = torch.device("cpu")
        return self._device

    def _load_article(self):
        if self._art_mod is not None:
            return
        import os
        from transformers import AutoModel, AutoTokenizer

        if self.hf_cache_dir is not None:
            os.environ["HF_HOME"] = str(self.hf_cache_dir)
        dev = self._resolve_device()
        kw: Dict[str, object] = {"local_files_only": self.local_files_only}
        if self.hf_cache_dir is not None:
            kw["cache_dir"] = str(self.hf_cache_dir / "hub")
        self._art_tok = AutoTokenizer.from_pretrained("ncbi/MedCPT-Article-Encoder", **kw)
        self._art_mod = AutoModel.from_pretrained("ncbi/MedCPT-Article-Encoder", **kw).to(dev)
        self._art_mod.eval()

    def _load_query(self):
        if self._qry_mod is not None:
            return
        import os
        from transformers import AutoModel, AutoTokenizer

        if self.hf_cache_dir is not None:
            os.environ["HF_HOME"] = str(self.hf_cache_dir)
        dev = self._resolve_device()
        kw: Dict[str, object] = {"local_files_only": self.local_files_only}
        if self.hf_cache_dir is not None:
            kw["cache_dir"] = str(self.hf_cache_dir / "hub")
        self._qry_tok = AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder", **kw)
        self._qry_mod = AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder", **kw).to(dev)
        self._qry_mod.eval()

    def encode_documents(self, records: Sequence[dict], cache_key: Optional[str] = None) -> np.ndarray:
        import torch

        cache_path = None
        if self.embed_cache_dir is not None and cache_key:
            self.embed_cache_dir.mkdir(parents=True, exist_ok=True)
            sig = hashlib.sha1(
                f"{cache_key}:{len(records)}:{records[0].get('title','') if records else ''}".encode("utf-8")
            ).hexdigest()[:12]
            cache_path = self.embed_cache_dir / f"medcpt_articles_{cache_key}_{sig}.npy"
            if cache_path.exists():
                arr = np.load(cache_path)
                if arr.shape[0] == len(records):
                    return arr.astype(np.float32)

        self._load_article()
        dev = self._resolve_device()
        pairs = [
            [(r.get("title") or "").strip(), (r.get("abstract") or "").strip()]
            for r in records
        ]
        chunks: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(pairs), self.batch_size):
                batch = pairs[i : i + self.batch_size]
                enc = self._art_tok(
                    batch,
                    truncation=True,
                    padding=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(dev)
                out = self._art_mod(**enc).last_hidden_state[:, 0, :]
                out = torch.nn.functional.normalize(out, p=2, dim=-1)
                chunks.append(out.detach().cpu().numpy().astype(np.float32))
        arr = np.vstack(chunks) if chunks else np.zeros((0, 768), dtype=np.float32)
        if cache_path is not None:
            np.save(cache_path, arr)
        return arr

    def encode_witems(self, phrases: Sequence[str]) -> np.ndarray:
        import torch

        if not phrases:
            return np.zeros((0, 768), dtype=np.float32)
        self._load_query()
        dev = self._resolve_device()
        chunks: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(phrases), self.batch_size):
                batch = list(phrases[i : i + self.batch_size])
                enc = self._qry_tok(
                    batch,
                    truncation=True,
                    padding=True,
                    max_length=64,
                    return_tensors="pt",
                ).to(dev)
                out = self._qry_mod(**enc).last_hidden_state[:, 0, :]
                out = torch.nn.functional.normalize(out, p=2, dim=-1)
                chunks.append(out.detach().cpu().numpy().astype(np.float32))
        return np.vstack(chunks)


def soft_transformer_wordify(
    records: Sequence[dict],
    df_hard: Optional[pd.DataFrame] = None,
    *,
    plausible_indices: Optional[Sequence[int]] = None,
    encoder: Optional[object] = None,
    cache_key: Optional[str] = None,
    include_tfidf_witems: bool = False,
    max_tfidf_witems: int = 35,
    min_hard_support: int = 2,
    synonym_cos_threshold: float = 0.86,
    soft_z_floor: float = 2.0,
    soft_z_scale: float = 1.25,
    soft_cap_untagged: float = 0.75,
    impute_hard_threshold: float = 0.50,
    ignore_values: Sequence[str] = ("unknown", "none", "n/a", "", "other", "0", "0.0", "false"),
) -> SoftWordificationTable:
    """Convert documents (+ optional hard clinical table) into a Soft Transformer Wordification table.

    Implements soft, semantic Wordification (inspired by Wordification & transformer_propositionalization):
      1. Extracts candidate clinical `attribute::value` witems from `df_hard` and/or TF-IDF concepts
         inside `plausible_indices`.
      2. Embeds all documents and witem verbalizations with a biomedical Transformer (`MedCPTBiEncoder`
         by default when provided, or `TfidfSvdEncoder` fallback).
      3. Semantically merges near-synonym witems within each facet (cosine >= `synonym_cos_threshold`),
         fixing string fragmentation (e.g. `omega_3` vs `omega_3_fatty_acids`, `obese_adults` vs
         `overweight_adults`).
      4. Computes continuous soft memberships M[d, c] in [0, 1] across ALL N papers — self-calibrating
         each witem's semantic reliability from how cleanly Transformer similarity separates explicit
         hard hits from non-hits (so semantic clinical concepts extend cleanly across all 3,000+ papers
         while non-semantic numeric bins do not hallucinate noisy soft memberships).
      5. Also emits a semantically merged & softly imputed `hard_df` so standard tabular algorithms
         (`pysubgroup.DSSD`, `BeamSearch`) can be evaluated directly on the Wordified table.
    """
    n = len(records)
    enc = encoder if encoder is not None else TfidfSvdEncoder()
    doc_emb = enc.encode_documents(records, cache_key=cache_key)
    ignore_set = {str(v).strip().lower() for v in ignore_values}

    # Construct base hard table (clinical, TF-IDF, or hybrid)
    frames: List[pd.DataFrame] = []
    if df_hard is not None and len(df_hard) == n:
        frames.append(df_hard.reset_index(drop=True))
    if df_hard is None or include_tfidf_witems:
        df_tf = propositionalize_tfidf_concepts(
            records,
            plausible_indices=plausible_indices,
            max_concepts=max_tfidf_witems,
            min_df=max(2, min_hard_support),
            max_df_frac=0.55,
        )
        # Drop structural columns if clinical table already covers reporting_quality
        if df_hard is not None:
            drop_cols = [c for c in ("struct_headings", "abstract_len_bin", "pub_year_bin") if c in df_tf.columns]
            df_tf = df_tf.drop(columns=drop_cols)
        frames.append(df_tf.reset_index(drop=True))
    base_df = pd.concat(frames, axis=1) if len(frames) > 1 else frames[0].copy()

    # Step 1: Collect raw candidate (attribute, value, hard_mask) items active inside plausible_indices
    plaus_mask = np.ones(n, dtype=bool)
    if plausible_indices is not None and len(plausible_indices) > 0:
        plaus_mask = np.zeros(n, dtype=bool)
        plaus_mask[np.asarray(plausible_indices, dtype=int)] = True

    raw_items: List[Tuple[str, str, np.ndarray, np.ndarray]] = []  # (attr, val, hard_mask, known_col_mask)
    for col in base_df.columns:
        ser = base_df[col]
        if pd.api.types.is_bool_dtype(ser) or (
            pd.api.types.is_numeric_dtype(ser) and set(ser.dropna().unique()).issubset({0, 1, 0.0, 1.0})
        ):
            hm = ser.fillna(0).to_numpy(dtype=float) > 0.5
            sup_p = int(np.logical_and(hm, plaus_mask).sum())
            if sup_p >= min_hard_support and sup_p <= int(0.85 * plaus_mask.sum()):
                known_m = np.ones(n, dtype=bool)
                raw_items.append((str(col), "1", hm, known_m))
        else:
            vals = ser.fillna("unknown").astype(str).str.strip().to_numpy()
            known_m = np.array([v.lower() not in ignore_set for v in vals], dtype=bool)
            uvals, counts = np.unique(vals[plaus_mask], return_counts=True)
            for v, cnt in sorted(zip(uvals, counts), key=lambda kv: -int(kv[1])):
                if str(v).lower() in ignore_set:
                    continue
                if int(cnt) < min_hard_support:
                    continue
                hm = vals == v
                raw_items.append((str(col), str(v), hm, known_m))

    if not raw_items:
        return SoftWordificationTable(
            witems=[],
            memberships=np.zeros((n, 0), dtype=np.float32),
            hard_df=base_df.copy(),
            doc_embeddings=doc_emb,
            witem_embeddings=np.zeros((0, doc_emb.shape[1]), dtype=np.float32),
            encoder_name=getattr(enc, "name", type(enc).__name__),
        )

    # Step 2: Embed candidate witem verbalizations & merge semantic synonyms within each facet
    raw_phrases = [verbalize_witem(a, v) for a, v, _, _ in raw_items]
    raw_emb = enc.encode_witems(raw_phrases)

    # Group by attribute; only semantically merge open free-text facets & TF-IDF terms
    # (closed canonical schemas like study_design / care_setting / region_income are kept distinct)
    open_merge_attrs = {"population_group", "intervention_substance", "comparator_type"}

    def _merge_bucket(attr: str) -> Optional[str]:
        if attr.startswith("term_"):
            return "__tfidf_terms__"
        if attr in open_merge_attrs:
            return attr
        return None

    # Sort descending by plausible hard support so canonical representative is most frequent
    order_raw = sorted(
        range(len(raw_items)),
        key=lambda i: -int(np.logical_and(raw_items[i][2], plaus_mask).sum()),
    )
    merged_groups: List[Dict[str, object]] = []
    bucket_to_gids: Dict[str, List[int]] = {}

    for i in order_raw:
        attr, val, hm, known_m = raw_items[i]
        bkt = _merge_bucket(attr)
        e_i = raw_emb[i]
        matched_gid = None
        best_sim = -1.0
        if bkt is not None:
            for gid in bucket_to_gids.get(bkt, []):
                g = merged_groups[gid]
                sim = float(np.dot(e_i, g["emb"]))
                if sim >= synonym_cos_threshold and sim > best_sim:
                    best_sim = sim
                    matched_gid = gid
        if matched_gid is not None:
            g = merged_groups[matched_gid]
            g["aliases"].append(val if attr == g["attr"] else f"{attr}={val}")
            g["hard_mask"] = np.logical_or(g["hard_mask"], hm)
            g["known_mask"] = np.logical_or(g["known_mask"], known_m)
            w_old = float(g["weight"])
            w_new = float(max(1, int(hm.sum())))
            vec = w_old * g["emb"] + w_new * e_i
            norm_v = float(np.linalg.norm(vec))
            g["emb"] = (vec / norm_v) if norm_v > 1e-9 else g["emb"]
            g["weight"] = w_old + w_new
        else:
            gid = len(merged_groups)
            merged_groups.append(
                {
                    "attr": attr,
                    "val": val,
                    "aliases": [val],
                    "phrase": raw_phrases[i],
                    "hard_mask": hm.copy(),
                    "known_mask": known_m.copy(),
                    "emb": e_i.copy(),
                    "weight": float(max(1, int(hm.sum()))),
                }
            )
            if bkt is not None:
                bucket_to_gids.setdefault(bkt, []).append(gid)

    # Step 3: Compute continuous soft memberships M[d, c] in [0, 1] with self-calibrated reliability
    n_c = len(merged_groups)
    w_embs = np.vstack([g["emb"] for g in merged_groups]).astype(np.float32)  # (C, D)
    sims = doc_emb @ w_embs.T  # (N, C) cosine similarity

    memberships = np.zeros((n, n_c), dtype=np.float32)
    witems: List[SoftWitem] = []

    for j, g in enumerate(merged_groups):
        hm: np.ndarray = g["hard_mask"]  # type: ignore[assignment]
        known_m: np.ndarray = g["known_mask"]  # type: ignore[assignment]
        s_col = sims[:, j].astype(float)
        mu = float(s_col.mean())
        sd = float(s_col.std())
        z_col = (s_col - mu) / max(sd, 1e-6)

        # Self-calibration: how cleanly does Transformer similarity separate explicit hard hits
        # from explicit non-hits (same facet known, different level) inside the corpus?
        non_hit_known = np.logical_and(known_m, ~hm)
        if int(hm.sum()) >= 2 and int(non_hit_known.sum()) >= 5:
            sep = float(z_col[hm].mean() - z_col[non_hit_known].mean())
            reliability = float(np.clip((sep - 0.25) / 0.90, 0.0, 1.0))
        else:
            # Pure zero-LLM TF-IDF witems or rare facets: moderate default reliability
            reliability = 0.65 if str(g["attr"]).startswith("term_") else 0.50

        # Smooth positive-tail soft affinity in [0, soft_cap_untagged]
        pos_excess = np.maximum(0.0, z_col - float(soft_z_floor))
        raw_soft = float(soft_cap_untagged) * (1.0 - np.exp(-pos_excess / max(float(soft_z_scale), 1e-6)))
        soft_scaled = reliability * raw_soft

        # Combine explicit hard tags with continuous Transformer soft memberships:
        # - Explicit hard hits -> 1.0
        # - Explicitly known OTHER level on same facet -> damped soft overlap (0.45 * soft_scaled)
        #   so multi-aspect abstracts still receive partial credit without overriding explicit labels
        # - Unknown / un-extracted records -> full calibrated soft_scaled in [0, soft_cap_untagged]
        col_m = np.where(
            hm,
            1.0,
            np.where(non_hit_known, 0.45 * soft_scaled, soft_scaled),
        )
        # Keep zero-LLM TF-IDF witems purely continuous with hard match = 1.0
        if str(g["attr"]).startswith("term_"):
            col_m = np.where(hm, 1.0, soft_scaled)
        memberships[:, j] = np.clip(col_m, 0.0, 1.0).astype(np.float32)

        attr_s = str(g["attr"])
        val_s = str(g["val"])
        witems.append(
            SoftWitem(
                witem_id=f"{attr_s}::{val_s}",
                attribute=attr_s,
                value=val_s,
                aliases=tuple(dict.fromkeys(str(a) for a in g["aliases"])),  # type: ignore[arg-type]
                phrase=str(g["phrase"]),
                hard_support=int(hm.sum()),
                semantic_reliability=round(reliability, 4),
            )
        )

    # Step 4: Build semantically merged & softly imputed `hard_df` (for tabular pysubgroup.DSSD!)
    hard_cols: Dict[str, object] = {}
    attr_to_cols: Dict[str, List[int]] = {}
    for j, w in enumerate(witems):
        attr_to_cols.setdefault(w.attribute, []).append(j)

    for attr, col_idxs in attr_to_cols.items():
        if attr.startswith("term_"):
            # Binary column: 1 if hard hit OR high-confidence Transformer soft match
            j = col_idxs[0]
            hard_cols[attr] = (memberships[:, j] >= impute_hard_threshold).astype(int)
        else:
            # Categorical column: assign canonical merged value where max membership >= threshold
            sub_m = memberships[:, col_idxs]  # (N, K_a)
            best_pos = np.argmax(sub_m, axis=1)
            best_val = sub_m[np.arange(n), best_pos]
            labels_out = []
            for row_i in range(n):
                if float(best_val[row_i]) >= float(impute_hard_threshold):
                    labels_out.append(witems[col_idxs[int(best_pos[row_i])]].value)
                else:
                    labels_out.append("unknown")
            hard_cols[attr] = labels_out

    hard_df = pd.DataFrame(hard_cols, index=range(n))
    return SoftWordificationTable(
        witems=witems,
        memberships=memberships,
        hard_df=hard_df,
        doc_embeddings=doc_emb,
        witem_embeddings=w_embs,
        encoder_name=getattr(enc, "name", type(enc).__name__),
    )

