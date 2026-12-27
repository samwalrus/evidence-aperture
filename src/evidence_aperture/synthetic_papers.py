"""Causal Attribute-Seed Simulator for Realistic Rapid-Review Title/Abstract Corpora.

Generates structured study cards from explicit clinical DAGs (known hidden subgroups,
known meta-analytic effects and variances, controlled abstract reporting quality,
hard near-miss PICOS distractors, and irrelevant surface clusters), ready to be
rendered into natural PubMed-style titles and abstracts by a local LLM (e.g., MLX
Qwen2.5 / Llama / Gemma or Ollama) or a deterministic template fallback for fast CI.

Design principles:
1. Concrete clinical details, never raw subgroup labels: each study card specifies
   concrete hospitals/countries, drug formulations, patient ages/comorbidities, sample
   sizes, and realistic result figures so a renderer writes natural medical prose
   without leaking schema tags.
2. Hard near-miss distractors: pools include realistic wrong-comparator trials,
   single-arm studies, ongoing protocols, narrative reviews/commentaries, and
   preclinical/wrong-population hits alongside broader topical background papers.
3. Drop-in schema compatibility with `benchmarks/ccby_v1/`: exports `manifest.json`,
   `pools/<review_id>.pmids.txt.gz`, `records/<review_id>.records.json.gz` (openly
   shareable synthetic text), and `seeds/<review_id>.seeds.json.gz` (full causal DGP).
"""

from __future__ import annotations

import datetime
import gzip
import json
import math
import pathlib
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from evidence_aperture.benchmark import save_pool_pmids, validate_review_record


FORBIDDEN_LEAK_TOKENS = (
    "academic_hic",
    "community_hic",
    "urban_lmic",
    "rural_lmic_sparse",
    "omega3_epadh",
    "curcumin_bioavail",
    "boswellia_extract",
    "tart_cherry_polyphenol",
    "diabetic_neuropathy_adult",
    "postherpetic_neuralgia",
    "chemotherapy_induced",
    "elderly_ckd_frailty",
    "pediatric_rare_neuropathy",
    "multicenter_rct",
    "prospective_observational",
    "retrospective_registry",
    "pragmatic_stepped_wedge",
    "hard_negative",
    "background_noise",
    "ground_truth",
    "synthetic_paper",
    "distractor",
    "salience_bias",
    "hidden_subgroup",
    "ineligible cohort",
    "does not satisfy",
    "eligibility criteria",
    "observational benchmark",
)

# Realistic but fictional surname pools (zero real-trial memorization risk)
_SURNAMES_GLOBAL = [
    "Kowalski", "Lindqvist", "Bramwell", "Sorensen", "Castellanos", "Hargreaves",
    "Vandenberg", "Pellegrini", "Mackenzie", "Halvorsen", "Bouchard", "Albrecht",
    "Nieminen", "Keller", "Delgado", "Ferraz", "Takahashi", "Kurosawa", "Sato",
    "Whitaker", "Callaghan", "Okafor", "Mensah", "Diallo", "Boateng", "Chatterjee",
    "Subramanian", "Banerjee", "Mendoza", "Quispe", "Reyes", "Bautista", "El-Sayed",
    "Mansour", "Farouk", "Chikwanda", "Moyo", "Karanja", "Ndiaye", "Suleiman",
    "Wijaya", "Santoso", "Nguyen", "Tran", "Kwon", "Park", "Novak", "Horvat",
]

_JOURNALS_BY_TIER = {
    "high_impact": [
        "Journal of Clinical Medicine Research",
        "International Journal of Internal Medicine",
        "European Clinical Trials Journal",
        "Annals of Therapeutic Medicine",
    ],
    "specialty": [
        "Journal of Applied Clinical Therapeutics",
        "Clinical Practice and Outcomes",
        "Contemporary Clinical Trials Archive",
        "Translational Care Quarterly",
    ],
    "regional": [
        "Regional Health & Primary Care Review",
        "Global Community Medicine Bulletin",
        "Tropical and District Health Journal",
        "Open Clinical Reports International",
    ],
}

_SURFACE_NOISE_TAGS = [
    "telehealth_followup",
    "biomarker_substudy",
    "electronic_adherence_cap",
    "standard_clinic_visit",
]


@dataclass
class StudySeed:
    """Complete causal attribute card for a single simulated bibliographic record."""

    pmid: str
    review_id: str
    record_role: str  # "relevant" | "hard_negative" | "background"
    hard_negative_type: Optional[str]
    trial_id: Optional[str]
    true_subgroup: Optional[str]
    clinical_setting: str
    population_detail: str
    intervention_detail: str
    comparator_detail: str
    design_detail: str
    outcome_detail: str
    effect_measure: Optional[str]  # "md" | "log_rr" | None
    true_effect: Optional[float]
    true_se: Optional[float]
    n_participants: Optional[int]
    safety_note: str
    reporting_style: str  # "structured_consort" | "unstructured_standard" | "sparse_short"
    pub_year: int
    journal: str
    journal_tier: str
    funding_source: str
    surface_distractor: str
    first_author: str
    trial_acronym: Optional[str]


def _word_count_bounds(reporting_style: str) -> Tuple[int, int]:
    if reporting_style == "structured_consort":
        return (130, 320)
    if reporting_style == "unstructured_standard":
        return (80, 240)
    if reporting_style == "sparse_short":
        return (30, 120)
    return (50, 300)


def validate_rendered_record(
    title: str,
    abstract: str,
    seed: StudySeed,
) -> List[str]:
    """Validate that a rendered synthetic title/abstract is clean and leak-free."""
    errs: List[str] = []
    t = (title or "").strip()
    a = (abstract or "").strip()
    if len(t) < 15:
        errs.append("title_too_short")
    if len(t) > 350:
        errs.append("title_too_long")
    words = len(a.split())
    lo, hi = _word_count_bounds(seed.reporting_style)
    if words < max(20, lo - 15):
        errs.append(f"abstract_too_short({words}<{lo - 15})")
    if words > hi + 80:
        errs.append(f"abstract_too_long({words}>{hi + 80})")
    joined_low = f"{t} {a}".lower()
    for tok in FORBIDDEN_LEAK_TOKENS:
        if tok in joined_low:
            errs.append(f"leaked_token:{tok}")
    if re.search(r"\b(as an ai|fictional|simulated study|placeholder)\b", joined_low):
        errs.append("meta_ai_leak")
    return errs


def build_render_prompt(seed: StudySeed, scenario_topic: str) -> str:
    """Build a natural-prose LLM prompt from one StudySeed without leaking schema labels."""
    if seed.reporting_style == "structured_consort":
        style_instr = (
            "Write a crisp, well-structured clinical abstract (~180-230 words) using standard "
            "PubMed headings: BACKGROUND:, METHODS:, RESULTS:, CONCLUSIONS:. Report sample size, "
            "study design, intervention/comparator, and exact numerical primary result."
        )
    elif seed.reporting_style == "unstructured_standard":
        style_instr = (
            "Write a single-paragraph unstructured medical abstract (~120-165 words) without "
            "section headings. Keep clinical details natural and concise."
        )
    else:
        style_instr = (
            "Write a brief, sparse unstructured abstract (~50-85 words) in modest non-native "
            "clinical English with abbreviated methods and minimal formatting (no headings). "
            "Still mention the actual setting, intervention, and main clinical direction."
        )

    if seed.effect_measure == "md" and seed.true_effect is not None and seed.true_se is not None:
        ci_lo = seed.true_effect - 1.96 * seed.true_se
        ci_hi = seed.true_effect + 1.96 * seed.true_se
        result_line = (
            f"Observed primary result: mean difference {seed.true_effect:+.2f} "
            f"(95% CI {ci_lo:+.2f} to {ci_hi:+.2f}) in N={seed.n_participants} participants."
        )
    elif seed.effect_measure == "log_rr" and seed.true_effect is not None and seed.true_se is not None:
        rr = math.exp(seed.true_effect)
        ci_lo = math.exp(seed.true_effect - 1.96 * seed.true_se)
        ci_hi = math.exp(seed.true_effect + 1.96 * seed.true_se)
        result_line = (
            f"Observed primary result: risk ratio {rr:.2f} "
            f"(95% CI {ci_lo:.2f} to {ci_hi:.2f}) in N={seed.n_participants} participants."
        )
    else:
        result_line = (
            f"Study size / scope: N={seed.n_participants} (or descriptive/protocol scope; "
            "report qualitative or non-comparative findings appropriate to the design)."
        )

    acronym_line = f"Trial acronym (optional to include naturally): {seed.trial_acronym}" if seed.trial_acronym else ""

    return (
        "You are writing one authentic PubMed bibliographic entry (title + abstract) from the clinical "
        "details below. Write natural, varied medical journal prose (never copy field labels verbatim, "
        "never say 'ineligible', 'synthetic', 'simulated', or 'benchmark').\n\n"
        f"Medical field: {scenario_topic}\n"
        f"Publication year: {seed.pub_year} | Journal: {seed.journal}\n"
        f"Setting / location: {seed.clinical_setting}\n"
        f"Population: {seed.population_detail}\n"
        f"Intervention / exposure: {seed.intervention_detail}\n"
        f"Comparator / control: {seed.comparator_detail}\n"
        f"Study design: {seed.design_detail}\n"
        f"Primary outcome: {seed.outcome_detail}\n"
        f"{result_line}\n"
        f"Clinical / safety note: {seed.safety_note}\n"
        f"Context: {seed.funding_source.replace('_', ' ')} support; {seed.surface_distractor.replace('_', ' ')}\n"
        f"{acronym_line}\n\n"
        f"STYLE REQUIREMENT: {style_instr}\n\n"
        'Respond strictly as valid JSON with exactly two string keys: {"title": "...", "abstract": "..."}'
    )


def render_template_record(seed: StudySeed, rng: np.random.Generator) -> Tuple[str, str]:
    """Deterministic zero-LLM fallback renderer for fast CI tests and sanity checks."""
    acr = f" ({seed.trial_acronym})" if seed.trial_acronym else ""
    title = (
        f"{seed.intervention_detail.capitalize()} versus {seed.comparator_detail} for "
        f"{seed.population_detail}: a {seed.design_detail}{acr}."
        if seed.comparator_detail and "none" not in seed.comparator_detail.lower()
        else f"{seed.intervention_detail.capitalize()} in {seed.population_detail}: a {seed.design_detail}{acr}."
    )

    if seed.effect_measure == "md" and seed.true_effect is not None and seed.true_se is not None:
        ci_lo = seed.true_effect - 1.96 * seed.true_se
        ci_hi = seed.true_effect + 1.96 * seed.true_se
        res_txt = (
            f"Among {seed.n_participants} enrolled patients, {seed.outcome_detail} changed by "
            f"{seed.true_effect:+.2f} (95% CI {ci_lo:+.2f} to {ci_hi:+.2f}) compared with {seed.comparator_detail}."
        )
    elif seed.effect_measure == "log_rr" and seed.true_effect is not None and seed.true_se is not None:
        rr = math.exp(seed.true_effect)
        ci_lo = math.exp(seed.true_effect - 1.96 * seed.true_se)
        ci_hi = math.exp(seed.true_effect + 1.96 * seed.true_se)
        res_txt = (
            f"Across {seed.n_participants} patients, the risk ratio for {seed.outcome_detail} was "
            f"{rr:.2f} (95% CI {ci_lo:.2f} to {ci_hi:.2f}) relative to {seed.comparator_detail}."
        )
    else:
        res_txt = (
            f"This report examined {seed.outcome_detail} in {seed.n_participants or 'eligible'} cases "
            f"using a {seed.design_detail} approach without a concurrent eligible control arm."
        )

    anc = seed.surface_distractor.replace("_", " ")
    if seed.reporting_style == "structured_consort":
        abstract = (
            f"BACKGROUND: Optimal management of {seed.population_detail} remains clinically important across "
            f"{seed.clinical_setting}. We evaluated {seed.intervention_detail} relative to {seed.comparator_detail}. "
            f"METHODS: We conducted a {seed.design_detail} across {seed.clinical_setting} ({seed.pub_year}) "
            f"supported by {seed.funding_source} funding with {anc}. The primary endpoint was {seed.outcome_detail}. "
            f"RESULTS: {res_txt} {seed.safety_note} "
            f"CONCLUSIONS: In {seed.clinical_setting}, {seed.intervention_detail} demonstrated the observed clinical "
            f"profile for {seed.outcome_detail} among {seed.population_detail}, informing routine clinical decisions "
            f"and protocolized care pathways."
        )
    elif seed.reporting_style == "unstructured_standard":
        abstract = (
            f"We performed a {seed.design_detail} in {seed.clinical_setting} evaluating {seed.intervention_detail} "
            f"compared with {seed.comparator_detail} in {seed.population_detail}. Utilizing {anc} under "
            f"{seed.funding_source} support, the study assessed {seed.outcome_detail}. {res_txt} {seed.safety_note} "
            f"These findings characterize the real-world clinical effectiveness and tolerability of "
            f"{seed.intervention_detail} within this patient group."
        )
    else:
        abstract = (
            f"Study at {seed.clinical_setting} assessed {seed.intervention_detail} vs {seed.comparator_detail} "
            f"in {seed.population_detail} ({seed.design_detail}). {res_txt} {seed.safety_note}"
        )
    return title, abstract


def _scenario_configs() -> List[Dict[str, Any]]:
    """Four controlled clinical rapid-review scenarios testing distinct failure modes."""
    return [
        {
            "review_id": "SYN01_CARDIO_SETTING",
            "title": "Fixed-dose antihypertensive polypill therapy versus usual care for primary cardiovascular prevention in adults with uncontrolled hypertension",
            "topic": "Cardiovascular and hypertension medicine",
            "protocol": {
                "population": "Adults aged >=18 years with uncontrolled primary hypertension without prior myocardial infarction or stroke",
                "intervention": "Fixed-dose combination antihypertensive polypill (two or more blood-pressure lowering agents in one pill)",
                "comparator": "Usual care or standard separate-pill monotherapy/stepped-care management",
                "outcome": "Change in systolic blood pressure (mmHg) at >=6 months follow-up",
                "study_design": "Randomized controlled trials or cluster randomized trials with >=6 months follow-up",
            },
            "protocol_disclosure": {
                "primary_axis_values_named_in_protocol": False,
                "note": "Healthcare setting and LMIC/rural strata are NOT named in the protocol — blind discovery test.",
            },
            "primary_subgroup_axis": "healthcare_setting",
            "axis_meta": {
                "description": "Healthcare delivery setting (academic HIC vs community HIC vs urban LMIC vs rural LMIC with sparse reporting)",
                "axis_type": "pre_specified_subgroup_analysis",
                "pre_specified": True,
                "source_sentence": "Synthetic DGP scenario 1: tests unnamed geographic/setting heterogeneity combined with Spiero-style sparse abstract reporting bias.",
            },
            "effect_measure": "md",
            "subgroups": [
                {
                    "name": "academic_hic",
                    "count": 20,
                    "effect_mean": -8.5,
                    "effect_sd": 1.4,
                    "n_range": (380, 1100),
                    "reporting_probs": {"structured_consort": 0.90, "unstructured_standard": 0.10, "sparse_short": 0.0},
                    "journal_tier": "high_impact",
                    "settings": [
                        "tertiary university hospitals in Boston and Toronto",
                        "academic cardiology centers across Germany and the Netherlands",
                        "national university medical centers in Sweden and Denmark",
                        "major academic hypertension clinics in London and Edinburgh",
                        "metropolitan university hospitals in Tokyo and Melbourne",
                    ],
                    "populations": ["adults aged 45-75 with stage 2 primary hypertension managed in outpatient cardiology clinics"],
                    "interventions": ["fixed-dose triple antihypertensive polypill (amlodipine/valsartan/hydrochlorothiazide)", "once-daily fixed-dose dual antihypertensive polypill (telmisartan/amlodipine)"],
                    "comparators": ["usual stepped-care separate-pill antihypertensive therapy", "standard physician-directed antihypertensive monotherapy"],
                    "designs": ["multicenter parallel-group randomized controlled trial", "open-label blinded-endpoint (PROBE) randomized trial"],
                    "outcomes": ["change in mean clinic systolic blood pressure (mmHg) at 12 months"],
                    "safety": "Hypotension and dizziness were infrequent (<4%) and comparable between arms.",
                },
                {
                    "name": "community_hic",
                    "count": 10,
                    "effect_mean": -5.6,
                    "effect_sd": 1.6,
                    "n_range": (200, 600),
                    "reporting_probs": {"structured_consort": 0.65, "unstructured_standard": 0.35, "sparse_short": 0.0},
                    "journal_tier": "specialty",
                    "settings": [
                        "suburban general practices in Yorkshire and Wales",
                        "community primary care networks in Ontario and British Columbia",
                        "regional family medicine clinics in Oregon and Minnesota",
                        "municipal primary health clinics in Catalonia and Lombardy",
                    ],
                    "populations": ["primary-care adults with persistent blood pressure >=140/90 mmHg"],
                    "interventions": ["fixed-dose single-pill antihypertensive combination", "low-dose quadruple antihypertensive polypill"],
                    "comparators": ["routine general-practice usual care", "standard separate-tablet blood pressure management"],
                    "designs": ["pragmatic cluster randomized trial in primary care", "randomized controlled clinical trial"],
                    "outcomes": ["change in systolic blood pressure (mmHg) at 9 months"],
                    "safety": "Mild peripheral edema occurred slightly more often with combination therapy.",
                },
                {
                    "name": "urban_lmic",
                    "count": 6,
                    "effect_mean": -3.1,
                    "effect_sd": 1.8,
                    "n_range": (160, 480),
                    "reporting_probs": {"structured_consort": 0.35, "unstructured_standard": 0.55, "sparse_short": 0.10},
                    "journal_tier": "regional",
                    "settings": [
                        "public municipal hospitals in Nairobi, Kenya",
                        "urban outpatient hypertension clinics in São Paulo, Brazil",
                        "city polyclinics in Manila, Philippines",
                        "metropolitan public health centers in Lima, Peru",
                        "urban government clinics in Dhaka, Bangladesh",
                    ],
                    "populations": ["urban adult outpatients with uncontrolled essential hypertension"],
                    "interventions": ["single-tablet fixed-dose antihypertensive polypill dispensed at clinic pharmacy"],
                    "comparators": ["standard municipal clinic hypertension care with separate generic tablets"],
                    "designs": ["parallel-group randomized controlled trial", "clinic-level cluster randomized trial"],
                    "outcomes": ["reduction in systolic blood pressure (mmHg) at 6-12 months"],
                    "safety": "Stock interruptions affected 8% of refill visits; serious adverse events were rare.",
                },
                {
                    "name": "rural_lmic_sparse",
                    "count": 4,
                    "effect_mean": +1.4,
                    "effect_sd": 1.5,
                    "n_range": (110, 260),
                    "reporting_probs": {"structured_consort": 0.0, "unstructured_standard": 0.15, "sparse_short": 0.85},
                    "journal_tier": "regional",
                    "settings": [
                        "rural district health posts in northern Ghana",
                        "village primary health dispensaries in rural Bihar, India",
                        "remote Andean community clinics outside Cusco, Peru",
                        "rural district outpatient clinics in southern Malawi",
                    ],
                    "populations": ["rural adults with elevated blood pressure attending village clinics"],
                    "interventions": ["fixed-dose combination blood pressure pill supplied through community health workers"],
                    "comparators": ["existing rural clinic standard antihypertensive care"],
                    "designs": ["village cluster randomized study", "pragmatic randomized field trial"],
                    "outcomes": ["systolic blood pressure difference (mmHg) at 6 months"],
                    "safety": "Supply chain delays and transport costs reduced refill persistence; no net BP advantage observed.",
                },
            ],
            "hard_negatives": [
                ("wrong_comparator", "adults with uncontrolled primary hypertension", "high-dose triple antihypertensive polypill", "standard-dose dual fixed-dose polypill (head-to-head polypill dose comparison)", "multicenter randomized head-to-head dose-comparison trial", "Both fixed-dose regimens lowered blood pressure substantially with comparable tolerability."),
                ("single_arm_observational", "adults with uncontrolled essential hypertension", "once-daily fixed-dose antihypertensive polypill", "none (uncontrolled single-arm before-after follow-up)", "prospective single-arm real-world clinical registry", "Mean systolic blood pressure declined from baseline over 6 months with 82% persistence."),
                ("protocol_or_ongoing", "adults with primary hypertension", "fixed-dose combination antihypertensive polypill", "usual stepped-care separate-pill management", "published randomized controlled trial protocol (recruitment ongoing)", "Enrollment is currently underway; primary clinical outcomes will be reported upon trial completion."),
                ("secondary_review_or_editorial", "adults with uncontrolled hypertension", "fixed-dose antihypertensive polypill regimens", "conventional separate-pill hypertension therapy", "narrative clinical review and expert commentary", "This review summarizes pharmacokinetic rationale, adherence barriers, and guideline perspectives."),
                ("wrong_population_or_preclinical", "patients hospitalized with recent acute myocardial infarction or established coronary artery disease", "fixed-dose cardiovascular polypill", "standard post-MI secondary-prevention care", "multicenter secondary-prevention randomized controlled trial", "Secondary cardiovascular events and medication persistence were tracked after acute coronary syndrome."),
            ],
            "background_topics": [
                ("dietary sodium restriction and potassium salt substitution", "normotensive and prehypertensive community adults", "cross-sectional nutrition survey"),
                ("home cuff calibration accuracy and oscillometric blood pressure devices", "ambulatory clinic patients", "diagnostic device validation study"),
                ("renal denervation catheter ablation procedures", "patients with refractory malignant hypertension", "interventional procedure cohort"),
                ("statin lipid-lowering adherence messaging via SMS", "adults with hypercholesterolemia", "behavioral pharmacy study"),
                ("gestational preeclampsia screening biomarkers", "pregnant women in second trimester", "obstetric biomarker cohort"),
            ],
        },
        {
            "review_id": "SYN02_ONCO_FORMULATION",
            "title": "Oral anti-inflammatory nutraceuticals (omega-3 EPA/DHA, curcumin, Boswellia serrata, or tart cherry extract) versus placebo for symptomatic knee osteoarthritis",
            "topic": "Rheumatology, orthopedics, and clinical nutrition",
            "protocol": {
                "population": "Adults aged >=40 years with radiographically or clinically confirmed knee osteoarthritis",
                "intervention": "Oral supplementation with omega-3 EPA/DHA, curcumin, Boswellia serrata extract, or tart cherry polyphenol extract",
                "comparator": "Matched oral placebo",
                "outcome": "Change in knee pain score (WOMAC pain or 0-10 VAS pain scale) at >=8 weeks",
                "study_design": "Double-blind randomized placebo-controlled trials",
            },
            "protocol_disclosure": {
                "primary_axis_values_named_in_protocol": True,
                "note": "All 4 nutraceutical agents are explicitly named in the protocol — declared-facet multi-arm benchmark (mirrors PMC13765097).",
            },
            "primary_subgroup_axis": "nutraceutical_agent",
            "axis_meta": {
                "description": "Bioactive nutraceutical intervention arm (omega-3 vs curcumin vs Boswellia serrata vs tart cherry)",
                "axis_type": "comparison_or_treatment_arm",
                "pre_specified": True,
                "source_sentence": "Synthetic DGP scenario 2: multi-intervention arm coverage with imbalanced trial counts and terminology variation.",
            },
            "effect_measure": "md",
            "subgroups": [
                {
                    "name": "omega3_epadh",
                    "count": 18,
                    "effect_mean": -0.55,
                    "effect_sd": 0.45,
                    "n_range": (90, 320),
                    "reporting_probs": {"structured_consort": 0.85, "unstructured_standard": 0.15, "sparse_short": 0.0},
                    "journal_tier": "high_impact",
                    "settings": ["outpatient rheumatology departments in Europe and North America", "university orthopedic clinics in Australia and Canada"],
                    "populations": ["adults aged 50-75 with Kellgren-Lawrence grade II-III knee osteoarthritis"],
                    "interventions": ["oral marine omega-3 polyunsaturated fatty acids (EPA/DHA 2000 mg/day)"],
                    "comparators": ["identical oral sunflower-oil placebo capsules"],
                    "designs": ["double-blind randomized placebo-controlled trial"],
                    "outcomes": ["change in WOMAC knee pain subscale score (0-10 normalized) at 12-24 weeks"],
                    "safety": "Mild gastrointestinal reflux occurred in 5% of participants; no serious adverse events.",
                },
                {
                    "name": "curcumin_bioavail",
                    "count": 10,
                    "effect_mean": -1.45,
                    "effect_sd": 0.50,
                    "n_range": (70, 220),
                    "reporting_probs": {"structured_consort": 0.70, "unstructured_standard": 0.30, "sparse_short": 0.0},
                    "journal_tier": "specialty",
                    "settings": ["orthopedic outpatient clinics in Thailand, India, and Italy", "integrative rheumatology centers in Japan and the UK"],
                    "populations": ["adults with chronic symptomatic medial knee osteoarthritis"],
                    "interventions": ["bioavailable oral curcuminoid phytosome capsules (1000 mg/day)", "standardized turmeric curcumin extract tablets"],
                    "comparators": ["matched inert oral placebo capsules"],
                    "designs": ["randomized double-blind placebo-controlled clinical trial"],
                    "outcomes": ["change in WOMAC pain score (0-10 normalized) at 12 weeks"],
                    "safety": "Well tolerated with transient mild dyspepsia in 3% of subjects.",
                },
                {
                    "name": "boswellia_extract",
                    "count": 7,
                    "effect_mean": -1.20,
                    "effect_sd": 0.55,
                    "n_range": (60, 180),
                    "reporting_probs": {"structured_consort": 0.45, "unstructured_standard": 0.45, "sparse_short": 0.10},
                    "journal_tier": "specialty",
                    "settings": ["orthopedic and physical medicine clinics in Pune, Munich, and Seoul", "community arthritis clinics in Bangalore and Warsaw"],
                    "populations": ["ambulatory adults with painful degenerative knee joint disease"],
                    "interventions": ["standardized Boswellia serrata gum resin extract (AKBA-enriched 250 mg/day)"],
                    "comparators": ["matched oral placebo tablets"],
                    "designs": ["double-blind randomized placebo-controlled trial"],
                    "outcomes": ["reduction in knee joint pain intensity (0-10 scale) at 12 weeks"],
                    "safety": "No hepatic or renal abnormalities observed on laboratory monitoring.",
                },
                {
                    "name": "tart_cherry_polyphenol",
                    "count": 5,
                    "effect_mean": -0.95,
                    "effect_sd": 0.45,
                    "n_range": (55, 140),
                    "reporting_probs": {"structured_consort": 0.25, "unstructured_standard": 0.55, "sparse_short": 0.20},
                    "journal_tier": "regional",
                    "settings": ["sports medicine and rehabilitation institutes in Michigan, Oregon, and Newcastle", "functional nutrition clinics in New Zealand and Poland"],
                    "populations": ["older adults with mild-to-moderate degenerative knee stiffness and walking discomfort"],
                    "interventions": ["Montmorency tart cherry anthocyanin concentrate capsules", "standardized sour cherry polyphenol powder"],
                    "comparators": ["flavor-matched polyphenol-free placebo drink/capsules"],
                    "designs": ["randomized double-blind placebo-controlled parallel study"],
                    "outcomes": ["change in visual analogue scale (0-10 VAS) walking knee discomfort at 8-12 weeks"],
                    "safety": "No treatment-related withdrawals or serious safety signals reported.",
                },
            ],
            "hard_negatives": [
                ("wrong_comparator", "adults with symptomatic knee osteoarthritis", "oral curcuminoid or Boswellia serrata extract", "oral celecoxib 200 mg/day or ibuprofen 1200 mg/day (active NSAID comparator)", "randomized active-controlled non-inferiority trial", "Pain reduction was comparable to NSAID therapy with fewer gastrointestinal complaints."),
                ("single_arm_observational", "adults with chronic knee osteoarthritis", "daily oral omega-3 EPA/DHA or tart cherry capsules", "none (open-label single-arm cohort)", "open-label single-arm 12-week clinical pilot study", "Participants reported improved joint stiffness from baseline without adverse laboratory changes."),
                ("protocol_or_ongoing", "adults with radiographic knee osteoarthritis", "oral curcumin and omega-3 supplementation", "matched oral placebo", "published randomized trial design and protocol", "Participant recruitment is ongoing across outpatient clinics; no efficacy data are available yet."),
                ("secondary_review_or_editorial", "adults with degenerative knee osteoarthritis", "dietary anti-inflammatory nutraceuticals", "standard conservative management", "mechanistic narrative review and clinical perspective", "Cytokine pathways, bioavailability formulations, and clinical positioning are discussed."),
                ("wrong_population_or_preclinical", "healthy recreational marathon runners or rodent surgical osteoarthritis models", "curcumin, Boswellia serrata, or tart cherry extract", "vehicle or matched sports-drink control", "exercise-recovery trial or preclinical animal experiment", "Post-exercise muscle soreness biomarkers or cartilage histology scores improved significantly."),
            ],
            "background_topics": [
                ("intra-articular hyaluronic acid and platelet-rich plasma knee injections", "patients with advanced knee osteoarthritis", "orthopedic injection study"),
                ("total knee arthroplasty robotic surgical alignment", "end-stage osteoarthritis surgical candidates", "surgical cohort study"),
                ("physical therapy quadriceps strengthening exercise programs", "adults with patellofemoral pain", "rehabilitation trial"),
                ("oral glucosamine sulfate and chondroitin pharmacokinetics", "healthy volunteers", "pharmacokinetic study"),
                ("dietary omega-3 intake and serum triglyceride reduction", "adults with hyperlipidemia", "nutritional epidemiology study"),
            ],
        },
        {
            "review_id": "SYN03_NEURO_HARM_SIGNAL",
            "title": "Oral pregabalin titration regimens versus placebo for chronic peripheral neuropathic pain",
            "topic": "Neurology and clinical pain medicine",
            "protocol": {
                "population": "Patients with chronic peripheral neuropathic pain lasting >=3 months",
                "intervention": "Oral pregabalin (flexible or fixed titration 150-600 mg/day)",
                "comparator": "Matched oral placebo",
                "outcome": "Composite clinical benefit-risk failure or lack of >=30% pain response (risk ratio; RR < 1 favors pregabalin, RR > 1 indicates net harm/failure)",
                "study_design": "Randomized placebo-controlled trials",
            },
            "protocol_disclosure": {
                "primary_axis_values_named_in_protocol": False,
                "note": "Patient etiology/frailty subpopulations (including elderly CKD harm reversal and pediatric small subgroup) are NOT named in the protocol.",
            },
            "primary_subgroup_axis": "patient_subpopulation",
            "axis_meta": {
                "description": "Neuropathy etiology and vulnerability stratum (diabetic adult, postherpetic, chemotherapy-induced, elderly CKD frailty harm reversal, and rare pediatric [2 trials])",
                "axis_type": "pre_specified_subgroup_analysis",
                "pre_specified": True,
                "source_sentence": "Synthetic DGP scenario 3: unnamed vulnerable subpopulations with net harm reversal in elderly CKD patients and a 2-trial pediatric small stratum.",
            },
            "effect_measure": "log_rr",
            "subgroups": [
                {
                    "name": "diabetic_neuropathy_adult",
                    "count": 18,
                    "effect_mean": -0.52,
                    "effect_sd": 0.14,
                    "n_range": (220, 650),
                    "reporting_probs": {"structured_consort": 0.90, "unstructured_standard": 0.10, "sparse_short": 0.0},
                    "journal_tier": "high_impact",
                    "settings": ["multicenter endocrinology and pain clinics in the US, Germany, and UK", "academic diabetes centers across Japan, Canada, and France"],
                    "populations": ["working-age adults aged 40-65 with painful diabetic distal symmetric polyneuropathy"],
                    "interventions": ["oral pregabalin titrated to 300-600 mg/day"],
                    "comparators": ["matched oral placebo capsules"],
                    "designs": ["multicenter double-blind randomized placebo-controlled trial"],
                    "outcomes": ["risk of failing to achieve >=30% pain reduction or discontinuing for adverse events at 12 weeks"],
                    "safety": "Mild somnolence and weight gain occurred in 11% vs 4% on placebo; serious falls were rare (<1%).",
                },
                {
                    "name": "postherpetic_neuralgia",
                    "count": 10,
                    "effect_mean": -0.44,
                    "effect_sd": 0.16,
                    "n_range": (160, 420),
                    "reporting_probs": {"structured_consort": 0.75, "unstructured_standard": 0.25, "sparse_short": 0.0},
                    "journal_tier": "specialty",
                    "settings": ["neurology pain centers in Scandinavia, Italy, and South Korea", "hospital pain clinics in Australia and Spain"],
                    "populations": ["adults aged 55-74 with chronic postherpetic neuralgia persisting >6 months after shingles"],
                    "interventions": ["oral pregabalin 150-450 mg/day"],
                    "comparators": ["identical oral placebo"],
                    "designs": ["randomized double-blind placebo-controlled trial"],
                    "outcomes": ["risk of non-response or adverse-event withdrawal at 8-12 weeks"],
                    "safety": "Transient dizziness and dry mouth were manageable with evening dosing.",
                },
                {
                    "name": "chemotherapy_induced",
                    "count": 6,
                    "effect_mean": -0.04,
                    "effect_sd": 0.18,
                    "n_range": (100, 260),
                    "reporting_probs": {"structured_consort": 0.55, "unstructured_standard": 0.45, "sparse_short": 0.0},
                    "journal_tier": "specialty",
                    "settings": ["academic oncology supportive-care clinics in France, the US, and Japan"],
                    "populations": ["cancer survivors with oxaliplatin- or paclitaxel-induced peripheral sensory neuropathy"],
                    "interventions": ["oral pregabalin 150-300 mg/day"],
                    "comparators": ["matched oral placebo"],
                    "designs": ["randomized double-blind placebo-controlled crossover or parallel trial"],
                    "outcomes": ["risk of non-response or treatment withdrawal for neuropathic symptom burden at 12 weeks"],
                    "safety": "Fatigue and ataxia overlapped with post-chemotherapy symptoms; no clear analgesic benefit over placebo.",
                },
                {
                    "name": "elderly_ckd_frailty",
                    "count": 4,
                    "effect_mean": +0.46,
                    "effect_sd": 0.15,
                    "n_range": (85, 190),
                    "reporting_probs": {"structured_consort": 0.20, "unstructured_standard": 0.40, "sparse_short": 0.40},
                    "journal_tier": "regional",
                    "settings": ["geriatric nephrology outpatient units in Wales, Belgium, and Ontario", "community renal-care clinics in rural Japan and New Zealand"],
                    "populations": ["frail older adults aged >=75 with stage 3b-4 chronic kidney disease (eGFR 15-44) and chronic peripheral neuropathy"],
                    "interventions": ["renally adjusted oral pregabalin titration (75-225 mg/day)"],
                    "comparators": ["matched oral placebo"],
                    "designs": ["randomized double-blind placebo-controlled pragmatic geriatric trial"],
                    "outcomes": ["composite risk of non-response, injurious falls, confusion, or adverse-event discontinuation at 12 weeks"],
                    "safety": "IMPORTANT SAFETY SIGNAL: excessive sedation, delirium, and injurious falls occurred in 24% on pregabalin vs 6% on placebo despite renal dose adjustment.",
                },
                {
                    "name": "pediatric_rare_neuropathy",
                    "count": 2,
                    "effect_mean": +0.08,
                    "effect_sd": 0.22,
                    "n_range": (48, 86),
                    "reporting_probs": {"structured_consort": 0.50, "unstructured_standard": 0.50, "sparse_short": 0.0},
                    "journal_tier": "specialty",
                    "settings": ["pediatric neurology referral centers in London, Toronto, and Zurich"],
                    "populations": ["adolescents aged 12-17 with hereditary or post-surgical chronic peripheral neuropathic pain"],
                    "interventions": ["weight-adjusted oral pregabalin solution (2.5-10 mg/kg/day)"],
                    "comparators": ["matched oral placebo solution"],
                    "designs": ["multicenter pediatric randomized placebo-controlled trial"],
                    "outcomes": ["risk of non-response or tolerability withdrawal at 10 weeks"],
                    "safety": "Somnolence and school concentration difficulties led to 14% withdrawals; efficacy remained uncertain.",
                },
            ],
            "hard_negatives": [
                ("wrong_comparator", "adults with chronic peripheral neuropathic pain", "oral pregabalin 150-450 mg/day", "oral duloxetine 60 mg/day or amitriptyline 50 mg/day (active drug comparator)", "double-blind active-comparator randomized trial", "Both agents achieved clinically meaningful pain relief with distinct sedation profiles."),
                ("single_arm_observational", "outpatients with peripheral neuropathic pain", "oral pregabalin flexible titration", "none (retrospective single-arm chart review)", "uncontrolled real-world clinic observational series", "Patient-reported pain scores improved from baseline; dizziness led to dose reduction in 9%."),
                ("protocol_or_ongoing", "patients with chronic peripheral neuropathic pain", "oral pregabalin titration regimen", "matched oral placebo", "published randomized trial protocol (enrollment ongoing)", "Study rationale, dosing schedule, and planned statistical analysis are detailed prior to results."),
                ("secondary_review_or_editorial", "patients with neuropathic pain disorders", "gabapentinoids and pregabalin", "standard analgesic care", "narrative pharmacology review and editorial", "Calcium-channel alpha-2-delta binding, renal clearance, and prescribing trends are reviewed."),
                ("wrong_population_or_preclinical", "adults with generalized anxiety disorder, fibromyalgia, or acute postoperative surgical pain (<14 days)", "oral pregabalin", "matched oral placebo", "randomized double-blind placebo-controlled trial", "Anxiety severity or acute 48-hour postoperative opioid consumption improved significantly."),
            ],
            "background_topics": [
                ("topical capsaicin 8% patch and lidocaine plaster applications", "patients with localized neuralgia", "dermatological pain trial"),
                ("spinal cord stimulation implantable pulse generators", "patients with failed back surgery syndrome", "neuromodulation registry"),
                ("nerve conduction velocity electromyography diagnostics", "patients with suspected carpal tunnel syndrome", "electrophysiology diagnostic study"),
                ("duloxetine serotonin-norepinephrine reuptake inhibitor dosing", "adults with major depressive disorder", "psychiatric clinical study"),
                ("glycemic control HbA1c targets with GLP-1 receptor agonists", "adults with type 2 diabetes", "endocrinology cohort"),
            ],
        },
        {
            "review_id": "SYN04_RESP_DESIGN_NOISE",
            "title": "High-flow nasal cannula oxygen therapy versus non-invasive positive-pressure ventilation for acute hypoxemic respiratory failure",
            "topic": "Critical care and pulmonary medicine",
            "protocol": {
                "population": "Hospitalized adults with acute hypoxemic respiratory failure (PaO2/FiO2 <= 300 mmHg) without hypercapnic COPD exacerbation",
                "intervention": "High-flow nasal cannula (HFNC) oxygen therapy (>=30 L/min)",
                "comparator": "Non-invasive positive-pressure ventilation (NIV / BiPAP / helmet CPAP)",
                "outcome": "Endotracheal intubation rate within 28 days (risk ratio; RR < 1 favors HFNC)",
                "study_design": "Comparative clinical studies (randomized trials, pragmatic stepped-wedge trials, and comparative prospective or retrospective cohorts)",
            },
            "protocol_disclosure": {
                "primary_axis_values_named_in_protocol": False,
                "note": "Mirrors PMC13739964 study-design stratification + planted strong irrelevant surface clusters (telehealth/biomarker wording) to stress-test blind DSSD.",
            },
            "primary_subgroup_axis": "study_design_stratum",
            "axis_meta": {
                "description": "Study design heterogeneity (multicenter RCT vs prospective cohort vs retrospective EHR registry vs pragmatic stepped-wedge implementation)",
                "axis_type": "methodological_stratification",
                "pre_specified": True,
                "source_sentence": "Synthetic DGP scenario 4: tests whether rankers over-prioritize classic ICU RCTs over observational/pragmatic designs and whether DSSD resists irrelevant surface clusters.",
            },
            "effect_measure": "log_rr",
            "subgroups": [
                {
                    "name": "multicenter_rct",
                    "count": 18,
                    "effect_mean": -0.34,
                    "effect_sd": 0.13,
                    "n_range": (240, 820),
                    "reporting_probs": {"structured_consort": 0.95, "unstructured_standard": 0.05, "sparse_short": 0.0},
                    "journal_tier": "high_impact",
                    "settings": ["tertiary academic ICUs across France, Italy, and the UK", "university critical-care networks in the US, Canada, and Australia"],
                    "populations": ["ICU adults with de novo acute hypoxemic respiratory failure (PaO2/FiO2 100-250)"],
                    "interventions": ["heated humidified high-flow nasal cannula oxygen at 50-60 L/min"],
                    "comparators": ["face-mask or helmet non-invasive positive-pressure ventilation (NIV)"],
                    "designs": ["multicenter parallel-group randomized controlled ICU trial"],
                    "outcomes": ["risk of endotracheal intubation at 28 days"],
                    "safety": "HFNC improved patient comfort and lowered facial pressure-injury incidence.",
                },
                {
                    "name": "prospective_observational",
                    "count": 10,
                    "effect_mean": -0.14,
                    "effect_sd": 0.16,
                    "n_range": (180, 540),
                    "reporting_probs": {"structured_consort": 0.55, "unstructured_standard": 0.45, "sparse_short": 0.0},
                    "journal_tier": "specialty",
                    "settings": ["regional hospital respiratory intermediate-care units in Spain, South Korea, and Brazil", "emergency departments and step-down units in Poland and Japan"],
                    "populations": ["adults admitted to respiratory wards or emergency departments with acute hypoxemia"],
                    "interventions": ["high-flow nasal oxygen therapy (40-50 L/min)"],
                    "comparators": ["ward-based non-invasive BiPAP ventilation"],
                    "designs": ["prospective multicenter comparative observational cohort study with propensity-score adjustment"],
                    "outcomes": ["28-day endotracheal intubation risk"],
                    "safety": "Delayed intubation occurred in 7% of non-responders; mortality was similar between groups.",
                },
                {
                    "name": "retrospective_registry",
                    "count": 8,
                    "effect_mean": +0.06,
                    "effect_sd": 0.14,
                    "n_range": (450, 2200),
                    "reporting_probs": {"structured_consort": 0.15, "unstructured_standard": 0.45, "sparse_short": 0.40},
                    "journal_tier": "regional",
                    "settings": ["national critical-care EHR registries in Taiwan, Argentina, and Turkey", "multi-hospital administrative inpatient databases in Germany and Mexico"],
                    "populations": ["hospitalized adults coded for acute hypoxemic respiratory failure in routine practice"],
                    "interventions": ["high-flow nasal oxygen initiated on admission"],
                    "comparators": ["non-invasive ventilation initiated on admission"],
                    "designs": ["retrospective multi-hospital database cohort analysis"],
                    "outcomes": ["in-hospital endotracheal intubation rate within 28 days"],
                    "safety": "Unmeasured severity confounding and variable nurse staffing affected intubation thresholds.",
                },
                {
                    "name": "pragmatic_stepped_wedge",
                    "count": 4,
                    "effect_mean": +0.12,
                    "effect_sd": 0.16,
                    "n_range": (320, 900),
                    "reporting_probs": {"structured_consort": 0.30, "unstructured_standard": 0.50, "sparse_short": 0.20},
                    "journal_tier": "specialty",
                    "settings": ["district general hospitals across Scotland, New Zealand, and Ireland", "community hospital networks in Ontario and northern Sweden"],
                    "populations": ["ward and ICU adults presenting with acute non-hypercapnic hypoxemic respiratory distress"],
                    "interventions": ["hospital-wide high-flow nasal oxygen first-line protocol"],
                    "comparators": ["existing hospital non-invasive ventilation pathway"],
                    "designs": ["pragmatic stepped-wedge cluster-crossover implementation trial"],
                    "outcomes": ["28-day progression to invasive mechanical ventilation"],
                    "safety": "Oxygen-pipeline flow constraints occurred during winter peaks; intubation rates did not fall.",
                },
            ],
            "hard_negatives": [
                ("wrong_comparator", "ICU adults with acute hypoxemic respiratory failure", "high-flow nasal cannula oxygen (50 L/min)", "conventional low-flow nasal prongs or Venturi oxygen mask", "multicenter randomized controlled ICU trial", "High-flow oxygen improved oxygenation indices and patient comfort over standard oxygen mask."),
                ("single_arm_observational", "hospitalized adults receiving high-flow nasal oxygen", "high-flow nasal cannula oxygen therapy", "none (single-arm ROX-index prognostic cohort)", "prospective single-arm observational validation cohort", "A 6-hour ROX index threshold >=4.88 accurately predicted treatment success without intubation."),
                ("protocol_or_ongoing", "adults with acute hypoxemic respiratory failure", "high-flow nasal cannula oxygen", "non-invasive positive-pressure ventilation", "published multicenter clinical trial protocol", "Trial design, randomization strata, and intubation criteria are specified prior to completion."),
                ("secondary_review_or_editorial", "adults with acute respiratory failure", "non-invasive respiratory support modalities", "standard critical care oxygen support", "physiological narrative review and clinical commentary", "Dead-space washout, inspiratory effort, and patient-self-inflicted lung injury mechanisms are reviewed."),
                ("wrong_population_or_preclinical", "adults with hypercapnic COPD exacerbation, post-extubation weaning, or infants with viral bronchiolitis", "high-flow nasal cannula oxygen", "non-invasive positive-pressure ventilation", "randomized clinical trial", "Arterial PaCO2 clearance, reintubation within 72 hours, or pediatric respiratory distress scores were evaluated."),
            ],
            "background_topics": [
                ("invasive mechanical ventilation tidal volume and PEEP titration", "intubated ARDS ICU patients", "ventilator physiology trial"),
                ("venovenous ECMO cannulation outcomes", "refractory severe ARDS patients", "extracorporeal support registry"),
                ("prone positioning nursing checklists", "mechanically ventilated ICU patients", "quality-improvement audit"),
                ("inhaled bronchodilator nebulizer delivery", "outpatient stable COPD patients", "pulmonary function study"),
                ("chest CT pulmonary embolism diagnostic algorithms", "emergency department dyspnea patients", "radiology diagnostic cohort"),
            ],
        },
    ]


def generate_scenario_seeds(
    scenario_cfg: Dict[str, Any],
    *,
    n_total: int = 400,
    n_hard_neg: int = 100,
    seed: int = 2026,
    pmid_prefix: int = 91000000,
) -> Tuple[List[StudySeed], Dict[str, Any]]:
    """Deterministically sample a full pool of StudySeeds + manifest review entry from one causal DAG."""
    rng = np.random.default_rng(seed)
    rid = scenario_cfg["review_id"]
    axis = scenario_cfg["primary_subgroup_axis"]
    eff_measure = scenario_cfg["effect_measure"]

    seeds_list: List[StudySeed] = []
    used_trial_ids = set()
    pmid_counter = pmid_prefix

    def _next_pmid() -> str:
        nonlocal pmid_counter
        pmid_counter += 1
        return str(pmid_counter)

    def _pick_reporting(probs: Dict[str, float]) -> str:
        keys = list(probs.keys())
        pvals = np.array([probs[k] for k in keys], dtype=float)
        pvals = pvals / pvals.sum()
        return str(rng.choice(keys, p=pvals))

    # 1. Sample relevant trials from each planted subgroup
    n_rel = 0
    for sg in scenario_cfg["subgroups"]:
        for i in range(int(sg["count"])):
            n_rel += 1
            pmid = _next_pmid()
            yr = int(rng.integers(2014, 2027))
            surname = str(rng.choice(_SURNAMES_GLOBAL))
            tid = f"{surname} {yr}"
            suffix_idx = 0
            while tid in used_trial_ids:
                suffix_idx += 1
                tid = f"{surname} {yr}{chr(96 + suffix_idx)}"
            used_trial_ids.add(tid)

            n_part = int(rng.integers(sg["n_range"][0], sg["n_range"][1] + 1))
            true_eff = float(rng.normal(sg["effect_mean"], sg["effect_sd"]))
            # Realistic SE scaling with 1/sqrt(N)
            if eff_measure == "md":
                scale = 42.0 if abs(sg["effect_mean"]) > 2.5 else 5.5
                true_se = max(0.15, float(scale / math.sqrt(n_part) * rng.uniform(0.85, 1.20)))
            else:
                true_se = max(0.08, float(2.4 / math.sqrt(n_part) * rng.uniform(0.85, 1.25)))

            rep_style = _pick_reporting(sg["reporting_probs"])
            jtier = sg["journal_tier"]
            journal = str(rng.choice(_JOURNALS_BY_TIER[jtier]))
            funding = str(rng.choice(["public_government", "academic_university", "industry_sponsored"], p=[0.45, 0.35, 0.20]))
            # Independent surface distractor (deliberately orthogonal to true subgroup!)
            surface = str(rng.choice(_SURFACE_NOISE_TAGS))
            acr = f"{rid[:5].replace('_', '')}-{sg['name'][:3].upper()}-{i + 1}" if rng.random() < 0.35 else None

            seeds_list.append(
                StudySeed(
                    pmid=pmid,
                    review_id=rid,
                    record_role="relevant",
                    hard_negative_type=None,
                    trial_id=tid,
                    true_subgroup=sg["name"],
                    clinical_setting=str(rng.choice(sg["settings"])),
                    population_detail=str(rng.choice(sg["populations"])),
                    intervention_detail=str(rng.choice(sg["interventions"])),
                    comparator_detail=str(rng.choice(sg["comparators"])),
                    design_detail=str(rng.choice(sg["designs"])),
                    outcome_detail=str(rng.choice(sg["outcomes"])),
                    effect_measure=eff_measure,
                    true_effect=round(true_eff, 4),
                    true_se=round(true_se, 4),
                    n_participants=n_part,
                    safety_note=sg["safety"],
                    reporting_style=rep_style,
                    pub_year=yr,
                    journal=journal,
                    journal_tier=jtier,
                    funding_source=funding,
                    surface_distractor=surface,
                    first_author=surname,
                    trial_acronym=acr,
                )
            )

    # 2. Sample hard near-miss distractors (violate 1 specific PICOS criterion)
    hn_specs = scenario_cfg["hard_negatives"]
    for i in range(n_hard_neg):
        pmid = _next_pmid()
        hn_type, pop, interv, comp, des, note = hn_specs[i % len(hn_specs)]
        yr = int(rng.integers(2013, 2027))
        jtier = str(rng.choice(["high_impact", "specialty", "regional"], p=[0.3, 0.5, 0.2]))
        rep_style = str(rng.choice(["structured_consort", "unstructured_standard", "sparse_short"], p=[0.55, 0.35, 0.10]))
        n_part = None if hn_type in {"protocol_or_ongoing", "secondary_review_or_editorial"} else int(rng.integers(40, 400))
        seeds_list.append(
            StudySeed(
                pmid=pmid,
                review_id=rid,
                record_role="hard_negative",
                hard_negative_type=hn_type,
                trial_id=None,
                true_subgroup=None,
                clinical_setting=str(rng.choice([
                    "tertiary academic medical centers in Europe and North America",
                    "outpatient specialty clinics in Japan and Australia",
                    "regional hospitals in Canada and Spain",
                    "university teaching clinics in Brazil and India",
                    "community hospital networks in Germany and South Korea",
                ])),
                population_detail=pop,
                intervention_detail=interv,
                comparator_detail=comp,
                design_detail=des,
                outcome_detail=scenario_cfg["protocol"]["outcome"] if hn_type != "protocol_or_ongoing" else "planned primary clinical endpoint (recruitment ongoing)",
                effect_measure=None,
                true_effect=None,
                true_se=None,
                n_participants=n_part,
                safety_note=note,
                reporting_style=rep_style,
                pub_year=yr,
                journal=str(rng.choice(_JOURNALS_BY_TIER[jtier])),
                journal_tier=jtier,
                funding_source=str(rng.choice(["public_government", "academic_university", "industry_sponsored"])),
                surface_distractor=str(rng.choice(_SURFACE_NOISE_TAGS)),
                first_author=str(rng.choice(_SURNAMES_GLOBAL)),
                trial_acronym=None,
            )
        )

    # 3. Sample broader topical background papers (PubMed Boolean search noise)
    n_bg = max(0, n_total - n_rel - n_hard_neg)
    bg_specs = scenario_cfg["background_topics"]
    for i in range(n_bg):
        pmid = _next_pmid()
        interv, pop, des = bg_specs[i % len(bg_specs)]
        yr = int(rng.integers(2012, 2027))
        jtier = str(rng.choice(["high_impact", "specialty", "regional"], p=[0.2, 0.5, 0.3]))
        rep_style = str(rng.choice(["structured_consort", "unstructured_standard", "sparse_short"], p=[0.35, 0.45, 0.20]))
        seeds_list.append(
            StudySeed(
                pmid=pmid,
                review_id=rid,
                record_role="background",
                hard_negative_type=None,
                trial_id=None,
                true_subgroup=None,
                clinical_setting=str(rng.choice([
                    "hospital outpatient departments in Europe",
                    "community health clinics in North America",
                    "academic research units in Asia-Pacific",
                    "regional clinical centers in Latin America",
                ])),
                population_detail=pop,
                intervention_detail=interv,
                comparator_detail="standard clinical follow-up or baseline reference",
                design_detail=des,
                outcome_detail="clinical feasibility, physiological markers, or routine practice outcomes",
                effect_measure=None,
                true_effect=None,
                true_se=None,
                n_participants=int(rng.integers(30, 500)),
                safety_note="Procedure or assessment was feasible in routine clinical practice.",
                reporting_style=rep_style,
                pub_year=yr,
                journal=str(rng.choice(_JOURNALS_BY_TIER[jtier])),
                journal_tier=jtier,
                funding_source=str(rng.choice(["public_government", "academic_university", "industry_sponsored"])),
                surface_distractor=str(rng.choice(_SURFACE_NOISE_TAGS)),
                first_author=str(rng.choice(_SURNAMES_GLOBAL)),
                trial_acronym=None,
            )
        )

    # Shuffle pool order so relevant/hard-negative/background records are mixed uniformly
    perm = rng.permutation(len(seeds_list))
    seeds_list = [seeds_list[int(i)] for i in perm]

    # Build drop-in ccby_v1-compatible review manifest entry
    in_counts: Dict[str, int] = {}
    trials_manifest: List[Dict[str, Any]] = []
    for s in seeds_list:
        if s.record_role != "relevant":
            continue
        assert s.true_subgroup is not None and s.trial_id is not None
        in_counts[s.true_subgroup] = in_counts.get(s.true_subgroup, 0) + 1
        trials_manifest.append(
            {
                "trial_id": s.trial_id,
                "pmids": [s.pmid],
                "in_pool_pmids": [s.pmid],
                "in_pubmed_pool": True,
                "subgroups": {axis: s.true_subgroup},
                "reporting_style": s.reporting_style,
                "surface_distractor": s.surface_distractor,
                "primary_outcome": {
                    "effect_measure": s.effect_measure,
                    "effect": s.true_effect,
                    "se": s.true_se,
                    "n_participants": s.n_participants,
                },
            }
        )

    review_manifest: Dict[str, Any] = {
        "review_id": rid,
        "pmcid": f"SYN_{rid}",
        "pmid": f"SYN_{rid}",
        "doi": f"10.5281/evidence-aperture.{rid.lower()}",
        "title": scenario_cfg["title"],
        "journal": "Evidence Aperture Synthetic Realistic Corpus v1",
        "pub_date": datetime.date.today().isoformat(),
        "license": "CC-BY-4.0",
        "temporal_split": "post_cutoff",
        "is_synthetic": True,
        "eval_split": "synth_realistic_v1",
        "pool_pmids_file": f"pools/{rid}.pmids.txt.gz",
        "records_file": f"records/{rid}.records.json.gz",
        "seeds_file": f"seeds/{rid}.seeds.json.gz",
        "protocol": scenario_cfg["protocol"],
        "protocol_disclosure": scenario_cfg["protocol_disclosure"],
        "pubmed_query": {
            "query_chunks": [f"SYNTHETIC_CAUSAL_DAG:{rid}"],
            "date_from": "2012-01-01",
            "date_to": "2026-12-31",
        },
        "primary_subgroup_axis": axis,
        "primary_outcome_scale": eff_measure,
        "subgroup_axes": {
            axis: {
                **scenario_cfg["axis_meta"],
                "in_pool_trial_counts": dict(sorted(in_counts.items())),
            }
        },
        "pool_stats": {
            "pool_size": len(seeds_list),
            "total_included_trials_all": len(trials_manifest),
            "trials_in_pool": len(trials_manifest),
            "distinct_in_pool_papers": len(trials_manifest),
            "n_hard_negatives": n_hard_neg,
            "n_background": n_bg,
        },
        "trials": trials_manifest,
    }
    return seeds_list, review_manifest


def build_all_scenario_seeds(
    *,
    n_total: int = 400,
    n_hard_neg: int = 100,
    base_seed: int = 2026,
) -> Tuple[Dict[str, List[StudySeed]], Dict[str, Any]]:
    """Build deterministic causal seeds and manifest for all 4 controlled scenarios."""
    configs = _scenario_configs()
    all_seeds: Dict[str, List[StudySeed]] = {}
    reviews: List[Dict[str, Any]] = []
    for idx, cfg in enumerate(configs):
        sc_seeds, rev_entry = generate_scenario_seeds(
            cfg,
            n_total=n_total,
            n_hard_neg=n_hard_neg,
            seed=base_seed + idx * 101,
            pmid_prefix=91000000 + idx * 100000,
        )
        all_seeds[cfg["review_id"]] = sc_seeds
        reviews.append(rev_entry)

    manifest = {
        "benchmark_name": "evidence-aperture-synth-realistic-v1",
        "version": "1.0",
        "license": "CC-BY-4.0",
        "created_date": datetime.date.today().isoformat(),
        "description": (
            "Controlled Causal Attribute-Seed -> Realistic Medical Abstract benchmark (4 scenarios). "
            "Drop-in compatible with benchmarks/ccby_v1/ evaluators; includes known hidden subgroups, "
            "exact meta-analytic effects, hard near-miss PICOS distractors, controlled Spiero reporting "
            "bias, and orthogonal surface-noise attributes for developing & testing blind DSSD."
        ),
        "reviews": reviews,
    }
    return all_seeds, manifest


def export_synthetic_benchmark(
    out_dir: pathlib.Path,
    all_seeds: Dict[str, List[StudySeed]],
    manifest: Dict[str, Any],
    rendered_records: Dict[str, Dict[str, Dict[str, Any]]],
    *,
    renderer_meta: Dict[str, Any],
) -> None:
    """Write validated synthetic realistic-abstract benchmark in drop-in ccby_v1 layout."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pools").mkdir(exist_ok=True)
    (out_dir / "records").mkdir(exist_ok=True)
    (out_dir / "seeds").mkdir(exist_ok=True)

    manifest = dict(manifest)
    manifest["renderer"] = renderer_meta

    for rev in manifest["reviews"]:
        rid = rev["review_id"]
        sc_seeds = all_seeds[rid]
        pmids = [s.pmid for s in sc_seeds]
        save_pool_pmids(out_dir / rev["pool_pmids_file"], pmids)
        errs = validate_review_record(rev, pool_pmids=pmids, min_pool_size=250, min_recovery_rate=0.99)
        if errs:
            raise ValueError(f"Synthetic review {rid} failed schema validation: {errs}")

        with gzip.open(out_dir / rev["seeds_file"], "wt", encoding="utf-8") as fh:
            json.dump([asdict(s) for s in sc_seeds], fh)

        recs = rendered_records[rid]
        missing = [p for p in pmids if p not in recs]
        if missing:
            raise ValueError(f"Synthetic review {rid} missing {len(missing)} rendered records")
        with gzip.open(out_dir / rev["records_file"], "wt", encoding="utf-8") as fh:
            json.dump(recs, fh)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
