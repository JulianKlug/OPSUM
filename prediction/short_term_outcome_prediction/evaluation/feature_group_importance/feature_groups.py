"""
Clinical grouping of END model inputs (reviewer response: static vs dynamic importance).

    raw feature (103)  --x11 aggregations-->  model column (1134 = 103 x 11 + timestep_idx)
         |                                        |
         '--> ClinicalGroup --> Dynamics          '--> same group as its raw feature

Static = known at admission (demographics, history, presentation/treatment, admission imaging).
Imaging is static by design (admission perfusion CT), even when acquired a few hours after t0.
timestep_idx is neither static nor dynamic: TIME group, excluded from the static vs dynamic comparison.
"""
from enum import Enum

from prediction.short_term_outcome_prediction.evaluation.baseline_model.admission_features import IMAGING_LABELS
from prediction.short_term_outcome_prediction.figures.shap_utils import strip_agg_prefix

TIMESTEP_IDX = 'timestep_idx'


class Dynamics(str, Enum):
    STATIC = 'Static'
    DYNAMIC = 'Dynamic'
    TIME = 'Time'


class ClinicalGroup(str, Enum):
    DEMOGRAPHICS = 'Demographics'
    HISTORY = 'Medical history & pre-stroke status'
    PRESENTATION = 'Presentation & acute treatment'
    IMAGING = 'Imaging'
    NIHSS = 'NIHSS'
    VITALS = 'Vital signs'
    LABS = 'Laboratory'
    TIME = 'Time since admission'


GROUP_DYNAMICS = {
    ClinicalGroup.DEMOGRAPHICS: Dynamics.STATIC,
    ClinicalGroup.HISTORY: Dynamics.STATIC,
    ClinicalGroup.PRESENTATION: Dynamics.STATIC,
    ClinicalGroup.IMAGING: Dynamics.STATIC,
    ClinicalGroup.NIHSS: Dynamics.DYNAMIC,
    ClinicalGroup.VITALS: Dynamics.DYNAMIC,
    ClinicalGroup.LABS: Dynamics.DYNAMIC,
    ClinicalGroup.TIME: Dynamics.TIME,
}

DEMOGRAPHICS = {'age', 'sex_male'}
HISTORY_PREFIXES = ('medhist_', 'prestroke_disability_(rankin)_')
HISTORY_DRUGS = {'anticoagulants_yes', 'antihypert._drugs_pre-stroke_yes', 'antiplatelet_drugs_yes',
                 'lipid_lowering_drugs_pre-stroke_yes'}
PRESENTATION_PREFIXES = ('categorical_onset_to_admission_time_', 'categorical_ivt_', 'categorical_iat_', 'referral_')
PRESENTATION = {'wake_up_stroke_true'}
VITAL_SUFFIXES = ('blood_pressure', 'heart_rate', 'respiratory_rate', 'oxygen_saturation')
# GCS and weight: bedside measurements, grouped with vitals
VITALS = {'temperature', 'FIO2', 'Glasgow Coma Scale', 'weight'}
LABS = {
    'ALAT', 'ASAT', 'INR', 'LDL cholesterol calcule', 'PTT', 'bilirubine totale', 'calcium corrige', 'chlore',
    'cholesterol HDL', 'cholesterol total', 'creatinine', 'erythrocytes', 'fibrinogene', 'glucose', 'hematocrite',
    'hemoglobine', 'hemoglobine glyquee', 'lactate', 'leucocytes', 'neutrophiles-nb abs', 'phosphates', 'potassium',
    'proBNP', 'proteine C-reactive', 'sodium', 'thrombocytes', 'triglycerides', 'uree',
}


def raw_feature_group(raw: str) -> ClinicalGroup:
    """'median_NIHSS' -> NIHSS, 'cbf_lt_30' -> IMAGING. Unknown features raise (no silent misgrouping)."""
    if raw == TIMESTEP_IDX:
        return ClinicalGroup.TIME
    if raw in IMAGING_LABELS:
        return ClinicalGroup.IMAGING
    if raw in DEMOGRAPHICS:
        return ClinicalGroup.DEMOGRAPHICS
    if raw in HISTORY_DRUGS or raw.startswith(HISTORY_PREFIXES):
        return ClinicalGroup.HISTORY
    if raw in PRESENTATION or raw.startswith(PRESENTATION_PREFIXES):
        return ClinicalGroup.PRESENTATION
    if raw.endswith('NIHSS'):
        return ClinicalGroup.NIHSS
    if raw in VITALS or raw.endswith(VITAL_SUFFIXES):
        return ClinicalGroup.VITALS
    if raw in LABS:
        return ClinicalGroup.LABS
    raise KeyError(f'No clinical group for feature {raw!r}')


def column_group(column: str) -> ClinicalGroup:
    """Model column -> group of its raw feature ('rolling_std_glucose' -> LABS)."""
    return raw_feature_group(strip_agg_prefix(column))


def column_dynamics(column: str) -> Dynamics:
    return GROUP_DYNAMICS[column_group(column)]
