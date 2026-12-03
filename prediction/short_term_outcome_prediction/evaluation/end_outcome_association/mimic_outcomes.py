"""
MIMIC data layer for the END <-> outcome association (reviewer response).

One row per ICU stay (case_admission_id = '<hadm_id>_<icustay_id>'):

    preprocessed features (hour 0) ---> age, NIHSS, GCS (z-scored)
    preprocessed short-term outcomes -> end (any END in 72 h), t0 (END patients)
    preprocessed outcomes ------------> 3M death
    MIMIC-III ADMISSIONS -------------> in-hospital death, deathtime, discharge category
    MIMIC-III ICUSTAYS ---------------> INTIME (t0 fallback when no END)
"""
import os
from enum import Enum

import pandas as pd

FEATURES_PREFIX = 'preprocessed_features_'
SHORT_TERM_OUTCOMES_PREFIX = 'preprocessed_outcomes_short_term_'
OUTCOMES_PREFIX = 'preprocessed_outcomes_'
ADMISSIONS_FILE = 'ADMISSIONS.csv.gz'
ICUSTAYS_FILE = 'ICUSTAYS.csv.gz'

CSV_CHUNK_ROWS = 2_000_000
END_LABEL = 'early_neurological_deterioration'

# preprocessed hour-0 label -> covariate name
COVARIATE_LABELS = {'age': 'age', 'median_NIHSS': 'nihss', 'Glasgow Coma Scale': 'gcs'}
COVARIATES = list(COVARIATE_LABELS.values())

IN_HOSPITAL_DEATH = 'in_hospital_death'
DEATH_3M = 'death_3m'
UNFAVOURABLE_DISCHARGE = 'unfavourable_discharge'


class Discharge(str, Enum):
    FAVOURABLE = 'favourable'
    UNFAVOURABLE = 'unfavourable'
    OTHER = 'other'


# MIMIC-III DISCHARGE_LOCATION -> category (unlisted -> OTHER, e.g. SHORT TERM HOSPITAL, LEFT AGAINST MEDICAL ADVI)
DISCHARGE_CATEGORIES = {
    'HOME': Discharge.FAVOURABLE,
    'HOME HEALTH CARE': Discharge.FAVOURABLE,
    'HOME WITH HOME IV PROVIDR': Discharge.FAVOURABLE,
    'REHAB/DISTINCT PART HOSP': Discharge.FAVOURABLE,
    'DEAD/EXPIRED': Discharge.UNFAVOURABLE,
    'HOSPICE-HOME': Discharge.UNFAVOURABLE,
    'HOSPICE-MEDICAL FACILITY': Discharge.UNFAVOURABLE,
    'SNF': Discharge.UNFAVOURABLE,
    'SNF-MEDICAID ONLY CERTIF': Discharge.UNFAVOURABLE,
    'LONG TERM CARE HOSPITAL': Discharge.UNFAVOURABLE,
    'ICF': Discharge.UNFAVOURABLE,
}


def _find_file(directory: str, prefix: str, excluded_prefix: str = None) -> str:
    """Single CSV in directory starting with prefix (e.g. 'preprocessed_outcomes_' but not '..._short_term_')."""
    matches = [f for f in os.listdir(directory)
               if f.startswith(prefix) and f.endswith('.csv')
               and not (excluded_prefix and f.startswith(excluded_prefix))]
    if len(matches) != 1:
        raise FileNotFoundError(f'Expected one {prefix}*.csv in {directory}, found {matches}')
    return os.path.join(directory, matches[0])


def categorise_discharge(location: pd.Series) -> pd.Series:
    return location.map(lambda loc: DISCHARGE_CATEGORIES.get(loc, Discharge.OTHER).value)


def end_per_stay(cids, end_events: pd.DataFrame) -> pd.DataFrame:
    """case_admission_id -> end (0/1), t0 (first_sample_date for END patients, else NaT)."""
    events = end_events[end_events.outcome_label == END_LABEL]
    t0 = pd.to_datetime(events.groupby('case_admission_id').first_sample_date.first())
    df = pd.DataFrame(index=pd.Index(cids, name='case_admission_id'))
    df['end'] = df.index.isin(t0.index).astype(int)
    df['t0'] = t0.reindex(df.index)
    return df


def load_hour0_covariates(features_path: str) -> pd.DataFrame:
    """Chunked read of the preprocessed features (> 100 MB): hour-0 covariates, one row per stay."""
    columns = ['relative_sample_date_hourly_cat', 'case_admission_id', 'sample_label', 'value']
    chunks = [chunk[(chunk.relative_sample_date_hourly_cat == 0) & chunk.sample_label.isin(COVARIATE_LABELS)]
              for chunk in pd.read_csv(features_path, usecols=columns, chunksize=CSV_CHUNK_ROWS)]
    hour0 = pd.concat(chunks)
    covariates = hour0.pivot_table(index='case_admission_id', columns='sample_label', values='value', aggfunc='first')
    return covariates.rename(columns=COVARIATE_LABELS)[COVARIATES]


def load_mimic_stays(mimic_dir: str, mimiciii_dir: str) -> pd.DataFrame:
    """
    One row per stay of the MIMIC END cohort.
    Columns: end, t0, deathtime, in_hospital_death, death_3m, discharge, unfavourable_discharge, age, nihss, gcs.
    unfavourable_discharge is NaN for Discharge.OTHER.
    """
    covariates = load_hour0_covariates(_find_file(mimic_dir, FEATURES_PREFIX))
    stays = end_per_stay(covariates.index, pd.read_csv(_find_file(mimic_dir, SHORT_TERM_OUTCOMES_PREFIX)))
    stays = stays.join(covariates)

    # 3M death: existing rule (dod <= admittime + 3 months); file holds duplicate rows
    outcomes = pd.read_csv(_find_file(mimic_dir, OUTCOMES_PREFIX, SHORT_TERM_OUTCOMES_PREFIX))
    outcomes = outcomes.drop_duplicates('case_admission_id').set_index('case_admission_id')
    stays[DEATH_3M] = outcomes['3M Death'].reindex(stays.index)

    # raw MIMIC-III: exact in-hospital death time, discharge location, ICU admission time
    ids = stays.index.to_series().str.split('_', expand=True).astype(int)
    stays['hadm_id'], stays['icustay_id'] = ids[0], ids[1]

    admissions = pd.read_csv(os.path.join(mimiciii_dir, ADMISSIONS_FILE),
                             usecols=['HADM_ID', 'DEATHTIME', 'HOSPITAL_EXPIRE_FLAG', 'DISCHARGE_LOCATION'])
    admissions = admissions.set_index('HADM_ID').reindex(stays.hadm_id)
    stays['deathtime'] = pd.to_datetime(admissions.DEATHTIME.values)
    stays[IN_HOSPITAL_DEATH] = admissions.HOSPITAL_EXPIRE_FLAG.values
    stays['discharge'] = categorise_discharge(admissions.DISCHARGE_LOCATION).values

    unfavourable = (stays.discharge == Discharge.UNFAVOURABLE.value).astype(float)
    stays[UNFAVOURABLE_DISCHARGE] = unfavourable.where(stays.discharge != Discharge.OTHER.value)

    # t0 fallback for patients without END: ICU admission (t0 - INTIME: median +1.0 h in END patients)
    icustays = pd.read_csv(os.path.join(mimiciii_dir, ICUSTAYS_FILE), usecols=['ICUSTAY_ID', 'INTIME'])
    intime = pd.to_datetime(icustays.set_index('ICUSTAY_ID').INTIME.reindex(stays.icustay_id).values)
    stays['t0'] = stays.t0.fillna(pd.Series(intime, index=stays.index))

    return stays.drop(columns=['hadm_id', 'icustay_id'])
