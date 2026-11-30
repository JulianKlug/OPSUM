"""
NIHSS (neuro check) ascertainment frequency in the MIMIC END cohort.

MIMIC has no charted NIHSS: preprocessing derives one NIHSS per neuro check,
i.e. per distinct charttime of a limb strength item (see
preprocessing/mimic_preprocessing/monitoring_preprocessing). Ascertainment is
therefore the timing of these neuro checks.

    monitoring_df.csv (raw charttimes)
        first vital / neuro sample ---------> t0 (stored first_sample_date takes precedence)
        limb strength charttimes -----------> neuro checks, relative to t0, within 0-72 h
                                                  |
    nihss_ascertainment_frequency.py  <-----------+  intervals, summary, figure (as Geneva)

Outputs (-o): nihss_intervals.csv, nihss_ascertainment_summary.csv, t0_all_patients.csv,
              nihss_interval_over_time.svg (+ .tiff with --tiff)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from meta_data.short_term_outcomes.nihss_ascertainment_frequency import (
    nihss_intervals, summarise, plot_interval_over_time, TiffOutput, INTERVALS_FILE)
from prediction.short_term_outcome_prediction.evaluation.clinical_concern_timing.concern_markers import TIME_RANGE_H

DATA_DIR = '/mnt/data1/klug/datasets/opsum/short_term_outcomes/with_imaging/mimic_prepro_16022026_095909'
MONITORING_PATH = os.path.join(DATA_DIR, 'original_tables', 'monitoring_df.csv')
FEATURES_PATH = os.path.join(DATA_DIR, 'preprocessed_features_16022026_095909.csv')
SHORT_TERM_OUTCOMES_PATH = os.path.join(DATA_DIR, 'preprocessed_outcomes_short_term_16022026_095909.csv')
OUTPUT_DIR = '/mnt/data1/klug/output/opsum/short_term_outcomes/end_with_imaging/nihss_ascertainment_mimic'

# limb strength items: each distinct charttime yields one NIHSS in preprocessing (nihss_motor_components)
NEURO_CHECK_LABELS = ['RU Strength/Movement', 'Strength R Arm', 'LU Strength/Movement', 'Strength L Arm',
                      'RL Strength/Movement', 'Strength R Leg', 'LL Strength/Movement', 'Strength L Leg']

# measured vitals + neuro items defining start of monitoring (t0); excludes alarm limits, settings,
# temperature site / skin temperature (charted before monitoring starts)
MONITORING_START_LABELS = NEURO_CHECK_LABELS + [
    'Heart Rate', 'Respiratory Rate', 'Respiratory Rate (Total)', 'Respiratory Rate (spontaneous)',
    'SpO2', 'O2 saturation pulseoxymetry', 'FiO2 (Analyzed)', 'Inspired O2 Fraction',
    'Arterial BP [Systolic]', 'Arterial BP [Diastolic]', 'Arterial BP Mean',
    'Arterial Blood Pressure systolic', 'Arterial Blood Pressure diastolic', 'Arterial Blood Pressure mean',
    'NBP [Systolic]', 'NBP [Diastolic]', 'NBP Mean',
    'Non Invasive Blood Pressure systolic', 'Non Invasive Blood Pressure diastolic',
    'Non Invasive Blood Pressure mean',
    'Temperature C', 'Temperature F', 'Temperature Celsius', 'Temperature Fahrenheit',
    'GCS Total', 'GCS - Eye Opening', 'GCS - Verbal Response', 'GCS - Motor Response',
]

T0_MATCH_TOLERANCE_H = 1 / 60
PREPROCESSED_NIHSS_LABEL = 'median_NIHSS'
EHR_SOURCE = 'EHR'
GROUP_ALL, GROUP_END, GROUP_NO_END = 'all', 'END', 'no END'


def load_neuro_monitoring(path: str, cids: set) -> pd.DataFrame:
    """Raw monitoring rows (cohort, t0 labels, non-empty value): case_admission_id, label, charttime."""
    df = pd.read_csv(path, usecols=['hadm_id', 'icustay_id', 'label', 'charttime', 'value'], low_memory=False)
    df = df[df.label.isin(MONITORING_START_LABELS)].dropna(subset=['value'])
    df['case_admission_id'] = df.hadm_id.astype(str) + '_' + df.icustay_id.astype(str)
    df = df[df.case_admission_id.isin(cids)]
    df['charttime'] = pd.to_datetime(df.charttime)
    return df[['case_admission_id', 'label', 'charttime']]


def compute_t0(monitoring: pd.DataFrame, stored_t0: pd.Series) -> pd.DataFrame:
    """
    t0 per stay: stored first_sample_date (END patients) else first monitoring sample.
    Columns: case_admission_id, t0, t0_source, reconstruction_error_h (END patients only).
    """
    reconstructed = monitoring.groupby('case_admission_id').charttime.min()
    t0 = stored_t0.reindex(reconstructed.index).fillna(reconstructed)

    df = pd.DataFrame({'t0': t0,
                       't0_source': np.where(reconstructed.index.isin(stored_t0.index), 'stored', 'reconstructed'),
                       'reconstruction_error_h': (reconstructed - stored_t0).dt.total_seconds() / 3600})
    return df.rename_axis('case_admission_id').reset_index()


def relative_neuro_checks(monitoring: pd.DataFrame, t0: pd.DataFrame) -> pd.DataFrame:
    """Distinct neuro check times (h after t0) within [0, TIME_RANGE_H]: case_admission_id, relative_hour."""
    checks = monitoring[monitoring.label.isin(NEURO_CHECK_LABELS)] \
        .drop_duplicates(['case_admission_id', 'charttime']).merge(t0, on='case_admission_id')
    checks['relative_hour'] = (checks.charttime - checks.t0).dt.total_seconds() / 3600
    checks = checks[(checks.relative_hour >= 0) & (checks.relative_hour <= TIME_RANGE_H)]
    return checks[['case_admission_id', 'relative_hour']]


def preprocessed_nihss_bins(features_path: str) -> set:
    """(case_admission_id, hour bin) holding a measured (non-imputed) NIHSS in the model input."""
    columns = ['relative_sample_date_hourly_cat', 'case_admission_id', 'sample_label', 'source']
    df = pd.read_csv(features_path, usecols=columns)
    df = df[(df.sample_label == PREPROCESSED_NIHSS_LABEL) & (df.source == EHR_SOURCE)]
    return set(zip(df.case_admission_id, df.relative_sample_date_hourly_cat.astype(int)))


def bin_agreement(checks: pd.DataFrame, preprocessed_bins: set) -> float:
    """Jaccard of (patient, hour bin) pairs: neuro checks vs measured NIHSS in the model input."""
    in_window = checks[checks.relative_hour < TIME_RANGE_H]
    check_bins = set(zip(in_window.case_admission_id, in_window.relative_hour.astype(int)))
    return len(check_bins & preprocessed_bins) / len(check_bins | preprocessed_bins)


def main():
    parser = argparse.ArgumentParser(description='Neuro check (NIHSS) ascertainment frequency, MIMIC cohort')
    parser.add_argument('-o', '--output_dir', default=OUTPUT_DIR)
    parser.add_argument('--tiff', action='store_true', help='Also save the figure as TIFF (off by default)')
    args = parser.parse_args()
    tiff = TiffOutput.ON if args.tiff else TiffOutput.OFF
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. cohort (= patients in the model input) + END status
    cids = set(pd.read_csv(FEATURES_PATH, usecols=['case_admission_id']).case_admission_id)
    end_events = pd.read_csv(SHORT_TERM_OUTCOMES_PATH).drop_duplicates('case_admission_id')
    stored_t0 = pd.to_datetime(end_events.set_index('case_admission_id').first_sample_date)
    end_cids = set(stored_t0.index) & cids
    print(f'Cohort: {len(cids)} stays, {len(end_cids)} with END')

    # 2. t0, validated on END patients (stored t0)
    monitoring = load_neuro_monitoring(MONITORING_PATH, cids)
    t0_df = compute_t0(monitoring, stored_t0)
    t0_df.to_csv(os.path.join(args.output_dir, 't0_all_patients.csv'), index=False)
    error = t0_df.reconstruction_error_h.dropna()
    print(f't0 reconstruction exact (< 1 min) in {(error.abs() < T0_MATCH_TOLERANCE_H).sum()}/{len(error)} END patients'
          f' | missing t0: {len(cids - set(t0_df.case_admission_id))}')

    # 3. neuro checks within 0-72 h, validated against measured NIHSS bins of the model input
    checks = relative_neuro_checks(monitoring, t0_df[['case_admission_id', 't0']])
    print(f'Neuro check vs preprocessed NIHSS bins, Jaccard: {bin_agreement(checks, preprocessed_nihss_bins(FEATURES_PATH)):.3f}')

    intervals = nihss_intervals(checks)
    intervals.assign(end=intervals.case_admission_id.isin(end_cids).astype(int)) \
        .to_csv(os.path.join(args.output_dir, INTERVALS_FILE), index=False)

    # 4. summaries: all, END, no END (differential ascertainment would bias END detection)
    groups = [(GROUP_ALL, cids), (GROUP_END, end_cids), (GROUP_NO_END, cids - end_cids)]
    summary = pd.concat([
        summarise(checks[checks.case_admission_id.isin(group)],
                  intervals[intervals.case_admission_id.isin(group)], sorted(group)).assign(group=name)
        for name, group in groups], ignore_index=True)
    summary.to_csv(os.path.join(args.output_dir, 'nihss_ascertainment_summary.csv'), index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', None):
        print(summary)

    # 5. figure (all patients)
    plot_interval_over_time(intervals, args.output_dir, tiff)
    print(f'Saved to {args.output_dir}')


if __name__ == '__main__':
    main()
