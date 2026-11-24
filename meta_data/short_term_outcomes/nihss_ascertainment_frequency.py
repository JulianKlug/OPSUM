"""
NIHSS ascertainment frequency in the END cohort (derivation + test).

Raw NIHSS timestamps (Extraction_20220815) are mapped to each patient's t0
(stored t0 for END patients, alignment otherwise; see t0_alignment.py) and
restricted to the 72-h prediction window.

    t0                                                    72h
    |--- 0-24h ---|--- 24-48h ---|--- 48-72h ---|
       x  x x   x      x      x       x       x       <- NIHSS
        <-->  interval, assigned to the period of the later assessment

Outputs (OUTPUT_DIR):
  nihss_intervals.csv                one row per interval
  nihss_ascertainment_summary.csv    overall + per-24h statistics
  nihss_interval_over_time.svg (+ .tiff with --tiff)   (style: figures/plot_config.py)

Usage:
    python nihss_ascertainment_frequency.py [--plot_only] [--tiff]
"""
import argparse
import os
import sys
from enum import Enum

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from prediction.short_term_outcome_prediction.evaluation.clinical_concern_timing.concern_markers import (
    load_raw_measurements, compute_t0, relative_nihss, TIME_RANGE_H)
from prediction.short_term_outcome_prediction.evaluation.clinical_concern_timing.t0_alignment import (
    align_t0, load_preprocessed_bins, T0Source)
from prediction.short_term_outcome_prediction.figures.plot_config import (
    COLOR_XGB, STANDALONE_TICK, STANDALONE_LABEL, setup_theme, save_figure)

DATA_DIR = '/mnt/data1/klug/datasets/opsum/short_term_outcomes/with_imaging/gsu_Extraction_20220815_prepro_30012026_154047'
TRAIN_PATH = os.path.join(DATA_DIR, 'train_data_splits_early_neurological_deterioration_ts0.8_rs42_ns5.pth')
TEST_PATH = os.path.join(DATA_DIR, 'test_data_early_neurological_deterioration_ts0.8_rs42_ns5.pth')
FEATURES_PATH = os.path.join(DATA_DIR, 'preprocessed_features_30012026_154047.csv')
RAW_DIR = '/mnt/data1/klug/datasets/opsum/raw_extraction/Extraction_20220815'
OUTPUT_DIR = '/mnt/data1/klug/output/opsum/short_term_outcomes/end_with_imaging/nihss_ascertainment'

PERIOD_H = 24
PLOT_BIN_H = 6
FIGSIZE = (10, 10)  # as auroc_over_time
INTERVALS_FILE = 'nihss_intervals.csv'
FIGURE_STEM = 'nihss_interval_over_time'
SPLIT_DERIVATION = 'derivation'
SPLIT_TEST = 'test'
SVG_DPI = 1200  # as plot_config.save_figure


class TiffOutput(Enum):
    OFF = 'off'
    ON = 'on'


def load_cohort() -> pd.DataFrame:
    """case_admission_id, split, first_sample_date (stored t0, END patients only)."""
    X_train, X_val, y_train, y_val = torch.load(TRAIN_PATH, map_location='cpu', weights_only=False)[0]
    X_test, y_test = torch.load(TEST_PATH, map_location='cpu', weights_only=False)

    cohort = pd.concat([
        pd.DataFrame({'case_admission_id': np.concatenate([X_train[:, 0, 0, 0], X_val[:, 0, 0, 0]]),
                      'split': SPLIT_DERIVATION}),
        pd.DataFrame({'case_admission_id': X_test[:, 0, 0, 0], 'split': SPLIT_TEST}),
    ], ignore_index=True)

    # stored t0 is identical across a patient's END events
    y_all = pd.concat([y_train, y_val, y_test], ignore_index=True)
    stored = y_all[['case_admission_id', 'first_sample_date']].drop_duplicates('case_admission_id')
    return cohort.merge(stored, on='case_admission_id', how='left')


def nihss_intervals(nihss: pd.DataFrame) -> pd.DataFrame:
    """Intervals (h) between consecutive distinct NIHSS timestamps; period = 24-h block of the later one."""
    nihss = nihss.drop_duplicates().sort_values(['case_admission_id', 'relative_hour'])
    nihss['interval_h'] = nihss.groupby('case_admission_id').relative_hour.diff()
    intervals = nihss.dropna(subset=['interval_h']).copy()
    intervals['period'] = period_of(intervals.relative_hour)
    return intervals


def period_of(hours: pd.Series) -> pd.Series:
    # 72.0 exactly belongs to the last period (window is inclusive)
    return (np.minimum(hours, TIME_RANGE_H - 1e-9) // PERIOD_H).astype(int)


def period_label(period: int) -> str:
    return f'{period * PERIOD_H}-{(period + 1) * PERIOD_H}h'


def _q(s: pd.Series) -> str:
    return f'{s.median():.2f} [{s.quantile(.25):.2f}-{s.quantile(.75):.2f}]'


def summarise(nihss: pd.DataFrame, intervals: pd.DataFrame, cids: list) -> pd.DataFrame:
    """
    Per scope (overall, each 24-h period):
      - pooled interval median [IQR] (all intervals)
      - per-patient median interval, then median [IQR] across patients
      - assessments per patient median [IQR] (all patients, zeros included)
      - % patients with >= 1 assessment
    """
    n_patients = len(cids)
    nihss = nihss.drop_duplicates().assign(period=lambda d: period_of(d.relative_hour))
    scopes = [('0-72h', nihss, intervals)] + [
        (period_label(p), nihss[nihss.period == p], intervals[intervals.period == p])
        for p in range(TIME_RANGE_H // PERIOD_H)]

    rows = []
    for name, n_df, i_df in scopes:
        counts = n_df.groupby('case_admission_id').size().reindex(cids, fill_value=0)
        per_patient_median = i_df.groupby('case_admission_id').interval_h.median()
        rows.append({
            'scope': name,
            'n_patients': n_patients,
            'n_assessments': len(n_df),
            'pct_patients_with_nihss': 100 * (counts > 0).mean(),
            'assessments_per_patient_median_iqr': _q(counts),
            'assessments_per_patient_mean': counts.mean(),
            'n_intervals': len(i_df),
            'pooled_interval_h_median_iqr': _q(i_df.interval_h),
            'n_patients_with_interval': len(per_patient_median),
            'per_patient_median_interval_h_median_iqr': _q(per_patient_median),
        })
    return pd.DataFrame(rows)


def plot_interval_over_time(intervals: pd.DataFrame, output_dir: str, tiff: TiffOutput = TiffOutput.OFF):
    """Interval since previous NIHSS: median dot + IQR error bar per 6-h bin (main-paper style)."""
    bins = np.arange(0, TIME_RANGE_H + PLOT_BIN_H, PLOT_BIN_H)
    binned = intervals.assign(b=pd.cut(np.minimum(intervals.relative_hour, TIME_RANGE_H - 1e-9), bins, right=False))
    stats = binned.groupby('b', observed=False).interval_h.quantile([.25, .5, .75]).unstack()
    centres = bins[:-1] + PLOT_BIN_H / 2

    setup_theme(figsize=FIGSIZE)
    fig, ax = plt.subplots()
    ax.errorbar(centres, stats[.5], yerr=[stats[.5] - stats[.25], stats[.75] - stats[.5]],
                fmt='o', color=COLOR_XGB, capsize=4, label='Median [interquartile range]')

    # separate the 24-h periods reported in the summary table
    for boundary in range(PERIOD_H, TIME_RANGE_H, PERIOD_H):
        ax.axvline(boundary, color='grey', linewidth=1, linestyle='--')

    ax.set_xlabel('Time after admission (hours)', fontsize=STANDALONE_LABEL)
    ax.set_ylabel('Interval since previous NIHSS (hours)', fontsize=STANDALONE_LABEL)
    ax.tick_params('x', labelsize=STANDALONE_TICK)
    ax.tick_params('y', labelsize=STANDALONE_TICK)
    ax.set_xlim(0, TIME_RANGE_H)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(PERIOD_H / 2))
    ax.legend()

    # TIFF only on request (large files); save_figure writes SVG + TIFF
    if tiff == TiffOutput.ON:
        save_figure(fig, output_dir, FIGURE_STEM)
    else:
        fig.savefig(os.path.join(output_dir, f'{FIGURE_STEM}.svg'), bbox_inches='tight', format='svg', dpi=SVG_DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='NIHSS ascertainment frequency (derivation + test)')
    parser.add_argument('--plot_only', action='store_true',
                        help='Redraw the figure from the saved nihss_intervals.csv (skips raw data loading)')
    parser.add_argument('--tiff', action='store_true', help='Also save the figure as TIFF (off by default)')
    args = parser.parse_args()
    tiff = TiffOutput.ON if args.tiff else TiffOutput.OFF

    if args.plot_only:
        plot_interval_over_time(pd.read_csv(os.path.join(OUTPUT_DIR, INTERVALS_FILE)), OUTPUT_DIR, tiff)
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. cohort + t0
    cohort = load_cohort()
    cids = set(cohort.case_admission_id)
    print(f'Cohort: {len(cids)} admissions', cohort.split.value_counts().to_dict())

    raw = load_raw_measurements(RAW_DIR, cids)
    t0_df = align_t0(raw, compute_t0(raw), load_preprocessed_bins(FEATURES_PATH),
                     cohort[['case_admission_id', 'first_sample_date']].dropna())
    t0_df.to_csv(os.path.join(OUTPUT_DIR, 't0_all_patients.csv'), index=False)
    print('t0 source:', t0_df.t0_source.value_counts().to_dict(),
          f'| missing (no raw samples): {len(cids - set(t0_df.case_admission_id))}')

    # unresolved t0 kept: alignment still gives best guess; reported for transparency
    t0 = t0_df[['case_admission_id', 't0']]

    # 2. NIHSS within 0-72h
    nihss = relative_nihss(raw, t0)
    intervals = nihss_intervals(nihss)
    intervals.merge(cohort[['case_admission_id', 'split']], on='case_admission_id') \
        .to_csv(os.path.join(OUTPUT_DIR, INTERVALS_FILE), index=False)

    # 3. summaries: overall cohort, then per split
    summaries = []
    for split_name, split_cids in [('all', cohort.case_admission_id),
                                   (SPLIT_DERIVATION, cohort[cohort.split == SPLIT_DERIVATION].case_admission_id),
                                   (SPLIT_TEST, cohort[cohort.split == SPLIT_TEST].case_admission_id)]:
        split_cids = list(split_cids)
        s = summarise(nihss[nihss.case_admission_id.isin(split_cids)],
                      intervals[intervals.case_admission_id.isin(split_cids)], split_cids)
        summaries.append(s.assign(split=split_name))
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(os.path.join(OUTPUT_DIR, 'nihss_ascertainment_summary.csv'), index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', None):
        print(summary)

    # 4. figure (all patients)
    plot_interval_over_time(intervals, OUTPUT_DIR, tiff)
    print(f'Saved to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
