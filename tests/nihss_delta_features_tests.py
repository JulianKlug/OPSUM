import numpy as np
import pandas as pd

from prediction.short_term_outcome_prediction.timeseries_decomposition import aggregate_and_label_timeseries, \
    NIHSS_FEATURE_NAME
from prediction.utils.utils import aggregate_features_over_time

N_TS = 72
NIHSS_STD = 5.0
NIHSS_POINT = 1 / NIHSS_STD
NIHSS_MEAN = 4.0
FEATURE_NAMES = ['age', NIHSS_FEATURE_NAME]
NIHSS_INDEX = FEATURE_NAMES.index(NIHSS_FEATURE_NAME)
# Raw NIHSS points for first hours, last value held until N_TS
# baseline: 5 -> 3 -> rise to 7 (END, reset) -> 9 (delta 2) -> 11 (delta 4, END, reset) -> 10 (new min)
RAW_NIHSS_HEAD = [5, 5, 3, 3, 7, 7, 9, 11, 11, 10]
DELTA_FEATURES = ['delta_to_cummin', 'delta_to_baseline', 'hours_since_change', 'n_changes']


def _raw_nihss():
    raw = np.full(N_TS, RAW_NIHSS_HEAD[-1], dtype=float)
    raw[:len(RAW_NIHSS_HEAD)] = RAW_NIHSS_HEAD
    return raw


def _features(raw_nihss):
    # (1, N_TS, n_features), NIHSS normalised as in preprocessing
    x = np.zeros((1, N_TS, len(FEATURE_NAMES)), dtype='float32')
    x[0, :, NIHSS_INDEX] = (raw_nihss - NIHSS_MEAN) / NIHSS_STD
    return x


def _delta_features(raw_nihss):
    # Last 4 columns of aggregated output, NIHSS deltas converted back to points
    out, _ = aggregate_features_over_time(_features(raw_nihss), np.array([None]),
                                          add_nihss_delta_features=True,
                                          nihss_index=NIHSS_INDEX, nihss_point=NIHSS_POINT)
    delta = out[:, -len(DELTA_FEATURES):].copy()
    delta[:, :2] /= NIHSS_POINT
    return pd.DataFrame(delta, columns=DELTA_FEATURES)


def _timeseries_4d(raw_nihss):
    # Split-array layout: (n_samples, n_ts, n_features, [cid, ts, name, value])
    ts = np.empty((1, N_TS, len(FEATURE_NAMES), 4), dtype=object)
    ts[..., 0] = 1
    ts[..., 1] = np.arange(N_TS)[None, :, None]
    ts[..., 2] = np.array(FEATURE_NAMES)[None, None, :]
    ts[..., 3] = _features(raw_nihss)
    return ts


def test_delta_to_cummin():
    head = _delta_features(_raw_nihss()).delta_to_cummin.values[:len(RAW_NIHSS_HEAD)]
    np.testing.assert_allclose(head, [0, 0, 0, 0, 4, 4, 6, 8, 8, 7], atol=1e-4)


def test_delta_to_baseline_resets_after_end_sized_rise():
    head = _delta_features(_raw_nihss()).delta_to_baseline.values[:len(RAW_NIHSS_HEAD)]
    np.testing.assert_allclose(head, [0, 0, 0, 0, 4, 0, 2, 4, 0, 0], atol=1e-4)


def test_hours_since_change():
    values = _delta_features(_raw_nihss()).hours_since_change.values
    np.testing.assert_array_equal(values[:len(RAW_NIHSS_HEAD)], [0, 1, 0, 1, 0, 1, 0, 0, 1, 0])
    assert values[-1] == N_TS - len(RAW_NIHSS_HEAD)


def test_n_changes():
    values = _delta_features(_raw_nihss()).n_changes.values
    np.testing.assert_array_equal(values[:len(RAW_NIHSS_HEAD)], [0, 0, 1, 1, 2, 2, 3, 4, 4, 5])
    assert values[-1] == 5


def test_no_look_ahead():
    # Altering NIHSS from hour CUT on must not change feature rows before CUT
    cut = 6
    raw = _raw_nihss()
    altered = raw.copy()
    altered[cut:] = 20

    original = aggregate_features_over_time(_features(raw), np.array([None]), add_lag_features=True,
                                            add_rolling_features=True, add_nihss_delta_features=True,
                                            nihss_index=NIHSS_INDEX, nihss_point=NIHSS_POINT)[0]
    modified = aggregate_features_over_time(_features(altered), np.array([None]), add_lag_features=True,
                                            add_rolling_features=True, add_nihss_delta_features=True,
                                            nihss_index=NIHSS_INDEX, nihss_point=NIHSS_POINT)[0]

    np.testing.assert_array_equal(original[:cut], modified[:cut])
    assert not np.array_equal(original[cut:], modified[cut:])


def test_flag_off_unchanged():
    # Flag off: identical to call without new arguments; flag on: 4 extra columns appended
    ts = _timeseries_4d(_raw_nihss())
    y_df = pd.DataFrame({'case_admission_id': [1], 'relative_sample_date_hourly_cat': [4]})

    baseline, _ = aggregate_and_label_timeseries(ts, y_df)
    flag_off, _ = aggregate_and_label_timeseries(ts, y_df, add_nihss_delta_features=False, nihss_std=NIHSS_STD)
    flag_on, _ = aggregate_and_label_timeseries(ts, y_df, add_nihss_delta_features=True, nihss_std=NIHSS_STD)

    np.testing.assert_array_equal(baseline[0], flag_off[0])
    assert flag_on[0].shape[1] == baseline[0].shape[1] + len(DELTA_FEATURES)
    np.testing.assert_array_equal(flag_on[0][:, :baseline[0].shape[1]], baseline[0])
