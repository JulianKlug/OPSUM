import pytest

from prediction.short_term_outcome_prediction.evaluation.feature_group_importance.feature_groups import \
    ClinicalGroup, Dynamics, column_group, column_dynamics, raw_feature_group
from prediction.short_term_outcome_prediction.evaluation.feature_group_importance.group_ablation import \
    Variant, kept_columns


@pytest.mark.parametrize('column, group', [
    ('rolling_std_glucose', ClinicalGroup.LABS),
    ('min_median_NIHSS', ClinicalGroup.NIHSS),
    ('diff_max_systolic_blood_pressure', ClinicalGroup.VITALS),
    ('lag2_cbf_lt_30', ClinicalGroup.IMAGING),
    ('avg_categorical_ivt_<90min', ClinicalGroup.PRESENTATION),
    ('prestroke_disability_(rankin)_3.0', ClinicalGroup.HISTORY),
    ('timestep_idx', ClinicalGroup.TIME),
    ('avg_Glasgow Coma Scale', ClinicalGroup.VITALS),
    ('weight', ClinicalGroup.VITALS),
])
def test_column_group(column, group):
    assert column_group(column) == group


def test_imaging_is_static():
    assert column_dynamics('max_tmax_gt_6') == Dynamics.STATIC


def test_unknown_feature_raises():
    with pytest.raises(KeyError):
        raw_feature_group('unknown_lab')


def test_ablation_keeps_time_index():
    # columns: imaging, NIHSS, age, time
    columns = ['cbf_lt_30', 'median_NIHSS', 'age', 'timestep_idx']
    assert kept_columns(columns, Variant.NO_IMAGING).tolist() == [1, 2, 3]
    assert kept_columns(columns, Variant.STATIC_ONLY).tolist() == [0, 2, 3]
    assert kept_columns(columns, Variant.DYNAMIC_ONLY).tolist() == [1, 3]
