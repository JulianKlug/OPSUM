import pandas as pd

from prediction.short_term_outcome_prediction.evaluation.end_outcome_association.end_outcome_association import \
    apply_landmark
from prediction.short_term_outcome_prediction.evaluation.end_outcome_association.mimic_outcomes import \
    categorise_discharge, end_per_stay, END_LABEL

T0 = pd.Timestamp('2150-01-01 00:00')


def test_discharge_categories():
    locations = pd.Series(['HOME', 'REHAB/DISTINCT PART HOSP', 'SNF', 'DEAD/EXPIRED', 'SHORT TERM HOSPITAL'])
    assert categorise_discharge(locations).tolist() == \
        ['favourable', 'favourable', 'unfavourable', 'unfavourable', 'other']


def test_landmark_excludes_death_before_72h():
    stays = pd.DataFrame({'t0': T0, 'deathtime': [T0 + pd.Timedelta(hours=71), T0 + pd.Timedelta(hours=73), pd.NaT]},
                         index=['died_71h', 'died_73h', 'alive'])
    assert apply_landmark(stays).index.tolist() == ['died_73h', 'alive']


def test_end_flag_one_per_stay():
    # p1: two END events -> one stay with END; p2: none
    events = pd.DataFrame({'case_admission_id': ['p1', 'p1'], 'outcome_label': END_LABEL,
                           'first_sample_date': str(T0)})
    stays = end_per_stay(['p1', 'p2'], events)
    assert stays.end.tolist() == [1, 0]
    assert stays.t0['p1'] == T0 and pd.isna(stays.t0['p2'])
