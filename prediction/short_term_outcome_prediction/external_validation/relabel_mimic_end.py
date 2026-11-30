"""Sensitivity analysis: keep MIMIC END labels only for cases confirmed by clinical note review.

END cases whose note-review verdict is not in --keep_verdicts ("unconfirmed") are handled by --unconfirmed:
    relabel_negative  lose all END events, stay in the cohort as non-END patients
    exclude           removed from the cohort (features and labels)
Patients without derived END (negative controls) are always kept.

    mimic_test_data.pth (X, y_end_events) + deterioration_log_final.csv  ->  relabelled .pth
"""
import argparse
import os
from enum import Enum

import pandas as pd
import torch as ch


class Verdict(Enum):
    YES = 'YES'
    UNCLEAR = 'UNCLEAR'
    NO = 'NO'
    NOT_DOCUMENTED = 'NOT_DOCUMENTED'


class UnconfirmedHandling(Enum):
    RELABEL_NEGATIVE = 'relabel_negative'
    EXCLUDE = 'exclude'


def relabel(test_data_path: str, review_log_path: str, keep_verdicts: list, unconfirmed: UnconfirmedHandling,
            output_path: str) -> None:
    X, y = ch.load(test_data_path, weights_only=False)
    review = pd.read_csv(review_log_path)

    kept_cases = set(review.loc[review.final_verdict.isin([v.value for v in keep_verdicts]), 'case_admission_id'])
    unconfirmed_cases = set(review.case_admission_id) - kept_cases
    y_relabelled = y[y.case_admission_id.isin(kept_cases)]

    # X[:, 0, 0, 0] holds case_admission_id
    if unconfirmed == UnconfirmedHandling.EXCLUDE:
        X = X[~pd.Series(X[:, 0, 0, 0]).isin(unconfirmed_cases).values]

    print(f'END patients: {y.case_admission_id.nunique()} -> {y_relabelled.case_admission_id.nunique()} '
          f'(of {X.shape[0]}); END events: {len(y)} -> {len(y_relabelled)}')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    ch.save((X, y_relabelled), output_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-d', '--test_data_path', required=True, help='Original MIMIC test data .pth')
    parser.add_argument('-r', '--review_log_path', required=True, help='deterioration_log_final.csv from note review')
    parser.add_argument('-k', '--keep_verdicts', nargs='+', default=[Verdict.YES.value, Verdict.UNCLEAR.value],
                        choices=[v.value for v in Verdict], help='Verdicts whose END labels are kept')
    parser.add_argument('-u', '--unconfirmed', default=UnconfirmedHandling.RELABEL_NEGATIVE.value,
                        choices=[u.value for u in UnconfirmedHandling], help='Handling of unconfirmed END cases')
    parser.add_argument('-o', '--output_path', required=True)
    args = parser.parse_args()

    relabel(args.test_data_path, args.review_log_path, [Verdict(v) for v in args.keep_verdicts],
            UnconfirmedHandling(args.unconfirmed), args.output_path)
