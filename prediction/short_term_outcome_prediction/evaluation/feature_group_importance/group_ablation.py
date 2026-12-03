"""
Feature-group ablation of the END XGB model (reviewer response: static vs dynamic importance).

    training patients (fold 0 train + val, as retrain_on_all_data)
        |-- aggregate (1134 columns) --> drop columns of the ablated groups (timestep_idx always kept)
        |-- final config, retrained per variant (FULL retrained too: same training noise as ablations)
        '-- internal test: AUROC / AUPRC, patient-bootstrap CI, paired delta vs FULL

Attribution-free complement to SHAP: correlated groups share credit in SHAP, ablation measures
what the model loses without a group.
"""
import argparse
import json
import os
from enum import Enum

import numpy as np
import pandas as pd
import torch as ch
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

from prediction.short_term_outcome_prediction.evaluation.baseline_model.model_comparison import \
    paired_cluster_bootstrap
from prediction.short_term_outcome_prediction.evaluation.feature_group_importance.feature_groups import \
    ClinicalGroup, Dynamics, column_group, column_dynamics
from prediction.short_term_outcome_prediction.evaluation.first_event.first_event_evaluation import \
    _xgb_params, _aggregate, _metrics_with_ci, SEED
from prediction.short_term_outcome_prediction.figures.shap_utils import build_feature_names
from prediction.utils.utils import ensure_dir

FULL_PROB = 'prob_full'
RESULTS_FILE = 'group_ablation_results.csv'
PREDICTIONS_FILE = 'group_ablation_predictions.csv'


class Variant(str, Enum):
    FULL = 'All features'
    NO_IMAGING = 'Without imaging'
    NO_NIHSS = 'Without NIHSS'
    NO_VITALS = 'Without vital signs'
    NO_LABS = 'Without laboratory'
    STATIC_ONLY = 'Static only'
    DYNAMIC_ONLY = 'Dynamic only'


def dropped(column: str, variant: Variant) -> bool:
    """True if the column is removed in this variant."""
    group, dynamics = column_group(column), column_dynamics(column)
    if dynamics == Dynamics.TIME:
        return False

    rules = {
        Variant.FULL: False,
        Variant.NO_IMAGING: group == ClinicalGroup.IMAGING,
        Variant.NO_NIHSS: group == ClinicalGroup.NIHSS,
        Variant.NO_VITALS: group == ClinicalGroup.VITALS,
        Variant.NO_LABS: group == ClinicalGroup.LABS,
        Variant.STATIC_ONLY: dynamics == Dynamics.DYNAMIC,
        Variant.DYNAMIC_ONLY: dynamics == Dynamics.STATIC,
    }
    return rules[variant]


def kept_columns(columns: list, variant: Variant) -> np.ndarray:
    return np.array([i for i, c in enumerate(columns) if not dropped(c, variant)])


def _prepare(X: np.ndarray, y_df: pd.DataFrame, config: dict) -> tuple:
    """Aggregated rows + (cid, ts, y_true) index frame."""
    data, labels = _aggregate(X, y_df, config)
    index = pd.DataFrame({
        'case_admission_id': np.concatenate([np.full(len(l), cid) for cid, l in zip(X[:, 0, 0, 0], labels)]),
        'ts': np.concatenate([np.arange(len(l)) for l in labels]),
        'y_true': np.concatenate(labels),
    })
    return np.concatenate(data), index


def run(splits_path: str, test_data_path: str, model_dir: str, output_dir: str):
    with open(os.path.join(model_dir, 'final_model_config.json')) as f:
        config = json.load(f)

    # training = all CV patients, as the final model
    X_train, X_val, y_train, y_val = ch.load(splits_path, weights_only=False)[0]
    train_data, train_index = _prepare(np.concatenate([X_train, X_val]), pd.concat([y_train, y_val]), config)
    X_test, y_test = ch.load(test_data_path, weights_only=False)
    test_data, preds = _prepare(X_test, y_test, config)

    columns, _ = build_feature_names(X_test, config.get('add_lag_features', False),
                                     config.get('add_rolling_features', False))
    assert len(columns) == train_data.shape[1], 'column names do not match aggregated data'

    # one retrained model per variant
    params = _xgb_params(config)
    for variant in Variant:
        keep = kept_columns(columns, variant)
        scaler = StandardScaler()
        model = xgb.XGBClassifier(**params)
        model.fit(scaler.fit_transform(train_data[:, keep]), train_index.y_true.values, verbose=False)
        preds[variant.name] = model.predict_proba(scaler.transform(test_data[:, keep]))[:, 1]
        print(f'{variant.value}: {len(keep)} columns')

    ensure_dir(output_dir)
    preds.to_csv(os.path.join(output_dir, PREDICTIONS_FILE), index=False)

    # absolute metrics + paired delta vs FULL
    rows = []
    for variant in Variant:
        metrics = _metrics_with_ci(preds.assign(y_prob=preds[variant.name]), {'none': 0.5},
                                   np.random.default_rng(SEED))
        metrics = metrics[metrics.metric.isin(['auroc', 'auprc'])]
        delta = paired_cluster_bootstrap(preds, variant.name, Variant.FULL.name, np.random.default_rng(SEED))
        for _, m in metrics.iterrows():
            d = delta[delta.metric == m.metric].iloc[0]
            rows.append({'variant': variant.value, 'metric': m.metric, 'value': m.value,
                         'ci_low': m.ci_low, 'ci_high': m.ci_high, 'delta_vs_full': d.delta,
                         'delta_ci_low': d.ci_low, 'delta_ci_high': d.ci_high, 'delta_p': d.p_value,
                         'n_columns': len(kept_columns(columns, variant))})

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(output_dir, RESULTS_FILE), index=False)
    print(results.to_string())
    return results


def main():
    parser = argparse.ArgumentParser(description='Feature-group ablation of the END XGB model')
    parser.add_argument('--splits_path', required=True)
    parser.add_argument('--test_data_path', required=True)
    parser.add_argument('--model_dir', required=True, help='Directory with final_model_config.json')
    parser.add_argument('-o', '--output_dir', required=True)
    args = parser.parse_args()
    run(args.splits_path, args.test_data_path, args.model_dir, args.output_dir)


if __name__ == '__main__':
    main()
