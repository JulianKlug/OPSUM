"""External validation tables: original MIMIC END labels vs note-verified labels (sensitivity analyses).

Same formats as Supplemental Table 3 (performance) and Supplemental Table 4 (paired comparison).
Reads the outputs of external_validation/validate_xgb.py, validate_lr.py and compare_models.py.
Writes CSV + DOCX into TABLES_DIR.
"""
import os

import docx
import pandas as pd

EXTERNAL_DIR = '/mnt/data1/klug/output/opsum/short_term_outcomes/end_with_imaging/external_validation'
SENSITIVITY_DIR = os.path.join(EXTERNAL_DIR, 'sensitivity_note_verified')
SENSITIVITY_EXCLUDED_DIR = os.path.join(EXTERNAL_DIR, 'sensitivity_note_verified_excluded')
TABLES_DIR = os.path.join(EXTERNAL_DIR, 'sensitivity_tables')

# Label set -> results dir; patient counts from relabel_mimic_end.py
LABEL_SETS = {
    'Original labels (139/247 patients with END)': EXTERNAL_DIR,
    'Note-verified labels, unconfirmed END relabeled as no END (87/247 patients with END)': SENSITIVITY_DIR,
    'Note-verified labels, unconfirmed END excluded (87/195 patients with END)': SENSITIVITY_EXCLUDED_DIR,
}

# Thresholds as in the original external validation report:
# XGBoost at Youden's J cut-off from development data, LR at default 0.5 (no tuned threshold exists)
MODELS = {
    'Adapted XGBoost': ('xgb', 'youden_j'),
    'Logistic regression': ('lr', 'default_0.5'),
}

TABLE3_COLUMNS = {
    'auroc': 'ROC AUC', 'mcc': "Matthew's Coefficient", 'auprc': 'AUPRC', 'precision': 'Precision (PPV)',
    'recall': 'Recall (Sensitivity)', 'specificity': 'Specificity', 'npv': 'NPV',
}
TABLE4_METRICS = {'auroc': 'ROC AUC', 'mcc': 'MCC', 'auprc': 'AUPRC'}


def table3_rows() -> list:
    # One section header per label set, then one row per model: "point (lower-upper)"
    rows = []
    for label_set, results_dir in LABEL_SETS.items():
        rows.append([label_set] * (len(TABLE3_COLUMNS) + 1))
        for model_label, (model_dir, threshold_name) in MODELS.items():
            results = pd.read_csv(os.path.join(results_dir, model_dir, 'test_results.csv'))
            results = results[results.threshold_name == threshold_name].set_index('metric')
            cells = [f'{r.point_estimate:.3f} ({r.lower_ci:.3f}-{r.upper_ci:.3f})'
                     for r in (results.loc[m] for m in TABLE3_COLUMNS)]
            rows.append([model_label, *cells])
    return rows


def table4_rows() -> list:
    rows = []
    for label_set, results_dir in LABEL_SETS.items():
        rows.append([label_set] * 5)
        comparison = pd.read_csv(os.path.join(results_dir, 'comparison', 'model_comparison_test.csv')).set_index('metric')
        for metric, metric_label in TABLE4_METRICS.items():
            r = comparison.loc[metric]
            rows.append([metric_label, f'{r.XGB:.4f}', f'{r.LR:.4f}',
                         f'{r["diff"]:.4f} ({r.lower_ci:.4f} - {r.upper_ci:.4f})', r.p_value])
    return rows


def add_table(document: docx.Document, header: list, rows: list) -> None:
    # Section rows (all cells identical) are merged across the full width
    table = document.add_table(rows=1, cols=len(header))
    table.style = 'Table Grid'
    for cell, text in zip(table.rows[0].cells, header):
        cell.text = text

    for row in rows:
        cells = table.add_row().cells
        if len(set(row)) == 1:
            merged = cells[0].merge(cells[-1])
            merged.text = row[0]
            continue

        for cell, text in zip(cells, row):
            cell.text = text


def main() -> None:
    table3_header = ['Model', *TABLE3_COLUMNS.values()]
    table4_header = ['Metric', 'Adapted XGBoost', 'Logistic Regression', 'Difference (95% CI)', 'p-value']
    table3, table4 = table3_rows(), table4_rows()
    os.makedirs(TABLES_DIR, exist_ok=True)

    pd.DataFrame(table3, columns=table3_header).to_csv(os.path.join(TABLES_DIR, 'table3_format_performance.csv'), index=False)
    pd.DataFrame(table4, columns=table4_header).to_csv(os.path.join(TABLES_DIR, 'table4_format_comparison.csv'), index=False)

    document = docx.Document()
    document.add_paragraph(
        'Sensitivity analysis, external validation (MIMIC-III). Model performance for the real-time prediction of '
        'END in the subsequent 6 hours, with original labels and with END labels restricted to patients whose END '
        'was supported by clinical note review. Unconfirmed END patients were either relabeled as patients without '
        'END or excluded; patients without derived END were always kept. Stratified hour-level bootstrap (1,000 samples). Adapted XGBoost at '
        "the Youden's J cut-off selected on development data (0.24); logistic regression at 0.5.")
    add_table(document, table3_header, table3)

    document.add_paragraph()
    document.add_paragraph(
        'Comparison of model performance. Paired stratified hour-level bootstrap (10,000 samples); MCC at 0.5 for '
        'both models, as in the original external validation.')
    add_table(document, table4_header, table4)

    document.save(os.path.join(TABLES_DIR, 'end_sensitivity_tables.docx'))
    for row in table3 + [[]] + table4:
        print(' | '.join(row))


if __name__ == '__main__':
    main()
