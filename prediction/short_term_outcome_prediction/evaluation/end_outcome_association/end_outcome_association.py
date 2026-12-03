"""
Association between END and outcome in MIMIC (Reviewer 3, comment 7: is MIMIC END real or NIHSS noise?).

    t0                         t0 + 72 h (landmark)
    |---- END window (72 h) ----|------------------------> outcome
    deaths before the landmark are excluded (immortal-time bias: early deaths have less time to show END)

Per outcome: logistic regression, crude (outcome ~ END) and adjusted (outcome ~ END + age + NIHSS + GCS).
Covariates are z-scored hour-0 model inputs -> per-SD adjustment.
"""
import argparse
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

from prediction.short_term_outcome_prediction.evaluation.end_outcome_association.mimic_outcomes import \
    load_mimic_stays, COVARIATES, IN_HOSPITAL_DEATH, DEATH_3M, UNFAVOURABLE_DISCHARGE

LANDMARK_H = 72
OUTCOMES = [IN_HOSPITAL_DEATH, DEATH_3M, UNFAVOURABLE_DISCHARGE]
EXPOSURE = 'end'


def apply_landmark(stays: pd.DataFrame, landmark_h: int = LANDMARK_H) -> pd.DataFrame:
    """Keep stays alive at t0 + landmark_h (no deathtime, or death at/after the landmark)."""
    landmark = stays.t0 + pd.Timedelta(hours=landmark_h)
    return stays[stays.deathtime.isna() | (stays.deathtime >= landmark)]


def fit_end_odds_ratio(df: pd.DataFrame, outcome: str, covariates: list) -> dict:
    """OR of END for outcome (95% CI, p), adjusted for covariates (empty list -> crude)."""
    X = sm.add_constant(df[[EXPOSURE] + covariates].astype(float))
    fit = sm.Logit(df[outcome].astype(float), X).fit(disp=0)
    low, high = np.exp(fit.conf_int().loc[EXPOSURE])
    return {'or': np.exp(fit.params[EXPOSURE]), 'ci_low': low, 'ci_high': high, 'p': fit.pvalues[EXPOSURE]}


def associate(stays: pd.DataFrame) -> pd.DataFrame:
    """One row per outcome: n, events by END group, crude OR, aOR."""
    rows = []
    for outcome in OUTCOMES:
        df = stays.dropna(subset=[outcome])
        crude = fit_end_odds_ratio(df, outcome, [])
        adjusted = fit_end_odds_ratio(df, outcome, COVARIATES)

        end, no_end = df[df[EXPOSURE] == 1], df[df[EXPOSURE] == 0]
        rows.append({
            'outcome': outcome, 'n': len(df),
            'events_end': f'{int(end[outcome].sum())}/{len(end)}',
            'events_no_end': f'{int(no_end[outcome].sum())}/{len(no_end)}',
            **{f'crude_{k}': v for k, v in crude.items()},
            **{f'adjusted_{k}': v for k, v in adjusted.items()},
        })
    return pd.DataFrame(rows)


def cohort_flow(stays: pd.DataFrame, analysed: pd.DataFrame) -> pd.DataFrame:
    rows = [('cohort', len(stays)),
            (f'died before {LANDMARK_H} h landmark', len(stays) - len(analysed)),
            ('analysed', len(analysed)),
            ('analysed with END', int(analysed[EXPOSURE].sum()))]
    rows += [(f'{outcome}: outcome unavailable', int(analysed[outcome].isna().sum())) for outcome in OUTCOMES]
    return pd.DataFrame(rows, columns=['step', 'n'])


def _format_or(row: pd.Series, prefix: str) -> str:
    """e.g. '2.17 (1.10–4.28), p = 0.025'"""
    return (f"{row[f'{prefix}_or']:.2f} ({row[f'{prefix}_ci_low']:.2f}–{row[f'{prefix}_ci_high']:.2f}), "
            f"p = {row[f'{prefix}_p']:.3f}")


METHODS = f"""# Methods: association of END with outcome (MIMIC)

To assess whether END ascertained in MIMIC reflects clinically meaningful deterioration, we tested its \
association with outcome. The unit of analysis was the ICU stay; exposure was any END within the 72 h \
observation window. Outcomes were in-hospital death (primary), death within 3 months of admission and \
unfavourable discharge (death, hospice, skilled nursing, long-term care or intermediate care facility vs. \
home or rehabilitation; other destinations excluded). To avoid immortal-time bias, the analysis used a \
{LANDMARK_H} h landmark: patients who died before the end of the observation window were excluded. Time zero \
was the start of ICU monitoring (ICU admission time when unavailable). Odds ratios were estimated by logistic \
regression, crude and adjusted for age, NIHSS and Glasgow Coma Scale at hour 0 (standardised).
"""


def results_markdown(association: pd.DataFrame, flow: pd.DataFrame) -> str:
    flow = flow.set_index('step').n
    lines = ['# Results: association of END with outcome (MIMIC)', '',
             f"Of {flow['cohort']} patients, {flow[f'died before {LANDMARK_H} h landmark']} died before the "
             f"{LANDMARK_H} h landmark; {flow['analysed']} were analysed, {flow['analysed with END']} with END.", '',
             '| Outcome | n | Events END | Events no END | Crude OR (95% CI) | Adjusted OR (95% CI) |',
             '|---|---|---|---|---|---|']
    lines += [f"| {r.outcome} | {r.n} | {r.events_end} | {r.events_no_end} | {_format_or(r, 'crude')} | "
              f"{_format_or(r, 'adjusted')} |" for _, r in association.iterrows()]
    return '\n'.join(lines) + '\n'


def run(mimic_dir: str, mimiciii_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    stays = load_mimic_stays(mimic_dir, mimiciii_dir)
    analysed = apply_landmark(stays)

    association = associate(analysed)
    flow = cohort_flow(stays, analysed)

    association.to_csv(os.path.join(output_dir, 'association.csv'), index=False)
    flow.to_csv(os.path.join(output_dir, 'cohort_flow.csv'), index=False)
    with open(os.path.join(output_dir, 'methods_end_outcome_association.md'), 'w') as f:
        f.write(METHODS)
    with open(os.path.join(output_dir, 'results_end_outcome_association.md'), 'w') as f:
        f.write(results_markdown(association, flow))

    print(flow.to_string(index=False))
    print(association.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--mimic_dir', required=True, help='MIMIC preprocessing output (mimic_prepro_*)')
    parser.add_argument('-r', '--mimiciii_dir', required=True, help='raw MIMIC-III CSVs (ADMISSIONS, ICUSTAYS)')
    parser.add_argument('-o', '--output_dir', required=True)
    args = parser.parse_args()
    run(args.mimic_dir, args.mimiciii_dir, args.output_dir)
