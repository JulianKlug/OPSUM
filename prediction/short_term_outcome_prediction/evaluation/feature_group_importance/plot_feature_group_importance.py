"""
Candidate supplementary figures: static (admission) vs dynamic feature importance (reviewer response).

    SHAP (533 patients x 72 h x 1134 columns, final XGB) --|abs|--> grouped by feature_groups.py
        S0 static_vs_dynamic   sum |SHAP| and sum / (n_columns x n_timesteps)
        S1 clinical_groups     share of total |SHAP| and per-column mean, per clinical group
        S2 beeswarm_imaging    Figure 3 beeswarm + imaging features forced in, overall rank annotated
        S3 groups_over_time    group |SHAP| per hour since admission (absolute and share)
        S4 ablation            test AUROC when retrained without a group (group_ablation.py)
        S5 dependence          core volume vs NIHSS vs glucose SHAP on a shared axis
        S6 feature_rank        every feature's mean |SHAP|, log scale, coloured by group

Run with the figures directory on PYTHONPATH (plot_shap_beeswarm imports plot_config as top-level module):
    PYTHONPATH=/home/klug/opsum:/home/klug/opsum/prediction/short_term_outcome_prediction/figures python ...
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from prediction.short_term_outcome_prediction.evaluation.feature_group_importance.feature_groups import \
    ClinicalGroup, Dynamics, GROUP_DYNAMICS, column_group, column_dynamics, raw_feature_group
from prediction.short_term_outcome_prediction.evaluation.feature_group_importance.group_ablation import \
    RESULTS_FILE, Variant
from prediction.short_term_outcome_prediction.figures.plot_config import \
    PUB_TICK, PUB_LABEL, PUB_SUBPLOT_NUM, CM, COLOR_XGB, COLOR_LR, setup_theme, save_figure
from prediction.short_term_outcome_prediction.figures.plot_shap_beeswarm import _plot_beeswarm
from prediction.short_term_outcome_prediction.figures.plot_shap_imaging import IMAGING_DISPLAY_NAMES
from prediction.short_term_outcome_prediction.figures.shap_utils import \
    load_shap_and_test_data, build_feature_names, strip_to_base_name, select_top_predictors, \
    prepare_individual_obs_df, format_feature_name

# main-paper colors: static = XGB blue shades, imaging = LR teal, dynamic = SHAP pink shades
# (adjacent pairs pass dataviz CVD / normal-vision separation checks)
STATIC_COLOR, DYNAMIC_COLOR = COLOR_XGB, '#f61067'
GROUP_COLORS = {
    ClinicalGroup.DEMOGRAPHICS: STATIC_COLOR,
    ClinicalGroup.HISTORY: '#4A6BC4',
    ClinicalGroup.PRESENTATION: '#97AEE6',
    ClinicalGroup.IMAGING: COLOR_LR,
    ClinicalGroup.NIHSS: DYNAMIC_COLOR,
    ClinicalGroup.VITALS: '#F98DB4',
    ClinicalGroup.LABS: '#9E0A47',
    ClinicalGroup.TIME: '#9A9A9A',
}
DYNAMICS_COLORS = {Dynamics.STATIC: STATIC_COLOR, Dynamics.DYNAMIC: DYNAMIC_COLOR}
BAR_ALPHA = 0.35  # as shap_aggregation_bar
COMPARED_DYNAMICS = [Dynamics.STATIC, Dynamics.DYNAMIC]
FEATURE_GROUPS = [g for g in ClinicalGroup if g != ClinicalGroup.TIME]

# imaging forced into the beeswarm: core (named by the reviewer) + highest-ranked imaging features
CORE_IMAGING = 'cbf_lt_30'
N_IMAGING_FEATURES = 4
EXTRA_DISPLAY_NAMES = {
    'cbf_lt_30': 'Core volume (CBF < 30%)',
    'tmax_gt_6': 'Hypoperfusion (Tmax > 6s)',
    'hypoperfusion_with_mismatch': 'Perfusion mismatch',
    'hypoperfusion_without_mismatch': 'Hypoperfusion without mismatch',
    'vascular_occlusion': 'Vessel occlusion',
    'vascular_stenosis_over_50p': 'Stenosis > 50%',
    'timestep_idx': 'Time since admission',
}
N_TOP_FEATURES = 10
HOURS_PER_TIMESTEP = 1

CORE, NIHSS_COLUMN, GLUCOSE = 'cbf_lt_30', 'median_NIHSS', 'glucose'
NORMALISATION_FILE = 'normalisation_parameters.csv'
RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class ShapData:
    """|SHAP| (patients x timesteps x columns) with per-column group labels."""

    def __init__(self, shap_path: str, test_data_path: str):
        shap_values, self.X, _ = load_shap_and_test_data(shap_path, test_data_path)
        self.columns, _ = build_feature_names(self.X, add_lag_features=True, add_rolling_features=True)
        self.shap = shap_values[:, :, :-1]  # drop base value
        assert self.shap.shape[2] == len(self.columns)

        self.abs = np.abs(self.shap)
        self.groups = [column_group(c) for c in self.columns]
        self.dynamics = [column_dynamics(c) for c in self.columns]
        self.n_patients, self.n_timesteps, _ = self.shap.shape

    # list comparison, not numpy ==: numpy casts str-Enums to 'ClinicalGroup.X' and the mask comes out empty
    def group_mask(self, group: ClinicalGroup) -> np.ndarray:
        return np.array([g == group for g in self.groups])

    def dynamics_mask(self, dynamics: Dynamics) -> np.ndarray:
        return np.array([d == dynamics for d in self.dynamics])

    def patient_sum(self, mask: np.ndarray) -> np.ndarray:
        """Per patient sum of |SHAP| over all timesteps and masked columns."""
        return self.abs[:, :, mask].sum(axis=(1, 2))

    def raw_values(self, raw_feature: str) -> np.ndarray:
        """Scaled raw input (patients x timesteps)."""
        raw_features = list(self.X[0, 0, :, 2])
        return self.X[:, :, raw_features.index(raw_feature), -1].astype(float)

    def signed_feature_shap(self, raw_feature: str) -> np.ndarray:
        """Per patient mean-over-time SHAP summed over the feature's aggregation columns."""
        mask = np.array([strip_to_base_name(c) == strip_to_base_name(raw_feature) for c in self.columns])
        return self.shap[:, :, mask].sum(axis=2).mean(axis=1)


def _unscale(values: np.ndarray, feature: str, normalisation: pd.DataFrame) -> np.ndarray:
    row = normalisation.set_index('variable').loc[feature]
    return values * row.original_std + row.original_mean


def _display_name(feature: str, correspondence: pd.DataFrame) -> str:
    if feature in EXTRA_DISPLAY_NAMES:
        return EXTRA_DISPLAY_NAMES[feature]
    if feature in IMAGING_DISPLAY_NAMES:
        return IMAGING_DISPLAY_NAMES[feature]
    return format_feature_name(feature, _correspondence=correspondence)


def _panel_label(ax, label: str):
    ax.text(-0.12, 1.06, f'{label}.', transform=ax.transAxes, fontsize=PUB_SUBPLOT_NUM, fontweight='bold', va='top')


def _style(ax):
    ax.tick_params(labelsize=PUB_TICK)
    ax.xaxis.label.set_size(PUB_LABEL)
    ax.yaxis.label.set_size(PUB_LABEL)


def _bar_strip(ax, values_by_label: dict, colors: list, xlabel: str):
    """Horizontal bar of the mean with per-patient dots (same style as shap_aggregation_bar)."""
    labels = list(values_by_label)[::-1]
    colors = colors[::-1]
    for i, (label, color) in enumerate(zip(labels, colors)):
        values = values_by_label[label]
        ax.barh(i, values.mean(), color=color, alpha=BAR_ALPHA, height=0.6, zorder=2)
        ax.scatter(values, i + RNG.uniform(-0.2, 0.2, len(values)), color=color, s=2, alpha=0.4,
                   zorder=3, rasterized=True)
        ax.text(values.mean(), i + 0.38, f'{values.mean():.3g}', fontsize=PUB_TICK, va='center')
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)
    _style(ax)


# ---------------------------------------------------------------------------
# S0 static vs dynamic
# ---------------------------------------------------------------------------

def plot_static_vs_dynamic(data: ShapData, output_dir: str) -> pd.DataFrame:
    """
    Per patient:  sum   = sum_t sum_{c in group} |SHAP|
                  norm  = sum / (n_columns_group x n_timesteps)
    Each raw feature has the same number of aggregation columns (11), so normalising by raw features
    instead of columns changes the scale only, not the static/dynamic ratio.
    """
    sums, norms, rows = {}, {}, []
    for dynamics in COMPARED_DYNAMICS:
        mask = data.dynamics_mask(dynamics)
        n_columns = int(mask.sum())
        label = f'{dynamics.value}\n({n_columns} columns)'
        sums[label] = data.patient_sum(mask)
        norms[label] = sums[label] / (n_columns * data.n_timesteps)
        rows.append({'dynamics': dynamics.value, 'n_columns': n_columns, 'mean_sum_abs_shap': sums[label].mean(),
                     'mean_normalised_abs_shap': norms[label].mean()})

    colors = [DYNAMICS_COLORS[d] for d in COMPARED_DYNAMICS]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(18 * CM, 6 * CM), constrained_layout=True)
    _bar_strip(ax_a, sums, colors, 'Sum of |SHAP| per patient\n(all columns, all timesteps)')
    _bar_strip(ax_b, norms, colors, 'Sum of |SHAP| / (columns x timesteps)\n(mean |SHAP| per column-hour)')
    ax_b.set_yticklabels([])
    for label, ax in zip('AB', (ax_a, ax_b)):
        _panel_label(ax, label)

    save_figure(fig, output_dir, 'S0_static_vs_dynamic')
    plt.close(fig)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# S1 clinical groups
# ---------------------------------------------------------------------------

def plot_clinical_groups(data: ShapData, output_dir: str) -> pd.DataFrame:
    """A: share of total |SHAP| (sum). B: mean |SHAP| per column-hour (size-normalised)."""
    total = data.abs.sum()
    rows = []
    for group in FEATURE_GROUPS + [ClinicalGroup.TIME]:
        mask = data.group_mask(group)
        rows.append({'group': group, 'n_columns': int(mask.sum()),
                     'share_pct': 100 * data.abs[:, :, mask].sum() / total,
                     'per_column_hour': data.abs[:, :, mask].mean()})
    df = pd.DataFrame(rows)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(18 * CM, 8 * CM), constrained_layout=True, sharey=True)
    y = np.arange(len(df))[::-1]
    colors = [GROUP_COLORS[g] for g in df.group]
    for ax, column, xlabel in ((ax_a, 'share_pct', 'Share of total |SHAP| (%)'),
                               (ax_b, 'per_column_hour', 'Mean |SHAP| per column-hour')):
        ax.barh(y, df[column], color=colors, height=0.65)
        for yi, v in zip(y, df[column]):
            ax.text(v, yi, f' {v:.3g}', va='center', fontsize=PUB_TICK)
        ax.set_xlabel(xlabel)
        _style(ax)

    # static block on top, dynamic below
    n_static = sum(GROUP_DYNAMICS[g] == Dynamics.STATIC for g in df.group)
    for ax in (ax_a, ax_b):
        ax.axhline(y[n_static - 1] - 0.5, color='#555555', lw=0.6, ls='--')
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([f'{g.value} ({n})' for g, n in zip(df.group, df.n_columns)])
    ax_a.text(-0.02, y[0] + 0.55, 'Static', transform=ax_a.get_yaxis_transform(), ha='right',
              fontsize=PUB_LABEL, fontweight='bold', color=DYNAMICS_COLORS[Dynamics.STATIC])
    ax_a.text(-0.02, y[n_static] + 0.55, 'Dynamic', transform=ax_a.get_yaxis_transform(), ha='right',
              fontsize=PUB_LABEL, fontweight='bold', color=DYNAMICS_COLORS[Dynamics.DYNAMIC])
    for label, ax in zip('AB', (ax_a, ax_b)):
        _panel_label(ax, label)

    save_figure(fig, output_dir, 'S1_clinical_groups')
    plt.close(fig)
    return df.assign(group=df.group.map(lambda g: g.value))


# ---------------------------------------------------------------------------
# S2 beeswarm with imaging forced in
# ---------------------------------------------------------------------------

def plot_beeswarm_with_imaging(data: ShapData, correspondence: pd.DataFrame, output_dir: str):
    """Figure 3 beeswarm (peak SHAP per patient) + key imaging features, label = name (#overall rank)."""
    all_names = data.columns
    shap_with_base = np.concatenate([data.shap, np.zeros(data.shap.shape[:2] + (1,))], axis=2)
    ranking = list(select_top_predictors(shap_with_base, all_names, n_top=len(all_names)))
    top = ranking[:N_TOP_FEATURES]
    ranked_imaging = [f for f in ranking if raw_feature_group(f) == ClinicalGroup.IMAGING and f not in top]
    imaging = ranked_imaging[:N_IMAGING_FEATURES]
    if CORE_IMAGING not in imaging + top:
        imaging[-1] = CORE_IMAGING
    features = np.array(top + imaging)

    df = prepare_individual_obs_df(shap_with_base, data.X, all_names, features, peak_per_subject=True)
    names = {f: f'{_display_name(f, correspondence)} (#{ranking.index(f) + 1})' for f in features}
    df['feature'] = df['feature'].map(names)

    fig, ax = plt.subplots(figsize=(12 * CM, 12 * CM))
    _plot_beeswarm(ax, df, np.array([names[f] for f in features]), tick_size=PUB_TICK, label_size=PUB_LABEL,
                   reverse_outcome_direction=True, plot_colorbar=True, plot_legend=False)
    ax.axhline(len(imaging) - 0.5, color='#555555', lw=0.6, ls='--')
    ax.text(1.0, len(imaging) - 0.4, ClinicalGroup.IMAGING.value, transform=ax.get_yaxis_transform(), ha='right',
            fontsize=PUB_TICK, color=GROUP_COLORS[ClinicalGroup.IMAGING])

    save_figure(fig, output_dir, 'S2_beeswarm_with_imaging')
    plt.close(fig)
    return pd.DataFrame({'rank': range(1, len(ranking) + 1), 'feature': ranking})


# ---------------------------------------------------------------------------
# S3 groups over time
# ---------------------------------------------------------------------------

def plot_groups_over_time(data: ShapData, output_dir: str):
    """Mean over patients of group sum |SHAP| at each hour, stacked; black line = static / dynamic boundary."""
    hours = np.arange(data.n_timesteps) * HOURS_PER_TIMESTEP
    groups = FEATURE_GROUPS + [ClinicalGroup.TIME]
    per_hour = np.array([data.abs[:, :, data.group_mask(g)].sum(axis=2).mean(axis=0) for g in groups])
    share = 100 * per_hour / per_hour.sum(axis=0)

    fig, ax = plt.subplots(figsize=(12 * CM, 8 * CM), constrained_layout=True)
    ax.stackplot(hours, per_hour, colors=[GROUP_COLORS[g] for g in groups], edgecolor='white', linewidth=0.5)
    static_top = per_hour[[GROUP_DYNAMICS[g] == Dynamics.STATIC for g in groups]].sum(axis=0)
    ax.plot(hours, static_top, color='black', lw=0.8)
    ax.set_xlim(hours[0], hours[-1])
    ax.set_xlabel('Hours since admission')
    ax.set_ylabel('Mean sum of |SHAP| per patient')
    _style(ax)

    # legend top-down in stack order
    handles = [Patch(color=GROUP_COLORS[g], label=g.value) for g in groups][::-1]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=PUB_TICK, frameon=False)

    save_figure(fig, output_dir, 'S3_groups_over_time')
    plt.close(fig)
    return pd.DataFrame(share.T, columns=[g.value for g in groups]).assign(hour=hours)


# ---------------------------------------------------------------------------
# S4 ablation
# ---------------------------------------------------------------------------

def plot_ablation(ablation_dir: str, output_dir: str):
    """Forest plot of test AUROC per retrained variant, delta vs all features."""
    results = pd.read_csv(os.path.join(ablation_dir, RESULTS_FILE))
    auroc = results[results.metric == 'auroc'].set_index('variant').loc[[v.value for v in Variant]]
    full = auroc.loc[Variant.FULL.value, 'value']
    y = np.arange(len(auroc))[::-1]

    fig, ax = plt.subplots(figsize=(12 * CM, 6.5 * CM), constrained_layout=True)
    ax.axvline(full, color='#9A9A9A', lw=0.8, ls='--', zorder=1)
    ax.errorbar(auroc.value, y, xerr=[auroc.value - auroc.ci_low, auroc.ci_high - auroc.value],
                fmt='o', color=COLOR_XGB, ms=4, capsize=2, lw=1, zorder=2)
    for yi, (_, r) in zip(y, auroc.iterrows()):
        if r.name == Variant.FULL.value:
            continue
        ax.text(1.01, yi, f'Δ {r.delta_vs_full:+.3f} [{r.delta_ci_low:+.3f}, {r.delta_ci_high:+.3f}]',
                transform=ax.get_yaxis_transform(), va='center', fontsize=PUB_TICK)
    ax.set_yticks(y)
    ax.set_yticklabels([f'{v} ({n})' for v, n in zip(auroc.index, auroc.n_columns)])
    ax.set_xlabel('Test AUROC (95% CI), retrained without group')
    _style(ax)

    save_figure(fig, output_dir, 'S4_group_ablation')
    plt.close(fig)


# ---------------------------------------------------------------------------
# S5 dependence: core vs NIHSS vs glucose on one SHAP axis
# ---------------------------------------------------------------------------

def plot_dependence(data: ShapData, normalisation: pd.DataFrame, output_dir: str):
    """
    One dot per patient, y = mean-over-time SHAP (all aggregation columns of the feature), shared y-axis.
    Core: last observed value (late admission imaging included). NIHSS / glucose: mean over 72 h.
    """
    core = _unscale(data.raw_values(CORE)[:, -1], CORE, normalisation)
    nihss = _unscale(data.raw_values(NIHSS_COLUMN).mean(axis=1), NIHSS_COLUMN, normalisation)
    glucose = _unscale(data.raw_values(GLUCOSE).mean(axis=1), GLUCOSE, normalisation)

    panels = [
        (core, data.signed_feature_shap(CORE), 'Core volume, CBF < 30% (mL)', nihss, 'NIHSS'),
        (nihss, data.signed_feature_shap(NIHSS_COLUMN), 'Median NIHSS (mean over 72 h)', core, 'Core (mL)'),
        (glucose, data.signed_feature_shap(GLUCOSE), 'Glucose (mmol/L, mean over 72 h)', core, 'Core (mL)'),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18 * CM, 6.5 * CM), constrained_layout=True, sharey=True)
    for ax, (x, shap, xlabel, color_values, color_label) in zip(axes, panels):
        points = ax.scatter(x, shap, c=color_values, cmap='viridis', s=5, alpha=0.8,
                            vmax=np.percentile(color_values, 95), rasterized=True)
        ax.axhline(0, color='#9A9A9A', lw=0.6)
        ax.set_xlabel(xlabel)
        cbar = fig.colorbar(points, ax=ax, pad=0.01)
        cbar.set_label(color_label, fontsize=PUB_TICK)
        cbar.ax.tick_params(labelsize=PUB_TICK)
        _style(ax)
    axes[0].set_ylabel('SHAP value (mean over time)')
    for label, ax in zip('ABC', axes):
        _panel_label(ax, label)

    save_figure(fig, output_dir, 'S5_dependence_core_nihss_glucose')
    plt.close(fig)


# ---------------------------------------------------------------------------
# S6 rank of every feature
# ---------------------------------------------------------------------------

def plot_feature_rank(data: ShapData, correspondence: pd.DataFrame, output_dir: str):
    """Mean over patients and hours of the feature's summed |SHAP| (all aggregation columns), log scale."""
    base = np.array([strip_to_base_name(c) for c in data.columns])
    per_column = data.abs.mean(axis=(0, 1))
    df = (pd.DataFrame({'feature': base, 'abs_shap': per_column, 'group': data.groups})
          .groupby('feature').agg(abs_shap=('abs_shap', 'sum'), group=('group', 'first'))
          .sort_values('abs_shap', ascending=False).reset_index())

    # features never split on have |SHAP| = 0: no place on a log axis, reported in the title instead
    n_unused = int((df.abs_shap == 0).sum())
    df = df[df.abs_shap > 0]

    fig, ax = plt.subplots(figsize=(12 * CM, 22 * CM), constrained_layout=True)
    y = np.arange(len(df))[::-1]
    colors = [GROUP_COLORS[g] for g in df.group]
    ax.hlines(y, df.abs_shap.min() / 2, df.abs_shap, color=colors, lw=0.8)
    ax.scatter(df.abs_shap, y, color=colors, s=10, zorder=3)
    ax.set_xscale('log')
    ax.set_yticks(y)
    ax.set_yticklabels([_display_name(f, correspondence) for f in df.feature], fontsize=PUB_TICK - 1.5)
    for tick, group in zip(ax.get_yticklabels(), df.group):
        tick.set_color(GROUP_COLORS[group])
    ax.set_ylim(-1, len(df))
    ax.set_xlabel('Mean |SHAP| (log scale)')
    ax.set_title(f'{len(df)} features used by the model ({n_unused} with |SHAP| = 0 not shown)',
                 fontsize=PUB_LABEL)
    _style(ax)

    handles = [Line2D([], [], marker='o', ls='', color=GROUP_COLORS[g], label=g.value) for g in ClinicalGroup]
    ax.legend(handles=handles, fontsize=PUB_TICK, loc='lower right', frameon=False)

    save_figure(fig, output_dir, 'S6_feature_rank')
    plt.close(fig)
    return df.assign(group=df.group.map(lambda g: g.value))


def main():
    parser = argparse.ArgumentParser(description='Static vs dynamic feature importance figures')
    parser.add_argument('--shap_path', required=True)
    parser.add_argument('--test_data_path', required=True)
    parser.add_argument('--feature_names_path', required=True)
    parser.add_argument('--preprocessing_logs_dir', required=True, help='Contains normalisation_parameters.csv')
    parser.add_argument('--ablation_dir', default=None, help='Output of group_ablation.py (skip S4 if absent)')
    parser.add_argument('-o', '--output_dir', required=True)
    args = parser.parse_args()

    setup_theme()
    data = ShapData(args.shap_path, args.test_data_path)
    correspondence = pd.read_excel(args.feature_names_path)
    normalisation = pd.read_csv(os.path.join(args.preprocessing_logs_dir, NORMALISATION_FILE))

    tables = {
        'S0_static_vs_dynamic': plot_static_vs_dynamic(data, args.output_dir),
        'S1_clinical_groups': plot_clinical_groups(data, args.output_dir),
        'S2_feature_ranking': plot_beeswarm_with_imaging(data, correspondence, args.output_dir),
        'S3_group_share_over_time': plot_groups_over_time(data, args.output_dir),
        'S6_feature_rank': plot_feature_rank(data, correspondence, args.output_dir),
    }
    plot_dependence(data, normalisation, args.output_dir)
    if args.ablation_dir and os.path.exists(os.path.join(args.ablation_dir, RESULTS_FILE)):
        plot_ablation(args.ablation_dir, args.output_dir)

    for name, table in tables.items():
        table.to_csv(os.path.join(args.output_dir, f'{name}.csv'), index=False)
    print(tables['S0_static_vs_dynamic'].to_string())
    print(tables['S1_clinical_groups'].to_string())


if __name__ == '__main__':
    main()
