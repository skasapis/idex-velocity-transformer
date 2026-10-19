"""Shared by rise_time_plot.py, qi_qt_plot.py and compare_with_ml.py: reading the fits and the ML
predictions, scoring predicted speeds, and the calibration figure."""
import csv
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, 'results')
FITS_CSV = os.path.join(RESULTS_DIR, 'fits.csv')
# Out-of-fold speed predictions of the ConvTransformer model (../ConvTransformer/predict.py or train.py): one
# row per impact, fold and split. They give the folds of the power-law cross-validation and the ML
# speeds compared with the traditional estimators.
ML_PREDICTIONS_CSV = os.path.join(os.path.dirname(HERE), 'ConvTransformer', 'results', 'v_kfold_predictions.csv')

V_RANGE_KMS = (0.1, 100.0)   # speeds a calibration curve may predict; impacts outside get no prediction
V_LIM_KMS = (0.8, 120.0)     # speed axes of the figures (true speeds span 1.0-97 km/s)
N_BINS = 60                  # heatmap bins per axis (log-spaced)
PAD = 1.15                   # log-scale padding around the data on the first panel's x axis

plt.rcParams.update({'axes.labelsize': 14, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
                     'legend.fontsize': 11, 'axes.titlesize': 11})


def load_fits():
    """Rows of results/fits.csv (written by fit_all.py), as dicts of strings."""
    with open(FITS_CSV, newline='') as f:
        return list(csv.DictReader(f))


def impact_key(row):
    """(run, event number), which identifies an impact in fits.csv and in the ML predictions."""
    return row['run'], int(row['event_num'])


def load_ml_predictions(path=ML_PREDICTIONS_CSV):
    """The test fold of every impact, the training impacts of every fold, and the out-of-fold (test)
    ML speed of every impact (km/s), all keyed by impact_key."""
    test_fold, train_sets, ml_pred = {}, {}, {}
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            key, fold = impact_key(row), int(row['fold'])
            if row['split'] == 'test':
                test_fold[key] = fold
                ml_pred[key] = float(row['pred_velocity_km_s'])
            elif row['split'] == 'train':
                train_sets.setdefault(fold, set()).add(key)
    return test_fold, train_sets, ml_pred


def scores(v_true, v_pred):
    """RMSE (km/s), R^2, Pearson and Spearman correlation coefficients, and the error factor
    exp(sigma_ln), where sigma_ln is the standard deviation of ln(v_pred / v_true)."""
    sigma_ln = float(np.std(np.log(v_pred / v_true)))
    return dict(n=len(v_true),
                rmse=float(np.sqrt(np.mean((v_pred - v_true) ** 2))),
                r2=float(1 - np.sum((v_true - v_pred) ** 2) / np.sum((v_true - v_true.mean()) ** 2)),
                pearson=float(pearsonr(v_true, v_pred).statistic),
                spearman=float(spearmanr(v_true, v_pred).statistic),
                sigma_ln=sigma_ln, error_factor=float(np.exp(sigma_ln)))


def print_scores(name, m, n_total):
    print(f"{name}: {m['n']} of {n_total} impacts with a prediction | RMSE = {m['rmse']:.2f} km/s | "
          f"R2 = {m['r2']:.2f} | Pearson r = {m['pearson']:.2f} | Spearman r = {m['spearman']:.2f} | "
          f"sigma_ln = {m['sigma_ln']:.2f} | error factor = {m['error_factor']:.2f}")


def log_bins(lo, hi):
    return np.logspace(np.log10(lo), np.log10(hi), N_BINS + 1)


def calibration_figure(x, v_true, curve_x, curve_v, x_label, panels, out_png, extra_line=None):
    """Log-log heatmaps sharing one colour scale.
    First panel: the measured quantity x vs true speed, with the calibration curve (curve_x, curve_v)
    and, if given, extra_line = (x, v, label) drawn dashed.
    Then one panel per (title, v_true, v_pred) in panels: true vs predicted speed for the impacts with
    a prediction (finite v_pred), with their scores.
    Saves out_png and returns the scores of the prediction panels."""
    x_lim = (x.min() / PAD, x.max() * PAD)
    bins_data = [log_bins(*x_lim), log_bins(*V_LIM_KMS)]
    bins_pred = [log_bins(*V_LIM_KMS), log_bins(*V_LIM_KMS)]
    preds = [(title, vt[np.isfinite(vp)], vp[np.isfinite(vp)], len(vt)) for title, vt, vp in panels]
    counts = [np.histogram2d(t, p, bins=bins_pred)[0] for _, t, p, _ in preds]
    vmax = max([np.histogram2d(x, v_true, bins=bins_data)[0].max()] + [c.max() for c in counts] + [1])
    norm = LogNorm(vmin=1, vmax=vmax)

    fig, axes = plt.subplots(1, 1 + len(preds), figsize=(6.5 * (1 + len(preds)), 5.6), constrained_layout=True)

    ax = axes[0]
    ax.hist2d(x, v_true, bins=bins_data, cmap='viridis', norm=norm)
    ax.plot(curve_x, curve_v, color='tomato', lw=2, label='Calibration curve')
    if extra_line is not None:
        line_x, line_v, label = extra_line
        ax.plot(line_x, line_v, color='orange', lw=2, ls='--', label=label)
    ax.legend(loc='upper right')
    ax.set_xlim(*x_lim)
    ax.set_xlabel(x_label)
    ax.set_ylabel('True velocity (km/s)')
    ax.set_title(f'N = {len(x)}', loc='left')

    all_scores = []
    for ax, (title, t, p, n_total), c in zip(axes[1:], preds, counts):
        m = scores(t, p)
        image = ax.hist2d(t, p, bins=bins_pred, cmap='viridis', norm=norm)[3]
        ax.axline((1, 1), (10, 10), color='tomato', ls='--', lw=1.6, label='$y = x$')
        ax.legend(loc='lower right')
        ax.text(0.04, 0.96, f"RMSE = {m['rmse']:.2f} km/s\nSpearman r = {m['spearman']:.2f}\n"
                             f"Error factor = {m['error_factor']:.2f}",
                transform=ax.transAxes, fontsize=11, va='top', ha='left',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, linewidth=0))
        n_shown = int(c.sum())
        ax.set_title(f'{title}: N = {len(t)}' + ('' if len(t) == n_total else f' of {n_total}')
                     + ('' if n_shown == len(t) else f' ({n_shown} inside the axes)'), loc='left')
        ax.set_xlabel('True velocity (km/s)')
        ax.set_ylabel('Predicted velocity (km/s)')
        ax.set_xlim(*V_LIM_KMS)
        all_scores.append(m)

    for ax in axes:
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylim(*V_LIM_KMS)
        ax.set_box_aspect(1)
    fig.colorbar(image, ax=list(axes), label='Number of impacts', shrink=0.9, pad=0.02)
    fig.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return all_scores
