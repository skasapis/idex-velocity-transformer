"""Prediction error of the ConvTransformer as a function of true impact speed.

Reads the pooled 10-fold predictions (v_kfold_predictions.csv), bins the
impacts by their TRUE (pickup-tube) speed into log-spaced bins covering the
full speed range, and plots, for each split (training / validation / testing):

    main panel, left axis  (black): median absolute relative error |v_pred - v_true| / v_true  (%)
    main panel, right axis (blue):  median absolute error          |v_pred - v_true|           (km/s)
    top panel (shaded, overlapping): number of calibration impacts per bin of TRUE speed (ground
                                     truth, blue) and number of test-set (out-of-sample) predictions
                                     per bin of PREDICTED speed (orange); every impact is in the
                                     test set of exactly one fold, so both count 4136 impacts

The splits are told apart by open markers (circle / triangle / square). A CSV with the
per-bin statistics (count, median absolute error in km/s, median / mean absolute
relative error, median signed relative error, RMSE) is written next to the figure; the
figure and the CSV are the paper's error-per-speed figure and table.

Reads <out_dir>/v_kfold_predictions.csv (predict.py or train.py) and writes
<out_dir>/velocity_error_bins.png/.pdf/.csv.
Usage: python velocity_error_bins.py [--out_dir results]
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

N_BINS = 20
#         split    label         marker
SPLITS = [('train', 'Training',   'o'),
          ('val',   'Validation', '^'),
          ('test',  'Testing',    's')]
C_ABS, C_REL = 'tab:blue', 'black'        # km/s axis (right), % axis (left): axis, ticks and lines
C_SAMPLES, C_PREDS = '#103a71', '#ee7421'  # top panel: true speeds, predicted speeds

LABEL_FONTSIZE = 14
TICK_FONTSIZE = 12
LEGEND_FONTSIZE = 11
MARKER_SIZE = 6
HIST_LABEL_FONTSIZE = 12   # top histogram: smaller than the main panel's 14 / 12
HIST_TICK_FONTSIZE = 10


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out_dir', default='results',
                        help='folder with v_kfold_predictions.csv (relative to this script unless absolute)')
    args = parser.parse_args()
    out_dir = os.path.join(HERE, args.out_dir)
    OUT_BASE = os.path.join(out_dir, 'velocity_error_bins')
    OUT_CSV = os.path.join(out_dir, 'velocity_error_bins.csv')

    plt.rcParams.update({'axes.labelsize': LABEL_FONTSIZE,
                         'xtick.labelsize': TICK_FONTSIZE,
                         'ytick.labelsize': TICK_FONTSIZE})
    df = pd.read_csv(os.path.join(out_dir, 'v_kfold_predictions.csv'))
    v_true = df['true_velocity_km_s'].to_numpy()
    v_pred = df['pred_velocity_km_s'].to_numpy()
    df['rel_err'] = (v_pred - v_true) / v_true

    # log-spaced bins spanning the full range of true speeds
    edges = np.logspace(np.log10(v_true.min()), np.log10(v_true.max()), N_BINS + 1)
    edges[-1] *= 1.0001  # include the maximum in the last bin
    centers = np.sqrt(edges[:-1] * edges[1:])
    df['bin'] = np.digitize(df['true_velocity_km_s'], edges) - 1

    rows = []
    fig, (ax_n, ax_rel) = plt.subplots(2, 1, figsize=(12, 5.25), sharex=True,
                                       gridspec_kw={'height_ratios': [1, 3.0]})
    ax_abs = ax_rel.twinx()                      # km/s on the right axis
    for split, label, marker in SPLITS:
        sub = df[df['split'] == split]
        med, med_abs, counts = [], [], []
        for b in range(N_BINS):
            x = sub[sub['bin'] == b]
            n = len(x)
            counts.append(n)
            if n == 0:
                med.append(np.nan)
                med_abs.append(np.nan)
                continue
            abs_rel = np.abs(x['rel_err'])
            err = x['pred_velocity_km_s'] - x['true_velocity_km_s']
            med.append(100 * abs_rel.median())
            med_abs.append(float(np.median(np.abs(err))))
            rows.append({
                'split': split, 'bin': b, 'v_low_km_s': edges[b], 'v_high_km_s': edges[b + 1],
                'v_center_km_s': centers[b], 'n': n,
                'median_abs_err_km_s': float(np.median(np.abs(err))),
                'median_abs_rel_err_pct': 100 * abs_rel.median(),
                'mean_abs_rel_err_pct': 100 * abs_rel.mean(),
                'median_rel_err_pct': 100 * x['rel_err'].median(),
                'rmse_km_s': float(np.sqrt(np.mean(err ** 2))),
            })
        med = np.array(med)
        med_abs = np.array(med_abs)
        counts = np.array(counts)

        for axis, y, color in ((ax_abs, med_abs, C_ABS), (ax_rel, med, C_REL)):
            axis.plot(centers, y, '-', color=color, alpha=0.6)
            axis.plot(centers, y, marker, ls='none', ms=MARKER_SIZE, mfc='none', color=color)

    ax_rel.set_xscale('log')
    ax_abs.set_yscale('log')
    ax_rel.set_yscale('log')  # low-speed bins reach ~300%, the rest sit at ~5-50%
    ax_abs.set_ylabel('Median |v$_{pred}$ - v$_{true}$| (km/s)', color=C_ABS)
    ax_rel.set_ylabel('Median |v$_{pred}$ - v$_{true}$| / v$_{true}$ (%)', color=C_REL)
    for axis, color, side in ((ax_abs, C_ABS, 'right'), (ax_rel, C_REL, 'left')):
        axis.tick_params(axis='y', which='both', colors=color)
        axis.spines[side].set_color(color)
    ax_abs.spines['left'].set_visible(False)
    ax_rel.grid(alpha=0.3, which='both')

    # legend: marker = split (drawn in grey)
    handles = [Line2D([], [], marker=m, ls='none', color='0.3', mfc='none', ms=MARKER_SIZE, label=lab)
               for _, lab, m in SPLITS]
    ax_abs.legend(handles=handles, fontsize=LEGEND_FONTSIZE, loc='upper center', ncol=3, framealpha=0.9)

    # top panel: samples (true speeds) and test predictions (predicted speeds) per bin, both
    # from the test rows, in which every impact appears exactly once
    test = df[df['split'] == 'test']
    n_samples, _ = np.histogram(test['true_velocity_km_s'], bins=edges)
    n_preds, _ = np.histogram(test['pred_velocity_km_s'], bins=edges)
    n_outside = len(test) - n_preds.sum()
    if n_outside:
        print(f'{n_outside} test predictions fall outside {edges[0]:.2f}-{edges[-1]:.2f} km/s '
              'and are not in the top panel')
    for counts, color, label in ((n_samples, C_SAMPLES, 'Ground truth'), (n_preds, C_PREDS, 'Predictions')):
        ax_n.stairs(counts, edges, fill=True, color=color, alpha=0.5, label=label)
    ax_n.set_yscale('log')
    ax_n.yaxis.set_major_locator(LogLocator(base=10, numticks=10))   # label every decade
    ax_n.set_ylim(0.7, max(n_samples.max(), n_preds.max()) * 1.5)
    ax_n.set_ylabel('Samples', fontsize=HIST_LABEL_FONTSIZE)
    ax_n.tick_params(axis='y', which='both', labelsize=HIST_TICK_FONTSIZE)
    ax_n.legend(fontsize=HIST_TICK_FONTSIZE, loc='upper left', framealpha=0.9)
    for side in ('top', 'right', 'bottom'):          # keep only the left axis line
        ax_n.spines[side].set_visible(False)
    ax_n.tick_params(axis='x', which='both', bottom=False)
    ax_rel.set_xlabel('True velocity (km/s)')

    fig.tight_layout()
    fig.subplots_adjust(hspace=0)                     # histogram sits directly on the main panel
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT_BASE}.{ext}', dpi=200, bbox_inches='tight')
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, float_format='%.4f')
    print(f'Saved -> {OUT_BASE}.png/.pdf')
    print(f'Saved -> {OUT_CSV}')


if __name__ == '__main__':
    main()
