"""True vs predicted speed of the ConvTransformer: three 2-D histograms (training | validation |
test, pooled over the ten folds), with RMSE and Pearson and Spearman correlation coefficients.

Reads <out_dir>/v_kfold_predictions.csv (predict.py or train.py) and writes
<out_dir>/v_kfold_hist2d_paper.png/.pdf. The same panels form the bottom row of the paper's
velocity comparison figure (../make_paper_figures.py).
Usage: python plot_predictions.py [--out_dir results]
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.stats import pearsonr, spearmanr

BASE = os.path.dirname(os.path.abspath(__file__))
SPLITS = ('train', 'val', 'test')
TITLES = {'train': 'Training', 'val': 'Validation', 'test': 'Testing'}

LABEL_FONTSIZE = 14
TICK_FONTSIZE = 12
LEGEND_FONTSIZE = 11
TEXT_FONTSIZE = 11
N_BINS = 60
V_LIM = (0.8, 120.0)          # both axes of every panel, km/s


def load(csv_path):
    data = {s: ([], []) for s in SPLITS}
    with open(csv_path, newline='') as f:
        for row in csv.DictReader(f):
            data[row['split']][0].append(float(row['true_velocity_km_s']))
            data[row['split']][1].append(float(row['pred_velocity_km_s']))
    return {s: (np.array(t), np.array(p)) for s, (t, p) in data.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out_dir', default='results',
                        help='folder with v_kfold_predictions.csv (relative to this script unless absolute)')
    args = parser.parse_args()
    run_dir = os.path.join(BASE, args.out_dir)
    data = load(os.path.join(run_dir, 'v_kfold_predictions.csv'))

    plt.rcParams.update({'axes.labelsize': LABEL_FONTSIZE,
                         'xtick.labelsize': TICK_FONTSIZE,
                         'ytick.labelsize': TICK_FONTSIZE})
    bins = np.logspace(np.log10(V_LIM[0]), np.log10(V_LIM[1]), N_BINS + 1)
    vmax = max(np.histogram2d(t, p, bins=[bins, bins])[0].max() for t, p in data.values())
    norm = LogNorm(vmin=1, vmax=vmax)

    # square panels: the figure width sets the gaps between them
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.6), constrained_layout=True)
    fig.get_layout_engine().set(wspace=0.03)
    for ax, split in zip(axes, SPLITS):
        t, p = data[split]
        img = ax.hist2d(t, p, bins=[bins, bins], cmap='viridis', norm=norm)[3]
        ax.axline((1, 1), (10, 10), color='tomato', ls='--', lw=1.6, label='$y = x$')
        ax.legend(fontsize=LEGEND_FONTSIZE, loc='lower right')
        rmse = np.sqrt(np.mean((p - t) ** 2))
        ax.text(0.04, 0.96, f'RMSE = {rmse:.2f} km/s\nPearson r = {pearsonr(t, p)[0]:.2f}\n'
                            f'Spearman r = {spearmanr(t, p)[0]:.2f}',
                transform=ax.transAxes, fontsize=TEXT_FONTSIZE, va='top', ha='left',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, linewidth=0))
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(*V_LIM)
        ax.set_ylim(*V_LIM)
        ax.set_box_aspect(1)
        ax.set_title(TITLES[split], fontsize=LABEL_FONTSIZE)
        ax.set_xlabel('True velocity (km/s)')
        if ax is axes[0]:
            ax.set_ylabel('Predicted velocity (km/s)')
        else:                                    # same y range; label and ticks only on the left
            ax.tick_params(axis='y', which='both', left=False, labelleft=False)
        hidden = int(np.sum((t < V_LIM[0]) | (t > V_LIM[1]) | (p < V_LIM[0]) | (p > V_LIM[1])))
        print(f'{split:5s} n={len(t):6d}  RMSE={rmse:.2f}  Pearson={pearsonr(t, p)[0]:.3f}  '
              f'Spearman={spearmanr(t, p)[0]:.3f}  outside axes: {hidden}')
    # colour bar exactly as tall as the (square) panels: freeze the layout, then place it by hand
    fig.canvas.draw()
    fig.set_layout_engine('none')
    box = axes[-1].get_position()
    cax = fig.add_axes([box.x1 + 0.012, box.y0, 0.012, box.height])
    fig.colorbar(img, cax=cax, label='Number of impacts')

    out = os.path.join(run_dir, 'v_kfold_hist2d_paper')
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'saved {out}.png/.pdf')


if __name__ == '__main__':
    main()
