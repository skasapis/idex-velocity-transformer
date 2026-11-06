"""Figure 1 of the paper: distributions of the reference speed and mass of all impacts of the
calibration dataset (train, validation and test files together), on one shared log-scaled count
axis, and the mass of every impact against its speed, colored by particle material. The velocity
and mass bars are split by material (olivine at the bottom, iron on top) and labelled with their
total counts.

The composition label of the dataset is a run label: 1 marks run 2025_02_04_run0. Per the IMAP IDEX
Pre-flight Calibration Report (Table 2.1), the January 2025 EM runs used iron and the February 2025
EM run used Pt-coated olivine.

Reads <data-dir>/{train,val,test}_centered.h5 and writes ../figures/histograms.png/.pdf.
Usage: python histograms.py [--data-dir ../data]
"""

import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO / 'data'
OUT_DIR = REPO / 'figures'
SPLITS = ('train', 'val', 'test')
MATERIALS = ('Iron', 'Olivine')   # composition label 0, 1
MATERIAL_COLORS = ('#103a71', '#ee7421')   # iron (dark blue), olivine (orange)
LABEL_FONTSIZE = 14   # x/y axis labels
TICK_FONTSIZE = 12    # tick labels (kept smaller than the axis labels)


def load_targets(data_dir):
    targets = {'v': [], 'mass': [], 'composition': []}
    for split in SPLITS:
        path = Path(data_dir) / f'{split}_centered.h5'
        if not path.is_file():
            raise FileNotFoundError(f'Missing dataset split: {path}')
        with h5py.File(path, 'r') as hdf5_file:
            for name in targets:
                targets[name].append(hdf5_file[f'targets/{name}'][:])
    return {name: np.concatenate(parts) for name, parts in targets.items()}


def annotate_log_bars(ax, counts, centers, fontsize=7):
    """Count labels above each non-empty bar (multiplicative offset for a log axis)."""
    for count, center in zip(counts, centers):
        if count > 0:
            ax.text(center, count * 1.08, str(int(count)),
                    ha='center', va='bottom', fontsize=fontsize)


def log_hist(ax, values, composition, xlabel):
    """Histogram of values with each bar split by material: olivine at the bottom, iron on top.
    The bins span all impacts; the label above each bar is its total count."""
    counts, edges, _ = ax.hist([values[composition == 1], values[composition == 0]], bins=30,
                               stacked=True, color=list(MATERIAL_COLORS[::-1]), edgecolor='black',
                               label=list(MATERIALS[::-1]))
    ax.set_xlabel(xlabel)
    total = counts[-1]   # stacked: the last layer holds the bar totals
    annotate_log_bars(ax, total, edges[:-1] + np.diff(edges) / 2)
    return total.max()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data-dir', default=str(DEFAULT_DATA_DIR), help='folder with {train,val,test}_centered.h5')
    args = parser.parse_args()
    targets = load_targets(args.data_dir)
    velocities_km_s = targets['v'] / 1e3
    masses_fg = targets['mass'] * 1e18
    composition = targets['composition'].astype(np.int64)
    if not np.all(np.isin(composition, [0, 1])):
        raise ValueError('Composition target must contain only 0 and 1.')

    plt.rcParams.update({'axes.labelsize': LABEL_FONTSIZE,
                         'xtick.labelsize': TICK_FONTSIZE,
                         'ytick.labelsize': TICK_FONTSIZE})

    total = len(velocities_km_s)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[1].sharey(axes[0])
    fig.suptitle(f'IDEX EM Lab Data (N={total})', fontsize=13)

    max_v = log_hist(axes[0], velocities_km_s, composition, 'Velocity (km/s)')
    max_m = log_hist(axes[1], masses_fg, composition, 'Mass (fg)')
    axes[0].legend(loc='upper right', fontsize=TICK_FONTSIZE)

    # mass against speed, iron first so that the fewer olivine impacts are drawn on top
    ax = axes[2]
    for label in (0, 1):
        is_material = composition == label
        ax.scatter(velocities_km_s[is_material], masses_fg[is_material], s=6, alpha=0.6,
                   color=MATERIAL_COLORS[label], edgecolors='none',
                   label=f'{MATERIALS[label]} ({is_material.sum()})')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Velocity (km/s)')
    ax.set_ylabel('Mass (fg)')
    ax.yaxis.set_label_position('right')
    ax.yaxis.tick_right()
    ax.legend(loc='upper right', fontsize=TICK_FONTSIZE, markerscale=3)

    # the two histograms share one log count axis, labelled on the left panel only
    axes[0].set_yscale('log')
    axes[0].set_ylim(0.7, max(max_v, max_m) * 3)  # room for the labels
    axes[0].set_ylabel('Number of impacts')
    axes[1].tick_params(axis='y', which='both', left=False, labelleft=False)

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        OUT_DIR.mkdir(exist_ok=True)
        output_path = OUT_DIR / f'histograms.{ext}'
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f'Saved {output_path}')
    plt.close(fig)


if __name__ == '__main__':
    main()
