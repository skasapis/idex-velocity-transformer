"""Appendix figure of the paper: the six IDEX waveforms of one calibration impact.

Each row shows one channel (C3-C5 time-of-flight at low, medium and high gain, C6 ion grid,
C7/C8 target at low/high gain), over the full impact-centered record (left column, -227 to
+248 us) and around the impact (right column). The left axis of every panel is the recorded
voltage, as stored in the LeCroy .trc file (the _centered files keep these values, only cropped
to the common window). The right axis gives the same curve in the units of the model input:
sign(V) * log(1 + |V|), z-scored with the mean and standard deviation of that channel over the
training impacts of the fold in which the impact is a test impact
(dataset/normalize_kfold_centered.py). Because the transform is monotonic, both axes label the
same line.

Reads <data-dir>/{train,val,test}_centered.h5 and <data-dir>/normalized_kfold_centered.h5 and
writes ../figures/waveforms.png/.pdf.
Usage: python plot_waveforms.py [--data-dir ../data] [--run 2025_01_28_run1 --event 398]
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
SPLITS = ('train', 'val', 'test')   # order of the impacts in normalized_kfold_centered.h5
CHANNELS = (3, 4, 5, 6, 7, 8)
CHANNEL_LABELS = (r'$\mathrm{TOF_L}$', r'$\mathrm{TOF_M}$', r'$\mathrm{TOF_H}$',
                  r'$Q_\mathrm{I}$', r'$Q_\mathrm{TL}$', r'$Q_\mathrm{TH}$')
# Default impact: an iron grain of 17.4 km/s and 5.2e-15 g, close to the median mass and in the
# densely sampled 15-23 km/s population; its out-of-sample prediction is 17.5 km/s.
DEFAULT_RUN = '2025_01_28_run1'
DEFAULT_EVENT = 398
ZOOM_US = (-5.0, 40.0)   # time window of the right column
LINE_COLOR = '#103a71'
LABEL_FONTSIZE = 12
TICK_FONTSIZE = 10


def find_impact(data_dir, run, event):
    """Locate the impact in the centered files.

    Returns the split file, the row in it, the row in the normalized file (train, val and test
    impacts in that order), the reference speed (km/s) and mass (g)."""
    offset = 0
    for split in SPLITS:
        with h5py.File(Path(data_dir) / f'{split}_centered.h5', 'r') as hdf5_file:
            runs = hdf5_file['metadata/run'].asstr()[:]
            events = hdf5_file['metadata/event_num'][:]
            rows = np.flatnonzero((runs == run) & (events == event))
            if len(rows):
                row = int(rows[0])
                return (split, row, offset + row,
                        float(hdf5_file['targets/v'][row]) / 1e3,
                        float(hdf5_file['targets/mass'][row]) * 1e3)
            offset += len(runs)
    raise ValueError(f'Impact {run} event {event} is not in the dataset')


def load_waveforms(data_dir, split, row):
    """The six waveforms of one impact in volts, and their time axis in microseconds."""
    with h5py.File(Path(data_dir) / f'{split}_centered.h5', 'r') as hdf5_file:
        waveforms = np.stack([hdf5_file[f'waveforms/C{channel}'][row] for channel in CHANNELS])
        dataset = hdf5_file[f'waveforms/C{CHANNELS[0]}']
        dt = float(dataset.attrs['horiz_interval_s'])
        t_start = float(dataset.attrs['horiz_offset_s'])
    time_us = (t_start + dt * np.arange(waveforms.shape[1])) * 1e6
    return time_us, waveforms


def test_fold_normalization(data_dir, global_index):
    """The fold in which the impact is tested, and that fold's per-channel mean and standard
    deviation of the signed-log waveforms (fitted on its training impacts)."""
    with h5py.File(Path(data_dir) / 'normalized_kfold_centered.h5', 'r') as hdf5_file:
        for name, fold in hdf5_file['folds'].items():
            if global_index in fold['test_indices'][:]:
                return name, fold['x_mean'][:, 0], fold['x_std'][:, 0]
    raise ValueError(f'Impact {global_index} is in no test set')


def model_input_axis(mean, std):
    """Forward and inverse maps between volts and the normalized model input."""
    def forward(volts):
        volts = np.asarray(volts, dtype=float)
        return (np.sign(volts) * np.log1p(np.abs(volts)) - mean) / std

    def inverse(z):
        signed_log = np.asarray(z, dtype=float) * std + mean
        return np.sign(signed_log) * np.expm1(np.abs(signed_log))

    return forward, inverse


def plot(time_us, waveforms, means, stds, title, out_stem):
    fig, axes = plt.subplots(len(CHANNELS), 2, figsize=(12, 13), sharex='col',
                             gridspec_kw={'width_ratios': [1, 1], 'wspace': 0.45, 'hspace': 0.12})
    zoom = (time_us >= ZOOM_US[0]) & (time_us <= ZOOM_US[1])
    for index, label in enumerate(CHANNEL_LABELS):
        for column, mask in enumerate((slice(None), zoom)):
            ax = axes[index, column]
            ax.plot(time_us[mask], waveforms[index, mask], color=LINE_COLOR, lw=0.5,
                    rasterized=True)
            ax.axvline(0.0, color='gray', ls=':', lw=0.8)
            ax.tick_params(labelsize=TICK_FONTSIZE)
            secondary = ax.secondary_yaxis('right',
                                           functions=model_input_axis(means[index], stds[index]))
            secondary.tick_params(labelsize=TICK_FONTSIZE, colors='#b3501b')
            if column == 0:
                ax.set_ylabel(f'{label}\n(V)', fontsize=LABEL_FONTSIZE)
            else:
                secondary.set_ylabel('Model input', fontsize=LABEL_FONTSIZE - 2, color='#b3501b')
        axes[index, 0].set_xlim(time_us[0], time_us[-1])
        axes[index, 1].set_xlim(*ZOOM_US)
    for ax in axes[-1]:
        ax.set_xlabel(r'Time from trigger ($\mu$s)', fontsize=LABEL_FONTSIZE)
    axes[0, 0].set_title('Full record', fontsize=LABEL_FONTSIZE)
    axes[0, 1].set_title('Around the impact', fontsize=LABEL_FONTSIZE)
    fig.suptitle(title, fontsize=LABEL_FONTSIZE, y=0.925)
    for suffix in ('png', 'pdf'):
        fig.savefig(f'{out_stem}.{suffix}', dpi=200, bbox_inches='tight')
        print(f'Saved {out_stem}.{suffix}')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data-dir', default=DEFAULT_DATA_DIR,
                        help='folder with the _centered files and normalized_kfold_centered.h5')
    parser.add_argument('--run', default=DEFAULT_RUN, help='run of the impact')
    parser.add_argument('--event', type=int, default=DEFAULT_EVENT, help='event number in the run')
    parser.add_argument('--out', default=OUT_DIR / 'waveforms',
                        help='output path without extension')
    args = parser.parse_args()

    split, row, global_index, speed, mass = find_impact(args.data_dir, args.run, args.event)
    time_us, waveforms = load_waveforms(args.data_dir, split, row)
    fold, means, stds = test_fold_normalization(args.data_dir, global_index)
    print(f'{args.run} event {args.event}: {speed:.2f} km/s, {mass:.2e} g, '
          f'{split} file row {row}, test impact of fold {fold}')
    mantissa, exponent = f'{mass:.1e}'.split('e')
    title = (f'Run {args.run}, event {args.event}: $v$ = {speed:.1f} km s$^{{-1}}$, '
             f'$m$ = {mantissa}$\\times10^{{{int(exponent)}}}$ g')
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plot(time_us, waveforms, means, stds, title, str(args.out))


if __name__ == '__main__':
    main()
