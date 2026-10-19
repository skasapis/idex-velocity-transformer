"""Step 1: fit the impact pulse of every waveform.

For every impact in the calibration dataset (the three files in SPLIT_FILES, 4136 impacts in total)
the ion grid (QIG, scope channel C6) and high-gain target (QTH, channel C8) waveforms are fitted
with the IDEX pulse model (pulse() below). Writes
  results/fits.csv    one row per impact: true speed, and fitted rise time and amplitude of both channels
  results/fit_pages/  every waveform with its fit, 12 impacts per page, one impact per row (QI | QT)

The calibration plots (rise_time_plot.py, qi_qt_plot.py) only read results/fits.csv, so this step
needs to run again only if a fit setting below changes.

Input: HDF5 files with
  waveforms/C6, waveforms/C8   float [n_impacts, n_samples], volts; attributes horiz_interval_s and
                               horiz_offset_s give the time axis (t = 0 at the scope trigger)
  metadata/event_num, metadata/run, targets/v (true speed, m/s)

Usage: python fit_all.py [--data-dir DIR] [--workers N]
"""
import argparse
import csv
import os
from multiprocessing import Pool

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, 'results')
FITS_CSV = os.path.join(RESULTS_DIR, 'fits.csv')
PAGES_DIR = os.path.join(RESULTS_DIR, 'fit_pages')
DATA_DIR = os.path.join(os.path.dirname(HERE), 'data')       # the HDF5 files (see ../README.md)
SPLIT_FILES = ('train_centered.h5', 'val_centered.h5', 'test_centered.h5')

# Pulse fit settings. The pulse model, initial guesses and bounds follow the IDEX pipeline
# (estimate_dust_mass in imap_processing/idex/idex_l2a.py); the fit window, decimation and the
# rise-time limit are our choices.
FIT_WINDOW_US = (-50.0, 50.0)     # part of the record that is fitted (t = 0 at the trigger)
BASELINE_US = 5.0                 # initial baseline guess: mean of the first 5 us of the fit window
RISE_TIME_0_US = 0.371            # initial guess of the rise time tau1 (IDEX pipeline)
DISCHARGE_TIME_0_US = 37.1        # initial guess of the discharge time tau2 (IDEX pipeline)
FIT_STRIDE = 100                  # fit every 100th sample (80 ns spacing)
MAX_RISE_TIME_US = 50.0           # fits with a longer rise time are rejected
PLOT_WINDOW_US = (-100.0, 100.0)  # time range shown on the fit pages
HITS_PER_PAGE = 12
CHANNELS = (('qig', 'C6', 'QI (Ion Grid)'), ('qth', 'C8', 'QT (Target High)'))


def get_time_us(ds):
    """Time axis of a waveform dataset, in us."""
    return (ds.attrs['horiz_offset_s'] + np.arange(ds.shape[-1]) * ds.attrs['horiz_interval_s']) * 1e6


def pulse(time, time_of_impact, constant_offset, amplitude, rise_time, discharge_time):
    """Impact pulse (IDEX pipeline fit_impact): constant baseline, then from the impact time on
    amplitude * (1 - exp(-t/rise_time)) * exp(-t/discharge_time)."""
    exponent_1 = 1.0 - np.exp(-(time - time_of_impact) / rise_time)
    exponent_2 = np.exp(-(time - time_of_impact) / discharge_time)
    return constant_offset + np.heaviside(time - time_of_impact, 0) * (amplitude * exponent_1 * exponent_2)


def fit_waveform(time_us, signal, ion_grid):
    """Fit pulse() to one waveform within FIT_WINDOW_US (IDEX pipeline estimate_dust_mass). The
    amplitude must be positive, except on the ion grid, where it keeps the sign of its initial guess.
    Returns rise_time_us (fitted tau1) and sig_amp (height of the fitted peak above the fitted
    baseline), or ok=False and the reason."""
    in_window = (time_us >= FIT_WINDOW_US[0]) & (time_us <= FIT_WINDOW_US[1])
    time_us, signal = time_us[in_window], signal[in_window]

    # initial guess: baseline, largest deviation from it, pipeline time constants
    first = time_us <= float(np.min(time_us)) + BASELINE_US
    baseline_mean = float(np.mean(signal[first])) if np.any(first) else float(np.mean(signal))
    signal_relative = np.asarray(signal - baseline_mean, dtype=float)
    if np.any(np.isfinite(signal_relative)):
        amplitude = float(signal_relative[np.nanargmax(np.abs(signal_relative))])
    else:
        amplitude = float('nan')
    if not ion_grid and (not np.isfinite(amplitude) or amplitude <= 0.0):
        amplitude = float(np.max(signal) - baseline_mean)
    if not np.isfinite(amplitude):
        amplitude = float(np.max(signal))
    if not ion_grid and amplitude <= 0.0:
        amplitude = float(np.max(signal))
    p0 = [0.0, baseline_mean, amplitude, RISE_TIME_0_US, DISCHARGE_TIME_0_US]

    positive_min = float(np.finfo(float).eps)
    if ion_grid and np.isfinite(amplitude) and amplitude < 0.0:
        amp_lo, amp_hi = float('-inf'), -positive_min
    else:
        amp_lo, amp_hi = positive_min, float('inf')
    bounds = ([-np.inf, -np.inf, amp_lo, positive_min, positive_min],
              [np.inf, np.inf, amp_hi, np.inf, np.inf])

    try:
        with np.errstate(invalid='ignore', over='ignore'):
            param, _ = curve_fit(pulse, time_us[::FIT_STRIDE], signal[::FIT_STRIDE], p0=p0, bounds=bounds,
                                 maxfev=100_000)
    except RuntimeError as e:
        return {'ok': False, 'error': str(e)}
    rise_time = param[3]
    if not np.isfinite(rise_time) or rise_time <= 0.0 or rise_time > MAX_RISE_TIME_US:
        return {'ok': False, 'error': f'implausible rise_time={rise_time:.4g}us'}

    t0, discharge_time = param[0], param[4]
    t_max = t0 + rise_time * np.log((discharge_time / rise_time) + 1.0)     # time of the fitted peak
    sig_amp = abs(float(pulse(np.asarray([t_max]), *param)[0] - param[1]))
    return {'ok': True, 'rise_time_us': rise_time, 'sig_amp': sig_amp,
            'fit_time_us': time_us, 'fitted_curve': pulse(time_us, *param)}


def list_impacts(data_dir):
    """Every impact of the SPLIT_FILES in data_dir, in file order, numbered 1..N as on the fit pages."""
    impacts = []
    for name in SPLIT_FILES:
        path = os.path.join(data_dir, name)
        with h5py.File(path, 'r') as hf:
            events = hf['metadata/event_num'][:]
            runs = [r.decode() if isinstance(r, bytes) else r for r in hf['metadata/run'][:]]
            v_kms = hf['targets/v'][:] / 1000.0          # m/s -> km/s
        impacts += [dict(path=path, file=name, i=i, event_num=int(events[i]), run=runs[i],
                         true_v_kms=float(v_kms[i])) for i in range(len(events))]
    for hit, imp in enumerate(impacts, 1):
        imp['hit'], imp['n_total'] = hit, len(impacts)
    return impacts


_open_files = {}


def fit_page(page):
    """Fit both channels of one page of impacts, save the page, return its CSV rows."""
    fig, axes = plt.subplots(HITS_PER_PAGE, 2, figsize=(13, 3 * HITS_PER_PAGE))
    rows = []
    for row, imp in enumerate(page):
        if imp['path'] not in _open_files:
            _open_files[imp['path']] = h5py.File(imp['path'], 'r')
        csv_row = [imp['hit'], imp['file'], imp['event_num'], imp['run'], f"{imp['true_v_kms']:.6f}"]
        for col, (key, channel, label) in enumerate(CHANNELS):
            ds = _open_files[imp['path']][f'waveforms/{channel}']
            time_us, signal = get_time_us(ds), ds[imp['i']]
            fit = fit_waveform(time_us, signal, ion_grid=(key == 'qig'))
            csv_row += [fit['ok'], f"{fit['rise_time_us']:.6f}" if fit['ok'] else '',
                        f"{fit['sig_amp']:.6g}" if fit['ok'] else '', fit.get('error', '')]

            ax = axes[row, col]
            shown = (time_us >= PLOT_WINDOW_US[0]) & (time_us <= PLOT_WINDOW_US[1])
            ax.plot(time_us[shown], signal[shown], color='steelblue', lw=0.6, label='raw')
            if fit['ok']:
                ax.plot(fit['fit_time_us'], fit['fitted_curve'], color='tomato', lw=1.4, label='fit')
                text = f"rise time = {fit['rise_time_us']:.3f} us\namplitude = {fit['sig_amp']:.4g} V"
            else:
                text = f"FIT FAILED: {fit['error']}"
            ax.text(0.02, 0.95, text, transform=ax.transAxes, fontsize=8, va='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.85, lw=0))
            ax.legend(fontsize=7, loc='upper right')
            ax.set_xlim(*PLOT_WINDOW_US)
            ax.set_title(f"hit {imp['hit']} -- event {imp['event_num']} ({imp['run']}, "
                         f"{imp['true_v_kms']:.1f} km/s) -- {label}", fontsize=9)
            ax.set_xlabel('time (us)')
            ax.set_ylabel('signal (V)')
        rows.append(csv_row)
    for row in range(len(page), HITS_PER_PAGE):
        axes[row, 0].axis('off')
        axes[row, 1].axis('off')

    first, last = page[0]['hit'], page[-1]['hit']
    fig.suptitle(f"QI (left) | QT (right) raw + fit -- impacts {first}-{last} of {page[0]['n_total']}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(PAGES_DIR, f'hits_{first:04d}-{last:04d}.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data-dir', default=DATA_DIR, help=f'folder with {", ".join(SPLIT_FILES)}')
    parser.add_argument('--workers', type=int, default=1, help='processes fitting pages in parallel')
    args = parser.parse_args()

    os.makedirs(PAGES_DIR, exist_ok=True)
    impacts = list_impacts(args.data_dir)
    pages = [impacts[s:s + HITS_PER_PAGE] for s in range(0, len(impacts), HITS_PER_PAGE)]
    print(f'Fitting QIG and QTH of {len(impacts)} impacts ({len(pages)} pages) on {args.workers} processes',
          flush=True)
    rows = []
    with Pool(args.workers) as pool:
        for k, page_rows in enumerate(pool.imap(fit_page, pages), 1):
            rows += page_rows
            if k % 50 == 0 or k == len(pages):
                print(f'  page {k}/{len(pages)}', flush=True)
    with open(FITS_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['hit', 'source_file', 'event_num', 'run', 'true_v_kms',
                    'qig_ok', 'qig_rise_time_us', 'qig_sig_amp', 'qig_error',
                    'qth_ok', 'qth_rise_time_us', 'qth_sig_amp', 'qth_error'])
        w.writerows(rows)
    print(f"{sum(r[9] for r in rows)} QTH and {sum(r[5] for r in rows)} QIG fits of {len(rows)} impacts "
          f"succeeded -> {FITS_CSV}")


if __name__ == '__main__':
    main()
