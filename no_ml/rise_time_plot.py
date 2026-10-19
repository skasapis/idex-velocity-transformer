"""Step 2: rise-time calibration curve and power law.

The fitted QTH rise time tau1 of every impact with a valid fit (results/fits.csv, from fit_all.py)
is compared with the IDEX rise-time calibration curve, a smooth three-segment power law in log-log
space (log_smooth_powerlaw in the IDEX pipeline, imap_processing/idex/idex_l2a.py):

    log10 tau1 = LOG_A + A1 log10 v + (A2 - A1)/K log10(1 + (v/VB)^K) + (A3 - A2)/K log10(1 + (v/VC)^K)

i.e. slope A1 below the break speed VB, A2 between VB and VC and A3 above VC, with breaks of
sharpness K (tau1 in us, v in km/s). The speed of each impact is predicted by inverting the curve
with Brent's method on 0.1-100 km/s, as the pipeline's invert_rise_time_to_velocity does; an impact
whose rise time the curve does not reach within that range gets no prediction and is left out of
the scores (the figure states how many impacts have a prediction).

The curve parameters are set by hand below: those of the IMAP IDEX Pre-flight Calibration Report,
Table 2.4, rise-time "Combined" row, with LOG_A and VC adjusted to the lab data.

As an empirical alternative, a power law v = C tau1^b (a straight line in log-log space) is fitted by
least squares to all impacts and drawn on the first panel. Since it uses the true speeds, it is scored
by cross-validation on the ten folds of the ML model (common.ML_PREDICTIONS_CSV): for each fold, the
line is fitted to the fold's training impacts and applied to its test impacts.

Output: results/rise_time.png. Usage: python rise_time_plot.py
"""
import os

import numpy as np
from scipy.optimize import brentq

import common

# Calibration curve parameters: Table 2.4, "Combined" row, with LOG_A and VC adjusted by hand to the
# lab data (Table 2.4 values: LOG_A = 1.27, VC = 13.3 km/s)
LOG_A = 1.41    # log10 of tau1 (us) at 1 km/s on the low-speed segment
A1 = -0.2       # slope below VB
A2 = -2.1       # slope between VB and VC
A3 = -0.37      # slope above VC
VB = 5.3        # lower break speed (km/s)
VC = 18.6       # upper break speed (km/s)
K = 13.3        # sharpness of the breaks

OUT_PNG = os.path.join(common.RESULTS_DIR, 'rise_time.png')


def log_smooth_powerlaw(log_v, log_a, a1, a2, a3, vb, vc, k):
    """log10 of the rise time (us) at log10 of the speed (km/s); IDEX pipeline log_smooth_powerlaw."""
    v = 10 ** log_v
    base = log_a + a1 * log_v
    transition1 = (1 + (v / vb) ** k) ** ((a2 - a1) / k)
    transition2 = (1 + (v / vc) ** k) ** ((a3 - a2) / k)
    return base + np.log10(transition1 * transition2)


def predict_speed(rise_time_us, params):
    """Speed (km/s) at which the curve reaches this rise time, or nan if it does not within
    common.V_RANGE_KMS."""
    target = np.log10(rise_time_us)
    lo, hi = np.log10(common.V_RANGE_KMS)
    try:
        with np.errstate(all='ignore'):
            return 10 ** brentq(lambda log_v: log_smooth_powerlaw(log_v, *params) - target, lo, hi)
    except (ValueError, RuntimeError):
        return np.nan


def fit_power_law(rise_time_us, v_kms):
    """Least-squares straight line in log-log space, log10 v = a + b log10 tau1. Returns (a, b)."""
    b, a = np.polyfit(np.log10(rise_time_us), np.log10(v_kms), 1)
    return a, b


def power_law_cv(keys, rise_time_us, v_kms, test_fold, train_sets):
    """Out-of-fold power-law speeds on the ML folds: for fold k, the line is fitted to the impacts of
    fold k's training set and applied to the impacts of its test set. Returns the speeds and the
    (a, b) of each fold."""
    folds = np.array([test_fold[key] for key in keys])
    v_pred, fold_fits = np.full_like(v_kms, np.nan), {}
    for k in sorted(train_sets):
        train = np.array([key in train_sets[k] for key in keys])
        test = folds == k
        fold_fits[k] = a, b = fit_power_law(rise_time_us[train], v_kms[train])
        v_pred[test] = 10 ** (a + b * np.log10(rise_time_us[test]))
    return v_pred, fold_fits


def main():
    rows = [r for r in common.load_fits() if r['qth_ok'] == 'True']
    keys = [common.impact_key(r) for r in rows]
    rise = np.array([float(r['qth_rise_time_us']) for r in rows])
    v_true = np.array([float(r['true_v_kms']) for r in rows])

    params = (LOG_A, A1, A2, A3, VB, VC, K)
    v_curve = np.array([predict_speed(t, params) for t in rise])
    v_grid = np.logspace(*np.log10(common.V_LIM_KMS), 400)
    with np.errstate(all='ignore'):
        curve_rise = 10 ** log_smooth_powerlaw(np.log10(v_grid), *params)

    test_fold, train_sets, _ = common.load_ml_predictions()
    a, b = fit_power_law(rise, v_true)
    v_power, fold_fits = power_law_cv(keys, rise, v_true, test_fold, train_sets)
    line_x = np.array([rise.min() / common.PAD, rise.max() * common.PAD])

    m_curve, m_power = common.calibration_figure(
        rise, v_true, curve_rise, v_grid, r'Rise time $\tau_1$ ($\mu$s)',
        [('Calibration curve', v_true, v_curve), ('Power law, out-of-fold', v_true, v_power)], OUT_PNG,
        extra_line=(line_x, 10 ** (a + b * np.log10(line_x)), rf'Power law, $v = {10**a:.1f}\,\tau_1^{{{b:.2f}}}$'))

    span = 10 ** log_smooth_powerlaw(np.log10(np.array(common.V_RANGE_KMS)), *params)
    print(f'LOG_A = {LOG_A}, A1 = {A1}, A2 = {A2}, A3 = {A3}, VB = {VB}, VC = {VC}, K = {K}')
    print(f'calibration curve: rise time {span[0]:.2f} us at {common.V_RANGE_KMS[0]} km/s to '
          f'{span[1]:.3f} us at {common.V_RANGE_KMS[1]} km/s')
    common.print_scores('calibration curve', m_curve, len(rise))
    print(f'  {int(np.sum(v_curve < common.V_LIM_KMS[0]))} predictions below {common.V_LIM_KMS[0]} km/s')
    c_folds = np.array([10 ** fa for fa, _ in fold_fits.values()])
    b_folds = np.array([fb for _, fb in fold_fits.values()])
    print(f'power law, all impacts: v = {10**a:.2f} tau1^{b:.3f}; over the {len(fold_fits)} folds C = '
          f'{c_folds.min():.2f}-{c_folds.max():.2f} (at most {100 * np.max(np.abs(c_folds / 10**a - 1)):.1f}% '
          f'from all impacts), b = {b_folds.min():.3f} to {b_folds.max():.3f}')
    common.print_scores('power law, out-of-fold', m_power, len(rise))
    print(f'saved {OUT_PNG}')


if __name__ == '__main__':
    main()
