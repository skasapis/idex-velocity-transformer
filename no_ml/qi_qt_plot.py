"""Step 3: QI/QT calibration curve.

For every impact with valid QIG and QTH fits (results/fits.csv, from fit_all.py), QI/QT is the ratio
of the ion grid and target charges in %, with the fitted amplitudes converted from volts to
picocoulombs with the charge-amplifier gains (Q = V / gain). The speed is predicted with the IDEX
ion-grid calibration (calculate_ion_grid_velocity_and_mass in imap_processing/idex/idex_l2a.py),

    v = C (QI/QT)^P + V0     (v in km/s, QI/QT in %)

Predictions outside 0.1-100 km/s are left out of the scores (the figure states how many impacts have
a prediction). The parameters are set by hand below: those of Horanyi et al. (2025), Eq. 11, with C
adjusted to the lab data.

Output: results/qi_qt.png. Usage: python qi_qt_plot.py
"""
import os

import numpy as np
from scipy.stats import spearmanr

import common

# Calibration curve parameters: Horanyi et al. (2025), Eq. 11, with C adjusted by hand to the lab data
# (Eq. 11 value: C = 55 km/s)
C = 21380.0     # scale (km/s)
P = -3.2        # exponent
V0 = 1.5        # offset (km/s)

GAIN_QTH = 0.371          # V/pC, target high-gain charge amplifier
GAIN_QIG = 1.961          # V/pC, ion grid charge amplifier
# Amplitude ratios QIG/QTH (in volts) outside this range come from degenerate fits with a near-zero
# amplitude on one channel; those impacts are not used.
RATIO_VALID_V = (0.01, 100.0)

OUT_PNG = os.path.join(common.RESULTS_DIR, 'qi_qt.png')


def qi_qt_percent(rows):
    """QI/QT (%), true speeds and impact keys of the impacts with valid fits on both channels and a
    valid ratio."""
    ratio, v_true, keys = [], [], []
    for r in rows:
        if r['qig_ok'] != 'True' or r['qth_ok'] != 'True':
            continue
        amp_qig, amp_qth = float(r['qig_sig_amp']), float(r['qth_sig_amp'])
        if not (amp_qth > 0 and np.isfinite(amp_qig)
                and RATIO_VALID_V[0] <= amp_qig / amp_qth <= RATIO_VALID_V[1]):
            continue
        ratio.append(100 * (amp_qig / GAIN_QIG) / (amp_qth / GAIN_QTH))      # V -> pC, fraction -> %
        v_true.append(float(r['true_v_kms']))
        keys.append(common.impact_key(r))
    return np.array(ratio), np.array(v_true), keys


def speed(ratio_percent):
    with np.errstate(all='ignore'):
        return C * ratio_percent ** P + V0


def predict_speed(ratio_percent):
    """Speeds within common.V_RANGE_KMS, nan elsewhere."""
    v = speed(ratio_percent)
    v[~((v >= common.V_RANGE_KMS[0]) & (v <= common.V_RANGE_KMS[1]))] = np.nan
    return v


def main():
    ratio, v_true, _ = qi_qt_percent(common.load_fits())
    v_pred = predict_speed(ratio)
    r_grid = np.logspace(np.log10(ratio.min() / common.PAD), np.log10(ratio.max() * common.PAD), 400)

    m, = common.calibration_figure(ratio, v_true, r_grid, speed(r_grid), r'$Q_\mathrm{I}/Q_\mathrm{T}$ (%)',
                                   [('Calibration curve', v_true, v_pred)], OUT_PNG)
    v_all = speed(ratio)
    print(f'C = {C}, P = {P}, V0 = {V0}')
    print(f'QI/QT 5th/50th/95th percentile = {np.percentile(ratio, [5, 50, 95]).round(1)} %; '
          f'Spearman r between QI/QT and true speed = {spearmanr(ratio, v_true).statistic:.2f}')
    common.print_scores('QI/QT', m, len(ratio))
    print(f'  {int(np.sum(v_all > common.V_RANGE_KMS[1]))} predictions above {common.V_RANGE_KMS[1]} km/s and '
          f'{int(np.sum(v_all < common.V_RANGE_KMS[0]))} below {common.V_RANGE_KMS[0]} km/s left out; '
          f'kept predictions span {np.nanmin(v_pred):.1f}-{np.nanmax(v_pred):.1f} km/s')
    print(f'saved {OUT_PNG}')


if __name__ == '__main__':
    main()
