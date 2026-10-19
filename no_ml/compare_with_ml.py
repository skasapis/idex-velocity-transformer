"""Step 4: the traditional estimators against the ML model, on the same impacts.

For each traditional estimator (the rise-time calibration curve, the rise-time power law with its
out-of-fold speeds, and the QI/QT calibration), the scores of its speeds and of the ConvTransformer's
out-of-fold (test) speeds on exactly the impacts for which the estimator gives a speed, plus the
ConvTransformer on all impacts. The ML speeds are read from --predictions (default
../ConvTransformer/results/v_kfold_predictions.csv).

Output: results/comparison_with_ml.csv (also printed).
Usage: python compare_with_ml.py [--predictions ../ConvTransformer/results_retrained/v_kfold_predictions.csv]
"""
import argparse
import csv
import os

import numpy as np

import common
import qi_qt_plot
import rise_time_plot as rt

OUT_CSV = os.path.join(common.RESULTS_DIR, 'comparison_with_ml.csv')
SCORES = ('rmse', 'r2', 'pearson', 'spearman', 'error_factor')


def estimator_speeds(rows, test_fold, train_sets):
    """(name, impact keys, true speeds, predicted speeds) of each traditional estimator, for the
    impacts it gives a speed for."""
    qth = [r for r in rows if r['qth_ok'] == 'True']
    keys = [common.impact_key(r) for r in qth]
    rise = np.array([float(r['qth_rise_time_us']) for r in qth])
    v_rise = np.array([float(r['true_v_kms']) for r in qth])
    params = (rt.LOG_A, rt.A1, rt.A2, rt.A3, rt.VB, rt.VC, rt.K)
    curve = np.array([rt.predict_speed(t, params) for t in rise])
    power, _ = rt.power_law_cv(keys, rise, v_rise, test_fold, train_sets)
    ratio, v_ratio, ratio_keys = qi_qt_plot.qi_qt_percent(rows)
    qiqt = qi_qt_plot.predict_speed(ratio)
    out = []
    for name, k, vt, vp in (('rise time, calibration curve', keys, v_rise, curve),
                            ('rise time, power law (out-of-fold)', keys, v_rise, power),
                            ('QI/QT, calibration curve', ratio_keys, v_ratio, qiqt)):
        ok = np.isfinite(vp)
        out.append((name, [key for key, keep in zip(k, ok) if keep], vt[ok], vp[ok]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--predictions', default=common.ML_PREDICTIONS_CSV, help='ML out-of-fold predictions CSV')
    args = parser.parse_args()
    rows = common.load_fits()
    n_all = len(rows)
    v_by_key = {common.impact_key(r): float(r['true_v_kms']) for r in rows}
    test_fold, train_sets, ml_pred = common.load_ml_predictions(args.predictions)

    table = []
    all_keys = list(v_by_key)
    m_ml = common.scores(np.array([v_by_key[k] for k in all_keys]), np.array([ml_pred[k] for k in all_keys]))
    table.append(('ML, all impacts', len(all_keys), None, m_ml))
    for name, keys, vt, vp in estimator_speeds(rows, test_fold, train_sets):
        m_est = common.scores(vt, vp)
        m_ml = common.scores(vt, np.array([ml_pred[k] for k in keys]))
        table.append((name, len(keys), m_est, m_ml))

    with open(OUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['estimator', 'n', 'fraction_of_all_impacts']
                   + [f'estimator_{s}' for s in SCORES] + [f'ml_same_impacts_{s}' for s in SCORES])
        for name, n, m_est, m_ml in table:
            w.writerow([name, n, f'{n / n_all:.4f}'] + [f'{m_est[s]:.4g}' if m_est else '' for s in SCORES]
                       + [f'{m_ml[s]:.4g}' for s in SCORES])

    print(f"{'':36s} {'N':>5s} {'% all':>6s} | {'RMSE':>6s} {'R2':>7s} {'Pear':>5s} {'Spear':>5s} {'EF':>5s} "
          f"| ML on the same impacts")
    for name, n, m_est, m_ml in table:
        est = ' '.join([f"{m_est['rmse']:6.2f}", f"{m_est['r2']:7.2f}", f"{m_est['pearson']:5.2f}",
                        f"{m_est['spearman']:5.2f}", f"{m_est['error_factor']:5.2f}"]) if m_est else ' ' * 32
        ml = ' '.join([f"{m_ml['rmse']:6.2f}", f"{m_ml['r2']:7.2f}", f"{m_ml['pearson']:5.2f}",
                       f"{m_ml['spearman']:5.2f}", f"{m_ml['error_factor']:5.2f}"])
        print(f'{name:36s} {n:5d} {100 * n / n_all:5.1f}% | {est} | {ml}')
    print(f'saved {OUT_CSV}')


if __name__ == '__main__':
    main()
