"""Paper figures of the traditional speed estimators and of the ML model:

  baseline_fits.pdf        : rise time tau1 vs true v (+ calibration curve, power law) | QI/QT vs true v
                             (+ calibration curve)
  velocity_comparison.pdf  : top    = predicted vs true v of the three traditional estimators
                                      (rise-time calibration curve | rise-time power law | QI/QT)
                             bottom = ConvTransformer predicted vs true v (training | validation | test)

The baseline data, calibration curves, power law and speeds come from no_ml/ (results/fits.csv
from fit_all.py; rise_time_plot.py, qi_qt_plot.py, common.py), and the ML panels from
ConvTransformer/plot_predictions.py, with the ML predictions in ConvTransformer/results/. Both are
imported, not copied, so the figures match the numbers those scripts print. Each figure (each row
of velocity_comparison) has one colour bar shared by its own panels, and every prediction panel
spans 0.8-120 km/s on both axes.

Output: figures/baseline_fits.png/.pdf and figures/velocity_comparison.png/.pdf.
Usage: python make_paper_figures.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'no_ml'))
sys.path.insert(0, os.path.join(HERE, 'ConvTransformer'))
import common                              # noqa: E402  fits, ML predictions, scores, bins
import rise_time_plot as RT                # noqa: E402  rise-time calibration curve and power law
import qi_qt_plot as QQ                    # noqa: E402  QI/QT calibration curve
import plot_predictions as K               # noqa: E402  ML panels

OUT_DIR = os.path.join(HERE, 'figures')
CMAP = 'viridis'
V_LIM = common.V_LIM_KMS
LABEL_FONTSIZE, TICK_FONTSIZE, LEGEND_FONTSIZE, TEXT_FONTSIZE = 14, 12, 11, 11


# ---------------------------------------------------------------- data (from best_fit)
def rise_time_data():
    """Rise times and true speeds of the impacts with a valid QTH fit, the calibration curve and its
    speeds, and the power law (fitted to all impacts) with its out-of-fold speeds."""
    rows = [r for r in common.load_fits() if r['qth_ok'] == 'True']
    keys = [common.impact_key(r) for r in rows]
    rise = np.array([float(r['qth_rise_time_us']) for r in rows])
    v_true = np.array([float(r['true_v_kms']) for r in rows])
    params = (RT.LOG_A, RT.A1, RT.A2, RT.A3, RT.VB, RT.VC, RT.K)
    v_curve = np.array([RT.predict_speed(t, params) for t in rise])
    has_curve = np.isfinite(v_curve)
    test_fold, train_sets, _ = common.load_ml_predictions()
    a, b = RT.fit_power_law(rise, v_true)
    v_line, _ = RT.power_law_cv(keys, rise, v_true, test_fold, train_sets)
    v_grid = np.logspace(np.log10(V_LIM[0]), np.log10(V_LIM[1]), 400)
    t_lim = (rise.min() / common.PAD, rise.max() * common.PAD)
    bins_v = common.log_bins(*V_LIM)
    return dict(rise=rise, v_true=v_true, t_lim=t_lim, bins_fit=[common.log_bins(*t_lim), bins_v],
                v_grid=v_grid, t_grid=10 ** RT.log_smooth_powerlaw(np.log10(v_grid), *params),
                a=a, b=b, bins_pred=[bins_v, bins_v],
                cal=(v_true[has_curve], v_curve[has_curve]), line=(v_true, v_line))


def qi_qt_data():
    """QI/QT (%) and true speeds of the impacts with a valid ratio, and the calibration curve's speeds
    within 0.1-100 km/s."""
    ratio, v_true, _ = QQ.qi_qt_percent(common.load_fits())
    v_pred = QQ.predict_speed(ratio)
    ok = np.isfinite(v_pred)
    r_lim = (ratio.min() / common.PAD, ratio.max() * common.PAD)
    return dict(ratio=ratio, v_true=v_true, r_lim=r_lim,
                bins_fit=[common.log_bins(*r_lim), common.log_bins(*V_LIM)], pred=(v_true[ok], v_pred[ok]))


def ml_data():
    """Same quantities as K.main()."""
    bins = np.logspace(np.log10(K.V_LIM[0]), np.log10(K.V_LIM[1]), K.N_BINS + 1)
    return K.load(common.ML_PREDICTIONS_CSV), [bins, bins]


# ---------------------------------------------------------------- panels
def log_square(ax):
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_box_aspect(1)


def metrics_box(ax, m):
    ax.text(0.04, 0.96, f"RMSE = {m['rmse']:.2f} km/s\nPearson r = {m['pearson']:.2f}\n"
                        f"Spearman r = {m['spearman']:.2f}",
            transform=ax.transAxes, fontsize=TEXT_FONTSIZE, va='top', ha='left',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, linewidth=0))


def panel_rise_fit(ax, R, norm):
    img = ax.hist2d(R['rise'], R['v_true'], bins=R['bins_fit'], cmap=CMAP, norm=norm)[3]
    ax.plot(R['t_grid'], R['v_grid'], color='tomato', lw=2, label='Calibration curve')
    t_lim, a, b = R['t_lim'], R['a'], R['b']
    ax.plot(t_lim, 10 ** (a + b * np.log10(t_lim)), color='orange', lw=2, ls='--',
            label=rf'Power law, $v = {10**a:.1f}\,\tau_1^{{{b:.2f}}}$')
    ax.legend(fontsize=LEGEND_FONTSIZE, loc='upper right')
    ax.set_xlim(*t_lim)
    ax.set_ylim(*V_LIM)
    ax.set_xlabel(r'Rise time $\tau_1$ ($\mu$s)')
    ax.set_ylabel('True velocity (km/s)')
    log_square(ax)
    return img


def panel_qiqt_fit(ax, D, norm):
    img = ax.hist2d(D['ratio'], D['v_true'], bins=D['bins_fit'], cmap=CMAP, norm=norm)[3]
    r_grid = np.logspace(np.log10(D['r_lim'][0]), np.log10(D['r_lim'][1]), 400)
    ax.plot(r_grid, QQ.speed(r_grid), color='tomato', lw=2, label='Calibration curve')
    ax.legend(fontsize=LEGEND_FONTSIZE, loc='upper right')
    ax.set_xlim(*D['r_lim'])
    ax.set_ylim(*V_LIM)
    ax.set_xlabel(r'$Q_\mathrm{I}/Q_\mathrm{T}$ (%)')
    ax.set_ylabel('True velocity (km/s)')
    log_square(ax)
    return img


def panel_pred(ax, tp, bins, norm, lim=None, title=None, ylabel=True, xlabel=True):
    """Predicted vs true velocity + y = x + metrics box."""
    t, p = tp
    img = ax.hist2d(t, p, bins=bins, cmap=CMAP, norm=norm)[3]
    ax.axline((1, 1), (10, 10), color='tomato', ls='--', lw=1.6, label='$y = x$')
    ax.legend(fontsize=LEGEND_FONTSIZE, loc='lower right')
    metrics_box(ax, common.scores(t, p))
    log_square(ax)
    if lim is not None:
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
    if title is not None:
        ax.set_title(title, fontsize=LABEL_FONTSIZE, fontweight='bold')
    if xlabel:
        ax.set_xlabel('True velocity (km/s)')
    else:                                        # same x range as the panel below it
        ax.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
    if ylabel:
        ax.set_ylabel('Predicted velocity (km/s)')
    else:                                        # same y range as the panel on its left
        ax.tick_params(axis='y', which='both', left=False, labelleft=False)
    return img


# ---------------------------------------------------------------- helpers
def shared_norm(*xy_bins):
    """One log colour scale for all panels of a figure."""
    vmax = max(np.histogram2d(x, y, bins=b)[0].max() for x, y, b in xy_bins)
    return LogNorm(vmin=1, vmax=vmax)


def colorbar_beside(fig, img, right_ax, top_ax, bottom_ax):
    """Colour bar to the right of right_ax, spanning top_ax to bottom_ax (layout frozen first)."""
    fig.canvas.draw()
    fig.set_layout_engine('none')
    # figure-fraction boxes (get_position() would be relative to a subfigure, if any)
    to_fig = fig.transFigure.inverted()
    r, t, b = (ax.get_window_extent().transformed(to_fig) for ax in (right_ax, top_ax, bottom_ax))
    cax = fig.add_axes([r.x1 + 0.012, b.y0, 0.012, t.y1 - b.y0])
    fig.colorbar(img, cax=cax, label='Number of impacts')


def save(fig, name):
    base = os.path.join(OUT_DIR, name)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{base}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'saved {base}.png/.pdf')


# ---------------------------------------------------------------- figures
def fig_baseline_fits(R, D):
    norm = shared_norm((R['rise'], R['v_true'], R['bins_fit']),
                       (D['ratio'], D['v_true'], D['bins_fit']))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.6), constrained_layout=True)
    panel_rise_fit(ax1, R, norm)
    img = panel_qiqt_fit(ax2, D, norm)
    colorbar_beside(fig, img, ax2, ax2, ax2)
    save(fig, 'baseline_fits')


TOP_TITLES = (r'$\mathbf{Q}_\mathbf{T}$ rise time (broken power law)',     # bold math to
              r'$\mathbf{Q}_\mathbf{T}$ rise time (single power law)',     # match the bold titles
              r'$\mathbf{Q}_\mathbf{I}/\mathbf{Q}_\mathbf{T}$ charge ratio')
ML_TITLES = {'train': 'ConvTransformer training', 'val': 'ConvTransformer validation',
             'test': 'ConvTransformer test'}


def fig_velocity_comparison(R, D, ml, ml_bins):
    # every panel spans 0.8-120 km/s on both axes, so each row shares its y axis and each column
    # its x axis (ticks only on the left column / bottom row)
    top = (R['cal'], R['line'], D['pred'])
    norm_top = shared_norm(*[(*tp, R['bins_pred']) for tp in top])
    norm_ml = shared_norm(*[(*ml[s], ml_bins) for s in K.SPLITS])
    fig, axes = plt.subplots(2, 3, figsize=(15, 10.65), constrained_layout=True)
    fig.get_layout_engine().set(wspace=0.03, hspace=0.03)     # hspace: gap between the two rows
    for ax, tp, title in zip(axes[0], top, TOP_TITLES):
        img_top = panel_pred(ax, tp, R['bins_pred'], norm_top, title=title,
                             ylabel=ax is axes[0, 0], xlabel=False)
    for ax, split in zip(axes[1], K.SPLITS):      # training | validation | test
        img_ml = panel_pred(ax, ml[split], ml_bins, norm_ml, lim=K.V_LIM, title=ML_TITLES[split],
                            ylabel=ax is axes[1, 0])
    colorbar_beside(fig, img_top, axes[0, 2], axes[0, 2], axes[0, 2])
    colorbar_beside(fig, img_ml, axes[1, 2], axes[1, 2], axes[1, 2])
    save(fig, 'velocity_comparison')


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.rcParams.update({'axes.labelsize': LABEL_FONTSIZE,
                         'xtick.labelsize': TICK_FONTSIZE,
                         'ytick.labelsize': TICK_FONTSIZE})
    R, D = rise_time_data(), qi_qt_data()
    ml, ml_bins = ml_data()
    for name, tp in (('rise-time calibration', R['cal']), ('rise-time power law', R['line']),
                     ('QI/QT', D['pred']), ('ML test', ml['test']), ('ML train', ml['train']),
                     ('ML val', ml['val'])):
        t, p = tp
        hidden = int(np.sum((t < V_LIM[0]) | (t > V_LIM[1]) | (p < V_LIM[0]) | (p > V_LIM[1])))
        common.print_scores(f'{name:22s}', common.scores(t, p), len(t))
        print(f'{"":24s}{hidden} outside the {V_LIM[0]}-{V_LIM[1]:.0f} km/s axes')
    fig_baseline_fits(R, D)
    fig_velocity_comparison(R, D, ml, ml_bins)


if __name__ == '__main__':
    main()
