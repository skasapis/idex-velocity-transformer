# Traditional speed estimators: rise time and Q<sub>I</sub>/Q<sub>T</sub>

This folder computes the two traditional IDEX speed estimators that the paper compares with the
ConvTransformer: the rise time of the target signal, and the ratio of the ion-grid to target charge
(Q<sub>I</sub>/Q<sub>T</sub>). Both start from the same fit of the impact pulse to the lab waveforms.

## Steps

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1. Pulse fits | `fit_all.py` | `../data/{train,val,test}_centered.h5` | `results/fits.csv`, `results/fit_pages/` |
| 2. Rise time | `rise_time_plot.py` | `results/fits.csv`, ML folds | `results/rise_time.png` |
| 3. Q<sub>I</sub>/Q<sub>T</sub> | `qi_qt_plot.py` | `results/fits.csv` | `results/qi_qt.png` |
| 4. Comparison with the ML model | `compare_with_ml.py` | `results/fits.csv`, ML predictions | `results/comparison_with_ml.csv` |

`common.py` holds what steps 2-4 share (reading the fits and the ML predictions, the scores, the
figure). The ML predictions are `../ConvTransformer/results/v_kfold_predictions.csv`; step 2 uses
only their fold assignment, to cross-validate the power law on the same ten folds as the ML model.
Steps 2-4 take seconds, and `results/fits.csv` is included, so they can be rerun without the data.

```bash
python fit_all.py --workers 8      # ~2 min on 24 cores; ~2 GB of memory per worker
python rise_time_plot.py
python qi_qt_plot.py
python compare_with_ml.py
```

`run_fits.sh` runs step 1 as a Slurm job. The 345 fit pages of step 1 (~300 MB) are not part of the
repository.

## Method

**Pulse fit** (`fit_all.py`). Each ion grid (QIG, scope channel C6) and high-gain target (QTH, C8)
waveform is fitted by least squares with the IDEX pulse model

    S(t) = C0 + H(t − t0) · A · (1 − exp(−(t − t0)/τ1)) · exp(−(t − t0)/τ2)

with the initial guesses (t0 = 0, C0 = baseline, A = largest deviation from the baseline,
τ1 = 0.371 µs, τ2 = 37.1 µs) and bounds of the IDEX pipeline (`estimate_dust_mass` and `fit_impact`
in `imap_processing/idex/idex_l2a.py` of the IMAP Science Data Center's
[imap_processing](https://github.com/IMAP-Science-Operations-Center/imap_processing) package). The
amplitude must be positive on the target; on the ion grid it keeps the sign of its initial guess.
Our own choices are the fit window (−50 to +50 µs around the trigger), fitting every 100th sample
(80 ns spacing), and rejecting fits with τ1 > 50 µs. The amplitude of a pulse is the height of the
fitted peak above the fitted baseline, at t<sub>max</sub> = t0 + τ1 ln(1 + τ2/τ1). The fitted τ1 of
QTH is the rise time.

**Rise time** (`rise_time_plot.py`). The calibration curve is the smooth three-segment power law of
the IDEX pipeline (`log_smooth_powerlaw`),

    log10 τ1 = LOG_A + A1 log10 v + (A2 − A1)/K · log10(1 + (v/VB)^K) + (A3 − A2)/K · log10(1 + (v/VC)^K)

with τ1 in µs and v in km/s. The speed of an impact is found by inverting the curve with Brent's
method on 0.1–100 km/s, as the pipeline's `invert_rise_time_to_velocity` does; impacts whose rise
time the curve does not reach within that range get no speed. As an empirical alternative, a power
law v = C τ1<sup>b</sup> is fitted by least squares in log-log space. Since it uses the reference
speeds, it is scored by ten-fold cross-validation on the folds of the ML model: for each fold, the
line is fitted to the fold's training impacts and applied to its test impacts.

**Q<sub>I</sub>/Q<sub>T</sub>** (`qi_qt_plot.py`). The fitted amplitudes are converted to charge with
the charge-amplifier gains (Q = V / gain; 1.961 V/pC for the ion grid, 0.371 V/pC for the target high
gain), and Q<sub>I</sub>/Q<sub>T</sub> is their ratio in %. The speed is
v = C · (Q<sub>I</sub>/Q<sub>T</sub>)<sup>P</sup> + V0, the form used by the pipeline's
`calculate_ion_grid_velocity_and_mass`. Speeds outside 0.1–100 km/s are left out. An impact is used
only if both channels have a valid fit and the ratio of the volt amplitudes lies within 0.01–100
(outside it, one channel's fit has a near-zero amplitude).

**Scores.** On the impacts with a predicted speed: the RMSE (km/s), R², the Pearson and Spearman
correlation coefficients between reference and predicted speed, and the error factor
exp(σ), where σ is the standard deviation of ln(v<sub>pred</sub> / v<sub>true</sub>).

## Calibration parameters

The parameters are set at the top of `rise_time_plot.py` and `qi_qt_plot.py`. They start from the
published values, and three of them were adjusted by hand to the lab data:

| Curve | Published values | Source | Adjusted |
|---|---|---|---|
| Rise time | LOG_A = 1.27, A1 = −0.2, A2 = −2.1, A3 = −0.37, VB = 5.3 km/s, VC = 13.3 km/s, K = 13.3 | IMAP IDEX Pre-flight Calibration Report, Table 2.4, "Combined" row | LOG_A = 1.41, VC = 18.6 km/s |
| Q<sub>I</sub>/Q<sub>T</sub> | C = 55 km/s, P = −3.2, V0 = 1.5 km/s | Horányi et al. (2025), Eq. 11 | C = 21380 km/s |

Because the adjusted values were chosen on the same impacts the scores are computed on, the scores
of the two calibration curves are in-sample.

## Outputs

- `results/fits.csv`: one row per impact: `hit` (its number on the fit pages), `source_file`,
  `event_num`, `run`, `true_v_kms`, and for each channel (`qig_`, `qth_`) `ok`, `rise_time_us` (τ1),
  `sig_amp` (amplitude, V) and `error` (why a fit was rejected).
- `results/rise_time.png`: rise time vs reference speed with the calibration curve and the power
  law; reference vs predicted speed of the calibration curve and of the cross-validated power law.
- `results/qi_qt.png`: Q<sub>I</sub>/Q<sub>T</sub> vs reference speed with the calibration curve;
  reference vs predicted speed.
- `results/comparison_with_ml.csv`: scores of each estimator, and of the ML model on the same
  impacts.
- `results/fit_pages/hits_XXXX-YYYY.png` (not in the repository): every waveform with its fit,
  12 impacts per page, ion grid left, target right.

## References

Horányi, M., et al. (2025). Interstellar Dust Experiment (IDEX) onboard NASA's Interstellar Mapping
and Acceleration Probe (IMAP). *Space Science Reviews*, 221, 102.
https://doi.org/10.1007/s11214-025-01230-1
